# Candidate 115 — E2-TTT momentum token-wise chunk update

> From research pass 4 (Nov 28 2026), after candidate 114 tied
> exactly at seq 256. The pass found: E2-TTT (arXiv:2608.21308,
> closed-form chunk update reproducing token-wise recurrence with
> per-token LR and momentum); Stable GDN-2 (arXiv:2611.34051,
> symmetric erasure — fixes 64K-context training failures, does
> not map onto the base TTT, which has no erasure op; not built);
> Delayed Supervision for Test-Time LMs (arXiv:2609.32312, a
> training recipe needing a QA task, not screenable in the CPU
> screen protocol; not built); SPARE (arXiv:2611.07552, inference
> efficiency, not LM; not built); Eliciting Recall Capacity
> (arXiv:2611.32969, paper says it costs general LM, comp101
> already saturates recall; not built). E2-TTT's momentum half is
> the best remaining mechanism: batch 3's g-decay tested only the
> decay half as a learned gate, and DeltaProduct (109, tied at
> seq 256) tested sequential per-token steps WITHOUT momentum.
> Number 115 verified free in `candidates/` before writing.

## Name
E2-TTT momentum token-wise chunk update (per-token inner steps with a momentum buffer carried across chunks)

## Core mechanism (in plain words)
The base TTT chunk update computes all gradients at the
chunk-start weights: one GD step on the chunk-mean loss
||K W - V||^2 over 16 tokens. Every token's gradient is evaluated
against the same stale W, and the direction has no memory across
chunks. E2-TTT (Zhong et al., arXiv:2608.21308) derives a
closed-form chunk update that exactly reproduces the token-wise
recurrence with per-token learning rate and momentum — the
expressivity of per-token dynamics with the efficiency of a
chunkwise update. Its headline: length extrapolation holds >90%
passkey accuracy at 8x training context, and it matches TTT
baselines on LM while beating them on retrieval.

The transfer into 85's TTT layer: replace the single chunk-mean
GD step with a sequential per-token loop over the chunk (16
tokens), each token's residual recomputed against the CURRENT W,
with a momentum buffer m (dk x dv, zeros at sequence start,
carried across chunk boundaries within a sequence): per token,
g = (2/dv) outer(k, resid), m <- 0.9 m + 0.1 g, W <- W - (lr/16) m.
The total step per chunk is ~lr times the mean per-token gradient,
so the magnitude matches the base update; only the direction
carries memory. Consolidation stays per-chunk, as in the base
layer. Zero new params (beta=0.9 fixed).

Why this is different from DeltaProduct (109, tied): DeltaProduct
takes 2 sequential passes per chunk with NO momentum and restarts
each chunk from scratch. This takes 1 pass WITH a momentum buffer
that persists across chunk boundaries — the direction remembers
previous chunks. Why different from g-decay (batch 3, tied):
that was a learned forget gate on W (the retention half); this is
momentum on the inner gradient (the direction half). The two
halves of E2-TTT were split across two earlier legs; this is the
untested half, in the exact-update form rather than as a gate.

## Why it could beat a transformer
- It is the one E2-TTT half never tested here, from a paper whose
  claim is exactly about the regime the screen just moved to:
  longer context, where per-token dynamics compound over more
  chunks (16 chunks at seq 256 vs 4 at seq 64). At seq 64 the
  momentum buffer barely warms up; at seq 256 it has 16 chunks
  to accumulate direction.
- Momentum is the standard fix for noisy, high-variance gradient
  directions, and the inner loop's per-token gradients ARE noisy
  (16 unrelated key-value pairs per chunk). If the inner step is
  the bottleneck, smoothing its direction should show up in
  reconstruction first, then LM — and recon is the diagnostic
  that has separated in every recent leg.
- It costs nothing: zero params, one extra (dk x dv) buffer, one
  sequential loop of 16 cheap steps per chunk (the same shape as
  DeltaProduct's loop, which ran at the same speed as base).

## What it would fail at
- The inner step may not be the bottleneck. Every recent leg
  improved recon without moving LM; if LM is limited by what the
  fast weight can represent (32x32, one chunk of history) rather
  than by how it steps, a better step buys nothing — same
  recon/LM dissociation, thirteenth tie.
- Momentum could smear the fast weight across unrelated tokens.
  The inner loss changes completely every token (new key-value
  pair); a direction averaged over past tokens may be stale by
  the time it is applied, and the 0.9 beta may be too slow for
  16-token chunks. The diagnostic catches this: if ||m|| is large
  but recon is worse than control, momentum is smearing.
- The magnitude calibration (lr/16 per token) assumes the EMA
  tracks the chunk-mean gradient; early in a sequence m is small
  (warm-up), so early chunks under-step. At 200 steps this is a
  small effect, but it is a real deviation from base.

## What would falsify it (a test that could kill it)
- Seq-256 screen (batch 34, FIRST): comp101+perblock+e2mom,
  d=64, seq 256, batch 8, steps 200, lr 5e-3, seeds 0 and 1.
  Bar: the seq-256 perblock control mean, 6.956. Advance to a GPU
  proof test ONLY on a clear win beyond seed noise (~±0.08).
  Mean within noise = CLOSED (tie).
- Momentum diagnostic (mandatory, report it): ||m|| at eval
  (should be well above 0 — the buffer is accumulating) and recon
  vs control (0.267 / 0.286). If ||m|| ~ 0, the buffer never
  moved — KILLED as a build artefact. If recon is better but LM
  ties, that is the familiar dissociation, and the verdict is
  still CLOSED (tie), with the dissociation named.
- Verdict rule (stated up front): seq-256 screen mean clearly
  below 6.956 = ADVANCE to GPU proof test (d=128, seq 256,
  batch 32, 1500 steps, lr probe first, gated on the queued GPU
  seq-256 control). Screen mean within noise = CLOSED.

## Prototype plan
- Model: `models.py` `TTTFastWeightLayer` gains `--ttt-e2mom`:
  a momentum buffer `m_e2 (B, dk, dv)` in the base chunk loop,
  zeros at sequence start, carried across chunks; the main W
  update becomes the per-token loop above when the flag is on.
  Behind the flag, flag off = perblock exactly. Guarded in
  `comp85.py` (cannot combine with a TTT swap, mixer swap,
  mheads, or another base-TTT modifier). Result field
  `e2mom_m_norm` in `train_comp85_charlm.py`. Flag in
  `scripts/leak-check.py`, verify PASS before the screen.
- Smoke test: d=64, seq 256, 30 steps, seed 0, flag on. Criteria:
  params 488,426 EXACT (zero new params); finite loss; val
  differs from the perblock smoke (12.856); ||m|| well above 0.
- Screen: batch 34, both seeds, seq-256 protocol, via
  `scripts/cpu-screen/run_cpu_screen_seq256.sh`.
  Result files `results/cpu-screen-seq256-h2-e2mom-perblock.json`
  and `...-seed1.json`.
- Cost control: worst case ~15 min local CPU (smoke + 2 seeds).
  No Kaggle unless it advances.

## Sources
- Zhong et al. 2026, E2-TTT: Rethinking Expressivity and
  Efficiency in Test-Time Training, arXiv:2608.21308 (abstract +
  §1-2 read Nov 28): closed-form chunk update reproducing
  token-wise recurrence with per-token LR and momentum; >90%
  passkey at 8x context; code at github.com/zeyun-zhong/E2-TTT.
- Candidate 109 (DeltaProduct, tied at seq 64 and seq 256):
  sequential per-token steps without momentum — the no-momentum
  control for this leg.
- Batch 3 g-decay (tied): the E2-TTT decay half as a learned
  gate — the other half of the same paper, already closed.
- Seq-256 control (batch 32): perblock val 6.913 (seed 0) /
  6.998 (seed 1), mean 6.956 — the comparator for this leg.

## Result (fill in only after running it)
CLOSED (tie) — seq-256 screen, batch 34, Nov 28 2026. Seed 0 val
6.919, seed 1 val 7.006, mean 6.963 vs perblock control mean 6.956
(gap +0.007, well inside seed noise ±0.08). ||m|| 1.095 / 1.331
(live), recon 0.274 / 0.279 vs control 0.267 / 0.286 — momentum
did not even improve reconstruction. The inner step is not the
bottleneck. No GPU proof test. Files:
results/cpu-screen-seq256-h2-e2mom-perblock{,-seed1}.json.
