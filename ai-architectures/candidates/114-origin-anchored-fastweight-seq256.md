# Candidate 114 — Origin-Anchored Fast Weight at seq 256 (Bilateral Log-Linear Attention transfer)

> Design taken from candidate 98 (Origin-Anchored Fast Weight,
> never built). 98's falsifier was a d=128 gate; this leg re-tests
> the same mechanism on the seq-256 CPU screen (batch 33), where
> the origin state has 16 chunks of dilution to fight instead of
> 4 — the fair test the paper's 6144-token gains point at.
> Number 114 verified free in `candidates/` before writing
> (111-113 taken Nov 28; 104-106 absent locally, 114 is the next
> number per the Nov 28 seq-256 screen brief).

## Name
Origin-Anchored Fast Weight (a second TTT state that remembers the start of the sequence)

## Core mechanism (in plain words)
85's TTT layer (`TTTFastWeightLayer`, chunk=16) updates its fast
weight once per chunk and blends it into a slow state each chunk,
then resets toward the slow state. Every chunk's influence
therefore decays as later chunks arrive: the first chunk of a
256-token sequence has been blended and diluted 15 times by the
end. Early context washes out. That is a structural property of
the chunked TTT design, not a tuning choice.

Bilateral Log-Linear Attention (Islam & Cong, arXiv:2611.18974, Nov
13) names the same problem in log-linear attention — its hierarchy
"favours finer resolution near the current query while compressing
earlier context into coarser summaries" — and fixes it by pairing
the existing hierarchy with a second hierarchy anchored at the
sequence origin. The two branches together give fine access to
both early and recent context. The result: multi-query associative
recall 76.37% -> 96.12%, and RULER needle-in-a-haystack tasks
26.97% -> 50.03% at 6k context.

The transfer into 85's TTT column: keep the existing per-chunk fast
weight W (recent context) exactly as it is, and add a second fast
weight W_origin (same shape, dk x dv = 32x32), updated ONLY on the
first chunk of each sequence (tokens 0-15) with the same
reconstruction inner step, and then FROZEN for the rest of the
sequence. The layer's output at every position is the sum of the two
reads, each with a learned scalar gate (init 1.0 main / 0.5 origin).
W_origin is re-initialised to zero at every sequence start, like W.
One variable changes from 85: the second, origin-anchored fast
weight and its read. Total new params: two scalars. The learned
projections (q/k/v/o) are shared between the two reads — no new
projection matrices — so the mechanism cannot win by adding
parameters; it can only win by keeping early information available.

Why this is different from candidate 27 (log-linear GDN, dead in
this run): 27 was a log-linear ATTENTION layer, a replacement for
the mixing mechanism. This is a second STATE inside the existing TTT
layer, which is a different device in a different place, and its
falsifier is WT2 perplexity, not recall. The distinction is stated so
the two are not confused.

## Why it could beat a transformer
- It attacks a named, measured weakness of the exact layer that
  carries 85's LM advantage. The TTT layer is the LM advantage
  (TRM+TTT 2.86 vs transformer 8.85), and its chunked design dilutes
  early context by construction. The Bilateral paper's numbers say
  the fix is worth ~20 pts on recall and ~23 pts on needle tasks in
  their setting — the largest single-mechanism gain in this week's
  literature for early-context access.
- It is nearly free. One extra 32x32 state per sequence, one extra
  inner step per sequence (on the first chunk only), two scalars.
  No new learned parameters of substance, no new trainer, no Kaggle
  for the gate — local CPU at seq 256.
- The failure is informative. If W_origin's read gate learns to ~0,
  the model is saying early context does not help LM perplexity at
  this scale — which would mean the TTT layer's dilution is not a
  bottleneck for language modelling, only for recall tasks. That
  distinguishes "early context matters for recall" from "early
  context matters for LM", which the Bilateral paper does not
  separate (its LM evidence is needle retrieval, not perplexity).
- The gate diagnostic makes the mechanism checkable: report the
  learned gate values. A passing headline with the origin gate at
  ~0 is not a pass — it is a build artefact, and the verdict says so.

## What it would fail at
- The first chunk may carry no special information on WT2. The
  Bilateral gain is on recall/needle tasks, where the queried
  information sits at a specific early position. On WT2 charlm, the
  first 16 characters of a 256-token chunk are ordinary text — there
  is no reason the model needs them at fine resolution, and the
  origin read may add noise. The gate diagnostic catches this: if
  the origin gate collapses to ~0 during training, the model has
  voted against the mechanism, and the verdict is KILLED on its own
  diagnosis even if the headline is flat.
- The two reads could interfere. The output is a sum of two reads
  through the SAME o_proj; if W_origin's read is stale or noisy, it
  corrupts W's read at every position. The ablation (origin read
  zeroed at eval) separates this: if zeroing the origin read
  IMPROVES val ppl, the origin state is actively harmful — KILLED,
  with the interference named. (Ablation is a GPU-proof-stage check,
  not part of the CPU screen.)
- The falsifier is WT2-only by design, and that is a deliberate
  narrowing. The run's distinct-key MQAR is already solved (65:
  99.8% at every load), so there is no recall leg left to falsify
  against — a recall gain here would be unmeasurable. If the
  candidate only helps recall tasks, this falsifier cannot see it,
  and that limitation is stated here, not hidden. The honest scope
  is: does origin anchoring help language modelling.
- Cost is small but the build touches the TTT inner loop, which is
  the most delicate code in the run (differentiable inner loop,
  create_graph=True). A bug there corrupts the outer training
  silently. The control check (flag off reproduces the seq-256
  perblock control, val 6.913/6.998) is mandatory before the
  headline, not optional.

## What would falsify it (a test that could kill it)
- Seq-256 screen (batch 33, FIRST): comp101+perblock+origin,
  d=64, seq 256, batch 8, steps 200, lr 5e-3, seeds 0 and 1.
  Bar: the seq-256 perblock control mean, 6.956. Advance to a GPU
  proof test ONLY on a clear win beyond seed noise (~±0.08).
  Mean within noise = CLOSED (tie), same as batches 24-32.
- Origin-gate diagnostic (mandatory, report it): the learned gate
  values for the main read and the origin read at the end of
  training, plus ||W_origin|| at eval. If the origin gate is ~0
  (< 0.05), the model voted against the mechanism — KILLED on its
  own diagnosis, whatever the headline says. If the origin gate is
  > 0.3 and the origin state is load-bearing, the mechanism is
  genuinely in use.
- Interference check (mandatory at GPU-proof stage if it advances):
  val ppl with the origin read zeroed at eval. If zeroing IMPROVES
  val ppl, the origin state is actively harmful — KILLED, with the
  interference named.
- Verdict rule (stated up front): seq-256 screen mean clearly
  below 6.956 AND origin gate > 0.05 = ADVANCE to GPU proof test
  (d=128, seq 256, batch 32, 1500 steps, lr probe first, gated on
  the queued GPU seq-256 control). Screen mean within noise =
  CLOSED. Headline passes with gate ~0 = CLOSED on its own
  diagnosis.

## Prototype plan
- Model: `models.py` `TTTFastWeightLayer` gains a second state
  `W_origin (B, dk, dv)`, updated once (on the first chunk only)
  with the same analytic-gradient inner step, frozen thereafter,
  and a second read summed into the output with learned scalar
  gates (`nn.Parameter` x2, init 1.0 / 0.5). Behind a
  `--ttt-origin` flag (flag off = perblock exactly). The q/k/v/o
  projections are shared; no new projection matrices. Thread
  through `comp85.py` (guarded: cannot combine with a TTT swap,
  mixer swap, mheads, or another base-TTT modifier) and
  `train_comp85_charlm.py` (result fields `origin_gate`,
  `origin_gate_main`, `origin_norm`). Add the flag to
  `scripts/leak-check.py` and verify PASS before the screen.
- Smoke test: d=64, seq 256, 30 steps, seed 0, flag on. Criteria:
  params 488,428 EXACT (488,426 + 2 gate scalars); finite loss;
  val differs from the perblock smoke (12.856); origin gate ~0.5;
  ||W_origin|| well above 0.
- Screen: batch 33, both seeds, seq-256 protocol, via
  `scripts/cpu-screen/run_cpu_screen_seq256.sh`.
  Result files `results/cpu-screen-seq256-h1-origin-perblock.json`
  and `...-seed1.json`.
- Cost control: worst case ~15 min local CPU (smoke + 2 seeds).
  No Kaggle unless it advances.

## Sources
- Islam & Cong 2026, Bilateral Log-Linear Attention,
  arXiv:2611.18974 (abstract read Nov 28): origin-anchored
  second hierarchy; MQAR 76.37% -> 96.12%; RULER needle 26.97% ->
  50.03% at 6k context.
- Candidate 98: the original design doc for this mechanism
  (d=128 gate falsifier, never built).
- Candidate 27 (log-linear GDN): dead in this run — stated as a
  different device (a replacement mixing layer, not a second TTT
  state) so the two are not confused.
- Seq-256 control (batch 32): perblock val 6.913 (seed 0) /
  6.998 (seed 1), mean 6.956 — the comparator for this leg.

## Result (fill in only after running it)
CLOSED (tie) — seq-256 screen, batch 33, Nov 28 2026. Seed 0 val
6.914, seed 1 val 6.997, mean 6.956 — identical to the perblock
control mean 6.956 to three decimals (gap 0.000). Origin gate
0.467 / 0.449, gate_main 0.966 / 0.952, ||W_origin|| 0.146 / 0.136:
mechanism live, buys nothing. Recon 0.441 / 0.310 vs control
0.267 / 0.286 — the origin read slightly hurts reconstruction.
No GPU proof test. Files:
results/cpu-screen-seq256-h1-origin-perblock{,-seed1}.json.
