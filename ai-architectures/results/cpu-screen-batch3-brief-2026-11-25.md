# CPU screen batch 3 — Nov 25–26, 2026

Continuous CPU screening loop, batch 3. All runs CPU-only on this VM.
Harness: `scripts/cpu-screen/` (README.md there). Protocol v1: d=64,
seq-len 64, batch 8, steps 200, lr 5e-3, warmup 10, seed 0, WT2,
tau cosine 1.0→0.1, eval tau 0.1. ~6 min per test. All variants passed
`scripts/leak-check.py` (worst diff 0.000e+00) before running, and a
30-step smoke run confirmed finite loss and matched params for each.
New flags: `--ttt-decay`, `--ttt-mheads`, `--ttt-surgate` (models.py /
comp85.py / train_comp85_charlm.py / leak-check.py).

## Fresh mechanisms (literature search, Nov 25)

Searched arXiv (connector) and the public web for TTT / fast-weight /
recurrent-LM mechanisms published recently, excluding every closed
leg (DeltaNet, GDN-2, MARCH, Griffin, Focus, MoE, Hyperloop,
Longhorn, kNN-LM, Toaster, adaptlr, twotime, ntp, sleep-replay,
chunk-size, fixed hierarchy). Three fresh, implementable mechanisms:

- **g-decay — learned per-chunk forget/decay on the fast weight.**
  W <- lam * W before the gradient update, lam = clamp(0.5 +
  sigmoid(decay_proj(chunk-mean)), max=1.0), zero-init so lam
  starts at exactly 1.0 (base behavior) and can only learn to
  forget, never amplify. The retention axis. Anchor: E2-TTT
  (Zhong et al., arXiv:2608.21308, NeurIPS 2026) — token-wise
  momentum and decoupled decay dynamics are what the exact
  chunkwise kernel reproduces. The kernel itself was killed in
  the brief as a fidelity fix (our dynamics are already exact at
  seq 128); the decay *mechanism* as a learned gate was never
  tested. Distinct from adaptlr (which scales the step size):
  decay controls what the memory RETAINS.
- **h-mheads — multi-head fast weight, H=2, same total
  fast-weight params.** q/k split into 2 heads of dk/2=16, each
  with its own fast weight W_h (16x32), reads averaged over
  heads; v shared (each head reconstructs the same v from its
  own key slice). Runs its own chunk loop so the base loop is
  untouched; mutually exclusive with the other base-TTT flags.
  Anchor: structural probe — ParaTTT (Loo et al.,
  arXiv:2610.38255, Oct 28 2026, v2 Nov 14) shows
  multi-component / deep fast memories match or exceed Gated
  DeltaNet and Mamba-2 at 340M/1.3B; head structure of the
  *linear* fast weight itself was untested here.
- **i-surgate — surprisal-gated second fast weight.** W2 is
  updated ONLY on high-surprisal tokens — tokens whose inner
  reconstruction residual is above the chunk median — read
  summed with W. The mask is a function of the current chunk's
  (k, v) and W as of the previous chunk only, and W2 is read
  (causal) in later chunks, so no leak. W2 starts at zero.
  Reuses the two_timescale W2/slow2 buffers (mutually
  exclusive). Anchor: SR-TTT's surprisal-gated residual memory
  (arXiv:2603.06642) — route only incompressible tokens to a
  second memory, using the already-computed recon loss as the
  signal. HONEST NOTE: that paper's headline (+23% NIAH) was
  retracted in v2 (off-by-one leak + non-causal cache,
  corrected advantage zero) — this is a clean causal re-test of
  the mechanism *idea*, not a port of their implementation.
  Distinct from Select-TTT (killed in the brief: query-gated
  write, "the signal does not exist" in WT2 pretraining) — here
  the gate signal is the reconstruction loss, which exists in
  every chunk.

## Results (val ppl — screen numbers compare ONLY within the screen)

| test | val | test | bpc | sec | layer | verdict |
|---|---|---|---|---|---|---|
| c1 comp101 (control, batch 1) | 8.647 | 8.565 | 3.112 | 378 | ttt | control |
| g decay (learned forget gate) | 8.658 | 8.518 | 3.114 | 347 | ttt+decay | DEAD |
| h mheads (2-head fast weight) | 8.650 | 8.567 | 3.113 | 389 | ttt+mheads | DEAD |
| i surgate (surprisal-gated W2) | 8.652 | 8.573 | 3.113 | 377 | ttt+surgate | DEAD |

Noise floor: ±0.08 val ppl (seed-1 control, batch 1). A candidate
"looks promising" only if it beats c1 by >0.5. All three sit within
±0.011 of the control. None does. Nothing advances to a GPU proof
test — consistent with the Nov 25 ~22:20 standing rule (only scale
things that are EXTREMELY promising).

## Per-candidate notes

- **g-decay — dead, gate never engaged.** val 8.658 vs 8.647
  (+0.011, noise). decay_lam = 1.0 at eval — the learned
  projection never moved lam below 1.0, so the model never
  learned to forget in 200 steps. The retention axis is not
  the binding constraint, or the gate needs far more steps to
  learn. Params 468,011 (c1 467,946 + 65 for the decay
  projection). recon 0.707 (better than control 0.824) while
  the LM does not move — recon is not the binding constraint
  (consistent with batches 1–2). Lattice diagnostics
  essentially identical to c1 (zero 13.280 vs 14.258, mlp
  13.104 vs 13.971, ctrl 8.807 vs 8.774; stack ablation 9.135
  vs 8.958).
- **h-mheads — dead, mechanism engages, buys nothing.** val
  8.650 vs 8.647 (+0.003, noise). Both heads alive at eval
  (head norms 0.123 / 0.151 — neither dead, similar magnitude),
  so the split fast weight does hold content. But averaging
  two half-size fast weights is no better than one full fast
  weight. Params 467,946 — exactly the c1 control (same total
  fast-weight params, as designed). recon 0.856 (slightly
  worse than control 0.824). Lattice diagnostics identical to
  c1 (zero 14.292, mlp 14.011, ctrl 8.782, stack ablation
  8.968). Head structure of the fast weight is not a lever.
- **i-surgate — dead, mechanism engages, buys nothing.** val
  8.652 vs 8.647 (+0.005, noise). surgate_frac = 0.5 (median
  split writes half the tokens, as designed) and w2_norm =
  0.265 (W2 holds something), so the gate works and the second
  memory is populated. But a second memory for surprising
  tokens buys nothing at this scale. Params 467,946 — exactly
  the c1 control (no new parameters; W2 is a buffer). recon
  0.702 (better than control 0.824) while the LM does not move
  — recon is not the binding constraint. Lattice diagnostics
  identical to c1 (zero 14.299, mlp 14.013, ctrl 8.777, stack
  ablation 8.960). The SR-TTT mechanism idea, cleanly
  re-tested, does not move the LM here.

## Verdict

No candidate from batch 3 is promising. Nothing advances to a GPU
proof test. Three fresh literature mechanisms, three clean kills —
the screen keeps working as a filter: it reproduces the lattice
win (c1 beats c0 by 1.47) and kills everything that does not move
it. The pattern across batches 1–3 is now consistent: the learned
lattice is the mechanism, and small variations around the TTT
inner loop (LR scale, second timescale, NTP objective, sleep,
chunk size, decay, head structure, surprisal gating) do not move
the LM at this scale. The next batch needs a mechanism that is
NOT a TTT inner-loop variation — e.g., a different memory
structure or a different lattice/recurrence wiring.

Next ideas queued (not built): TTT-NTP + adaptlr combined (only
if one shows signal alone — neither did, deprioritised); any fresh
mechanism from the literature search that is not a TTT inner-loop
variation. The loop stays up: add a line to a new `batchN.txt`
and run `bash scripts/cpu-screen/run_cpu_screen_batch.sh`.
