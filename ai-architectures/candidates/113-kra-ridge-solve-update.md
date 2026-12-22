# Candidate 113 — KRA: proximal ridge solve as the fast-weight update

## Name
Kernel Ridge Attention transferred to comp101 — replace the single
gradient step on the fast weight with the exact proximal ridge
solution for the chunk.

## Core mechanism (in plain words)
Kernel Ridge Attention (arXiv:2611.23896, Nov 18, 2026) stores
associations through recursive ridge regression, using correlations
among past keys to determine how new observations modify memory
(covariance-guided updates), with a content-dependent
Ornstein–Uhlenbeck transition controlling retention. In controlled
language-modeling experiments it improves prediction quality over
attention and recurrent baselines and strengthens associative
recall. The transferable piece is the update itself: the base TTT
takes ONE gradient step on ||KW − V||² per chunk, while KRA solves
the regularised least-squares problem for the chunk — the step is
guided by the key covariance (KᵀK + λI)⁻¹ instead of being a raw
gradient. The kernel feature map (learned nonlinear features) and
the OU transition are NOT included: this leg isolates the ridge
solve. The closest killed cousin is DeltaProduct (multiple GD steps
per token, tied): but DeltaProduct iterates TOWARD the solution,
while this jumps to the exact regularised solution in one step,
with λ explicitly controlling retention of the old W.

## The comp101 mapping
Per chunk, replace W ← W − lr·grad with the proximal ridge solve
W ← W + (KᵀK + λI)⁻¹ Kᵀ(V − KW), λ = 16 (= chunk size, so the prior
counts as much as one chunk of data). Exact, differentiable
(torch.linalg.solve, dk=32 so the solve is trivial), applied to the
main W update only; consolidation unchanged. The learned inner lr
becomes unused for the main update in this variant (KRA has no
inner lr — the ridge IS the step); that is part of the transfer,
not a bug.

## Why it could beat a transformer
It is a different update rule, not a different gate or read: the
covariance preconditioning decorrelates the keys, so a chunk whose
keys are highly correlated does not overwrite the state along one
direction the way a raw gradient step does. The paper's LM gains
are in controlled experiments (not just recall), so the claim is
directly about prediction quality. And it costs zero params.

## What it would fail at
DeltaProduct already showed that moving toward the exact solution
(2 GD steps per token) buys nothing — the ridge solve may land in
the same place. With 16 pairs and a 32×32 W the chunk problem is
heavily underdetermined, so the solve leans hard on λ; λ=16 may be
too conservative (barely moves W) or too aggressive (fits chunk
noise). The OU retention transition — arguably the paper's other
half — is not included.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. Diagnostics: kra_step_norm
(mean Frobenius norm of the ridge step per chunk at eval) — near 0
the solve does nothing; well above 0 the update is live.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(kra=True, kra_lambda=16.0)` —
  proximal ridge solve replacing the GD step in the base chunk
  loop; zero params.
- `comp85.py`: `--ttt-kra` / `--ttt-kra-lambda`, base-TTT-modifier
  guards (exclusive with every TTT swap, mixer swap, mheads, every
  other base modifier, proteus/miras/ttcd, uTTT, select,
  deltaproduct, integral, swgdn, muir).
- `train_comp85_charlm.py`: `--ttt-kra`, `-kra` prefix,
  `ttt_kra` / `kra_lambda` / `kra_step_norm` result fields.
  `scripts/leak-check.py`: `--ttt-kra`.
- Params at d=64: 488,426 EXACT (zero new params).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,426 EXACT; val 14.282 (perblock
  14.287); step norm 1.86 (solve live); recon 0.236 — the ridge
  solve already fits chunks far better than the GD step at 30 steps.
- CPU screen, protocol v1: seed 0 val 8.246 / test 8.241 (control
  8.249, -0.003); seed 1 val 8.278 / test 8.222 (control 8.281,
  -0.003). Two-seed mean 8.262 vs perblock mean 8.265 (-0.003).
  Step norm 1.33 / 1.36 — the solve engages steadily. Recon
  0.173 / 0.194 vs perblock 0.353 / 0.270 — recon improves a lot
  while LM ties: the purest recon/LM dissociation yet.
- VERDICT: CLOSED (tie). The exact ridge solution fits each chunk
  far better and buys nothing on LM — confirming DeltaProduct's
  hint from the other direction: how exactly the chunk is fitted
  is not the lever. No GPU proof test.
- RUN NOTE: the first batch-31 launch died silently mid-run (no
  trainer process, no FAIL line, no traceback — cause unknown;
  the batch log held only the header). Re-ran the trainer directly
  (same flags, unbuffered log) and it completed in 82s; seed 1 was
  also run directly for the same reason. The batch file itself is
  fine; the death was in the launch, not the code.
  Files: `results/cpu-screen-g3-kra-perblock.json`,
  `results/cpu-screen-g3-kra-perblock-seed1.json`,
  `results/cpu-screen-smoke-g3-kra-perblock.json`.
