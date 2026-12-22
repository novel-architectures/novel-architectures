# Candidate 109 — DeltaProduct: multiple GD steps per token

> Numbering note: originally filed as candidate 105; renumbered to
> 109 on Nov 28, 2026 with the uTTT file (candidate-number race
> with a sibling worker's H-Net candidate 103 — see
> candidates/107-uttt-dense-shared-memory.md). This is the CPU
> screen-track worker's fourth leg (Nov 28, 2026), from the task queue
> (DeltaProduct, arXiv:2502.10297).

## Name
DeltaProduct on comp101+perblock — n_h gradient steps per token
instead of one chunk step.

## Core mechanism (in plain words)
DeltaNet's recurrence is one step of online gradient descent per token
on an associative-recall loss. DeltaProduct (Siems et al.,
arXiv:2502.10297, Feb 2025) takes multiple (n_h) steps per token
instead, so the state-transition matrix becomes a product of n_h
generalised Householder transformations (diagonal + rank-n_h instead
of diagonal + rank-1) — a tunable expressivity/efficiency knob that
improves state-tracking in finite precision and beats DeltaNet on
state-tracking and language modelling, with better length
extrapolation.

## The comp101 mapping
The base TTT's per-chunk update is ONE gradient step on the
chunk-mean reconstruction loss. DeltaProduct replaces it with n_h=2
sequential per-token steps inside each chunk: for each token j, twice,
recompute the residual against the UPDATED W and step. Each per-token
step is scaled by 1/C so one pass over the chunk matches the base
chunk-mean step in magnitude; the second pass refines what the first
left. The chunk read still happens BEFORE any update (causal_ttt),
and consolidation stays per-chunk, as in the base layer. Each GD step
on the associative-recall loss is one Householder factor in the
paper's terms, so n_h steps per token = n_h factors — the same
mechanism, applied to the base's batched chunk update.

## Why it could beat a transformer
It is the one axis no closed leg has touched: the NUMBER of inner
optimisation steps per token. Every other TTT leg changed the loss,
the gate, the memory's form, or the readout — none iterated the
update itself. The paper's gain is largest on state-tracking, and
comp101's stack/lattice already do the tracking; a stronger fast
weight could compound that.

## What it would fail at
Two steps per token could just be a 2x inner learning rate in
disguise (the 1/C scaling keeps one pass matched, but the second pass
still adds magnitude). If the win is only a step-size effect, the
fair-scoring rule's lr probe on the GPU proof test would catch it —
but the screen has no probe, so a screen win must be checked against
that confound before queueing. Also, iterated GD on the same chunk
can overfit the chunk (memorise the last 16 tokens at the expense of
older ones).

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. If it wins, the GPU proof test
gets the lr probe first (fair-scoring rule) to separate a real
mechanism win from a step-size effect.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(deltaproduct=True,
  deltaproduct_k=2)` — per-token sequential loop in the chunk loop
  (see candidate header); zero new params.
- `comp85.py`: `--ttt-deltaproduct` / `--ttt-deltaproduct-k`,
  base-TTT-modifier guards (exclusive with every TTT swap, mixer
  swap, mheads, every other base modifier, proteus/miras/ttcd, uTTT,
  and with `--ttt-select`).
- `train_comp85_charlm.py`: flags, `-deltaproduct` prefix,
  `ttt_deltaproduct` / `ttt_deltaproduct_k` result fields.
  `scripts/leak-check.py`: `--ttt-deltaproduct`.
- Params at d=64: 488,426 — EXACTLY perblock (zero new params).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,426 EXACT; val 14.2863 (perblock
  14.2867); recon 0.479 (vs ~0.63 base — the iterated update drives
  recon down as designed).
- CPU screen, protocol v1: seed 0 val 8.244 / test 8.243 (control
  8.249, -0.005); seed 1 val 8.275 / test 8.219 (control 8.281,
  -0.006). Two-seed mean 8.259 vs perblock mean 8.265 (-0.006).
  Recon 0.248 / 0.224 vs perblock 0.353 / 0.270 — the mechanism
  works (recon improves) and LM ties: recon/LM dissociation again.
  No lr probe was needed (no win to separate from a step-size
  effect — the gap is a tie, not a win).
- VERDICT: CLOSED (tie). Multiple GD steps per token buy nothing on
  LM at this scale. No GPU proof test.
  Files: `results/cpu-screen-f1-deltaproduct-perblock.json`,
  `results/cpu-screen-f1-deltaproduct-perblock-seed1.json`,
  `results/cpu-screen-smoke-f1-deltaproduct-perblock.json`.
