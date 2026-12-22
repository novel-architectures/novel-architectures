# Candidate 111 — SWGDN: sliding-window attention over q/k/v before the delta-rule updates

## Name
SWGDN transferred to comp101 — content-dependent local aggregation of
the projected queries, keys and values before the TTT fast-weight updates.

## Core mechanism (in plain words)
Delta-rule linear attention (GDN2, KDA) learns its recurrent state by
online regression on key-value pairs. Song & Chen (arXiv:2611.33257,
Nov 24, 2026) argue the update RULE is only half the story — HOW the
learning pairs are constructed matters too. Their Sliding-Window Gated
DeltaNet replaces the short convolutions in Delta-Rule attention with
sliding-window attention that content-dependently aggregates the
projected q, k and v. Consecutive updates then see more similar
key-value pairs, and carrying the same token's information across
updates lets the state reinforce a previously learned association.
Applied to GDN2 and KDA it beats the original Delta-Rule baselines
across multiple benchmarks, without changing the state update
equations or the chunkwise parallel algorithm.

## The comp101 mapping
No closed leg has touched learning-pair construction — every TTT
variation so far changed the update rule, the read, or the write
gate. The base TTT has no short convolution (q/k/v are plain linear
projections), so the faithful minimal translation is the aggregation
itself, applied to the projected triple before the chunk loop:
for each token t, attention over the causal window [t-3, t] with
scores q_t·k_j/sqrt(dk), softmaxed, then the SAME weights aggregate
q, k and v. Window w=4 matches GDN's short-conv kernel size.
Zero new params — the weights come from the projected q/k.
Causal by construction (j <= t, mixing before the chunk loop, read
still before the chunk update).

## Why it could beat a transformer
It is a genuinely new axis (pair construction, not update/read/write)
with a paper-level win on two Delta-Rule variants, and it costs zero
params — a win would be a pure mechanism win. The reinforcement
story is also the most plausible fix for the screen's recurring
pattern: mechanisms engage and recon improves while LM ties, because
the state never consolidates an association strongly enough to use.

## What it would fail at
At seq 64 / chunk 16 the window spans 4 of 16 tokens in a chunk, so
the reinforcement is over at most ~4 updates per association — the
paper's gains are at long context where the same token recurs across
many updates. And the base TTT's chunk-mean gradient already averages
16 tokens' pairs per update, which may wash out the pair-similarity
gain. The q-mixing also perturbs the lattice-conditioned read query,
which could cost more than the write side gains.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. Diagnostics: swgdn_self_weight
(mean window-attention weight on the current token at eval) — near
1.0 the mixing collapsed to the identity (mechanism did not engage);
well below it the local aggregation is live.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(swgdn=True, swgdn_window=4)` —
  causal window attention over q/k/v after the projections (and
  lattice taps), before the chunk loop; zero params.
- `comp85.py`: `--ttt-swgdn` / `--ttt-swgdn-window`, base-TTT-modifier
  guards (exclusive with every TTT swap, mixer swap, mheads, every
  other base modifier, proteus/miras/ttcd, uTTT, select,
  deltaproduct, integral).
- `train_comp85_charlm.py`: `--ttt-swgdn`, `-swgdn` prefix,
  `ttt_swgdn` / `swgdn_window` / `swgdn_self_weight` result fields.
  `scripts/leak-check.py`: `--ttt-swgdn`.
- Params at d=64: 488,426 EXACT (zero new params).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,426 EXACT; val 14.287 (perblock
  14.287 — identical to 3 decimals at 30 steps); self-weight 0.267
  (mixing live, not collapsed to identity); recon 0.763.
- CPU screen, protocol v1: seed 0 val 8.248 / test 8.247 (control
  8.249, -0.001); seed 1 val 8.283 / test 8.219 (control 8.281,
  +0.002). Two-seed mean 8.266 vs perblock mean 8.265 (+0.001).
  Self-weight 0.267 at both seeds — the aggregation engages
  steadily and buys nothing. Recon 0.231 / 0.757 vs perblock
  0.353 / 0.270 — recon improves at seed 0, worsens at seed 1:
  the recon diagnostic itself is seed-noisy here, and LM ties
  either way.
- VERDICT: CLOSED (exact tie). Sliding-window aggregation of q/k/v
  buys nothing at this scale — the chunk-mean gradient already
  averages 16 tokens' pairs per update, which washes out the
  pair-similarity gain, and the same token rarely recurs across
  updates at seq 64. No GPU proof test.
  Files: `results/cpu-screen-g1-swgdn-perblock.json`,
  `results/cpu-screen-g1-swgdn-perblock-seed1.json`,
  `results/cpu-screen-smoke-g1-swgdn-perblock.json`.
