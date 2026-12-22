# Candidate 276 — Top-k sparse branch bounded conv LM

> Design Dec 15, 2026 ~05:58 EST during 262 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 263-275; driver dispatches.
> Evidence: branch output cand*gate is dense in every
> candidate; gate_sat ~0.3-0.5 and branch_ratio grows
> per block, so all 256 channels write to the stream
> every position. 264 MoE sparsifies whole experts,
> 267 VQ discretizes the stream; per-position channel
> sparsity inside the branch has never been tested.
> Sparse writes = less cross-channel interference in
> the residual stream at identical params.

## Hypothesis (one line)

214-form d256 whose per-block branch keeps only the
top 25% channels by |cand*gate| per position (rest
zeroed, kept values unscaled) beats dense exact
trunk by >0.1
val ppl at proof scale, because sparse branch writes
reduce interference while gate learns what to write.

## Why different / closed axes avoided

Not 264 MoE (no experts/routing params, sparsity is
within-branch channel selection by magnitude), not
267 VQ (values stay continuous, no codebook), not
dropout/stochastic depth (242 closed; mask is
deterministic magnitude-based, same at eval, not
train-only noise), not ReZero 266 (branch magnitude
unchanged for kept channels, no scale param).

## Arms

- (b) topk primary: exact-214 d256, each block branch
  masked to top-k=64 of 256 channels by |branch| per
  position, train and eval. Params/init identical (c).
- (c) DECISIVE dense exact-214 d256 (anchor ~3.8418
  @2.5e-3), same init/seeds.
- (d) random-k control: same k=64 per position/block,
  mask uniformly random per step (seeded per step,
  same mask pattern across seeds; eval mask seeded
  fixed per eval batch) — same sparsity level, no
  magnitude selection. (d) tying (b) = sparsity
  itself, not selection, is the lever.
Leak: mask depends only on same-position branch,
future-swap 0.0 eval b/c/d; leaky control mask from
future position branch must FAIL. Probe: realized
sparsity exactly 0.75 zeroed, kept-channel overlap
across adjacent positions, init b=c=d params, grad
nonzero (zeroed channels get zero grad that step —
record grad sparsity), RF lag6/lag7.
Protocol: proof-scale d256 batch32 1500, lr probe
first on (b) (topk grad flow differs; Dec 11 probe),
PASS gap (c)-(b) > 0.1 AND (d) worse than (b) by
> 0.02. 258 caveat: report (c) vs 3.8418 anchor.
Diagnostics: branch_ratio pre/post mask per block,
kept-channel entropy (dead channels?), gate/cand
stats, train/val gap, bucket CE.
Kill: gap <=0.1 or d-tie = KILLED, no k sweep rescue,
branch-sparsity axis closed.
