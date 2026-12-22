# Candidate 227 — Legendre (HiPPO) polynomial memory + bounded gated conv LM

> Design batch 226-227, Dec 14, 2026, during 219 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 220-225 queued ahead of this.
> 214 trunk RF is lag6; width binds (218), depth does not
> help, retrieval/routing/reservoir axes are dead or
> queued (217/225). Exact polynomial-history state is
> the one long-context mechanism not yet tried here:
> deterministic, no addressing, no learned decay lottery.

## Hypothesis (one line)

A fixed Legendre-polynomial memory state (exact HiPPO
recurrence over a sliding window, read out per position
into the 214 bounded gated trunk) beats the same trunk
widened to matched params by >0.2 at seq256, because
seq256 is where the lag6 trunk starves and polynomial
coefficients give it compressed long history for free.

## Why this is different

- Not 225 reservoir: state basis is exact Legendre, not
  frozen random; readout is the only learned part.
- Not 211 RWKV: no learned per-channel decay, no WKV;
  uniform polynomial basis over a fixed window.
- Not 217 product-key / MoE: no addressing or routing;
  every position reads the same deterministic state.

## Architecture sketch

Input char emb d~152-168 (exact at impl, params near
(e) 875,120 counting readout): per channel-group
Legendre state order N=16 over window W=128 (exact
recurrence, causal, state at t uses x[<=t] only),
linear readout N->d summed at trunk input (or block 3,
recorded at impl, one choice pre-registered), then 6L
bounded gated k2 dil1 blocks (214 block), residual,
no pos emb, tied head. Screen lr 5e-3, warmup 10,
batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) Legendre-memory primary.
- (c) no-memory decisive: readout/state removed, trunk
  widened to matched total params (214-shape family).
  DECISIVE (c)-(b) > 0.2 seq-256.
- (d) shuffled-coefficients: Legendre orders permuted
  before readout (same state statistics, wrong basis
  identity); gap > 0.05 expected if polynomial identity
  is the mechanism. (Uniform-decay state is the
  fallback ablation if permute proves degenerate at
  impl — choice recorded pre-leg, not after results.)
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: state coefficient norms by order, readout
norm share vs char emb, gate mean/sat per block.
Dead-state check: high-order coeff norm ~0 recorded
as mechanism failure, not tuned mid-screen.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both
bars AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2,
worst miss <=0.15) proof-eligible; gap>0.2 miss>0.15
LOCATED; gap <=0.2 KILLED. Leak gate: state uses
x[<=t] only, future-swap diff 0.0 b/c/d both seq,
full-window leaky (state includes future) must FAIL.
Grad probe: readout grad nonzero, state-path grad to
lag-100 input nonzero / beyond window exactly 0, gate
grad nonzero. Proof only on PASS/near-miss, lr probe
first, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

State is fixed linear recurrence (no learned feedback):
blow-up path is coefficient growth with window/order —
normalize basis, first-batch state-norm assert, log
per-order norms; readout init small; pre-norm +
residual + clip 1.0, fail-fast. Proof/16k lr probes
as standing (probe past 2000 on exact schedule).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, exact polynomial
  history adds nothing over widened trunk; long-context
  state axis closed alongside reservoir/RWKV outcomes.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
