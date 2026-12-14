# Candidate 222 — Quadratic factorization-cross layer on dense conv trunk LM

> Design batch 222–223, Dec 14, 2026, during 217 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 218/219/220/221 queued ahead of this.
> Evidence: 214 bounded gating (multiplicative sigmoid x
> tanh candidate) is the strongest recent mechanism —
> first arm to beat (e) both lengths. 222 tests the other
> multiplicative shape: an explicit quadratic form over
> channels (factorization-machine crosses), where pairs of
> features interact through learned low-rank factors
> instead of a gate deciding how much candidate passes.

## Hypothesis (one line)

A factorization-machine quadratic-cross layer (low-rank
pairwise channel products) mid-stack on a dense k2 conv
trunk beats the same trunk widened to matched params by
>0.2 at seq256, because explicit second-order feature
interactions capture char-context conjunctions that
additive conv+MLP layers approximate poorly at screen
scale.

## Why this is different

- Not 214/212 gating: no sigmoid gate, no candidate
  stream; output is a quadratic form sum over channel
  pairs via factor embeddings, sign-free products.
- Not 140 bigram embeddings: crosses are over learned
  hidden channels mid-stack, not input char pairs.
- Not attention: per-position only, no cross-position
  addressing (216 closed local attention anyway).

## Architecture sketch

d~128-144 screen (params near (e) 875,120 counting factor
table, exact asserted ±20%, recorded at impl): 5 dense k2
dil1 conv blocks pre-LN (208/217 shape) + 1 FM cross
layer mid-stack: pre-LN, factor embeddings V (d x r,
r~32-64), cross = 0.5 * [(sum_i v_i h_i)^2 - sum_i
(v_i h_i)^2] per factor dim, proj r->d, residual; tied
head, no pos emb. Trunk narrower than (c) by construction,
recorded. Screen lr 5e-3, warmup 10, batch 8. Proof d=256
seq-256 batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) conv + FM quadratic-cross primary.
- (c) no-cross decisive: cross layer removed, trunk
  widened to matched total params. DECISIVE (c)-(b) > 0.2
  seq-256.
- (d) shuffled-factor cross: factor rows permuted across
  channels (same table/params/statistics, wrong channel
  pairings); gap > 0.05 expected if learned pairings are
  the mechanism.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: cross output RMS vs residual RMS, factor row
norm spread (dead channels), cross-term sign balance,
buckets. If cross RMS collapses to ~0, recorded as
mechanism failure, not tuned away mid-screen.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: cross layer is per-position
(current hidden only) asserted, future-swap diff 0.0 b/c/d
both seq, leaky control (cross input pooled over full
sequence) must FAIL. Grad probe: factor table + proj grad
nonzero, shuffled arm init bit-identical to (b). Proof
only on PASS/near-miss, lr probe first, no GPU while 204
owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; quadratic form can blow up if hidden/factor
norms grow (product of two learned quantities) — log
cross RMS + factor norms, first-batch assert finite,
pre-LN bounds cross input; sparse-ish factor updates at
lr 5e-3 watched via grad norm + clip fraction; residual +
clip 1.0, fail-fast. Proof/16k lr probes as standing
(probe past 2000 on exact schedule before any 16k; factor
rank scaling at proof recorded before launch).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, explicit quadratic
  crosses add nothing over widened conv; second-order
  interaction axis closed.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
