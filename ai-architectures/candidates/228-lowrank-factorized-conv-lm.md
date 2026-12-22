# Candidate 228 — Low-rank factorized bounded conv LM

> Design batch 228–229, Dec 14, 2026, during 220 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 221–227 queued ahead of this.
> Evidence: 218 proved width binds (deep-narrow 9L d140
> lost seq256 by 0.45 to 6L d168); 214 bounded gated
> FULL conv is the champion trunk but spends ~113k
> params/block on dense d x 2d k2 kernels. 228 asks
> whether those kernels are rank-wasteful: factorize
> the conv across channels (CP-style bottleneck) and
> spend the savings on width d~248 at matched params.

## Hypothesis (one line)

A bounded gated conv trunk at d~248 whose k2 kernels
are channel-factorized through a rank-s bottleneck
(W[o,i,tap] = sum_s U[o,s] V[i,s] w[s,tap]) beats the
same factorized trunk at d168 with rank raised to
matched params by >0.2 at seq256, because width binds
(218) and dense kernels waste params on rank the
200-step screen cannot use.

## Why this is different

- Not 210 separable conv: depthwise-separable lost
  badly (7.43/9.35); this keeps a dense channel mix
  on both sides of a learned bottleneck, bounded
  tanh x sigmoid candidate/gate as in 214.
- Not 222 FM crosses: no pairwise channel products;
  this is kernel parameter allocation, not a new
  interaction term.
- Not 218 depth/width: same depth 6L, width bought
  by factorization, not by removing layers.

## Architecture sketch

d~248 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl): 6 blocks pre-LN, each block
factorized bounded conv: 1x1 V: d->s (s~128), per-
channel k2 temporal weights w[s,2] causal (left pad
1), 1x1 U: s->2d, split tanh candidate x sigmoid
gate (gate bias +1), residual, no pos emb, tied head.
Screen lr 5e-3, warmup 10, batch 8. Proof d=384
seq-256 batch 32 1500 (width scaled, s scaled).

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) wide factorized primary (d~248, s~128).
- (c) narrow factorized DECISIVE: d168, s raised so
  total params match (b); DECISIVE (c)-(b) > 0.2
  seq-256 isolates width-bought-by-factorization.
- (d) frozen-random V: V fixed at init (U/w train),
  same params; gap > 0.05 expected if learned input
  projection matters vs random-feature bottleneck
  (219 capacity lesson makes this a real possibility).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: bottleneck activation RMS, effective
rank of U@diag(w)@V per block, gate mean/saturation,
buckets. Rank collapse to <8 recorded, not tuned.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding only asserted,
future-swap diff 0.0 b/c/d both seq, centered-kernel
leaky must FAIL. Grad probe: V/U/w grad nonzero every
block (V grad exactly 0 in (d) by design), RF lag6
nonzero / lag7 exactly 0 (record exact at impl).
Proof only on PASS/near-miss, lr probe first, second seed
if within ~0.15, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; bottleneck scale imbalance (V/U product
variance) is the risk (log bottleneck RMS + gate
stats, first-batch assert finite; init V/U scaled so
product matches full-conv init variance, recorded);
pre-norm + residual + clip 1.0, fail-fast, grad probe
as above. Proof/16k lr probes as standing (probe past
2000 on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, factorization-
  bought width adds nothing; dense-kernel allocation
  stands, width must be bought another way.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
