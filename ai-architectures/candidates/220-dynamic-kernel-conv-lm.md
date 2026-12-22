# Candidate 220 — Dynamic-kernel causal conv LM

> Design batch 220–221, Dec 14, 2026, during 216 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 217/218/219 queued ahead of this.
> 214 lesson: input-dependent gating on dense full conv is
> the strongest screen mechanism yet (beat (e) both lengths,
> gap +1.3240, miss +0.2158). 220 generalises input
> dependence from a gate to the kernel itself: per-position
> mixture of K learned conv kernels, coefficients from the
> current position only. Not MoE (138 hurt: routing tokens
> to expert compute); here every position uses all kernels,
> softly, inside the champion dense conv shape.

## Hypothesis (one line)

Per-position dynamic kernel mixing (K=4 kernels, softmax
coefficients from current hidden state) on a dense k2 conv
trunk beats the same trunk with uniform fixed coefficients
at matched params by >0.2 at seq256, because char LM local
rules are context-dependent and a fixed kernel must average
them.

## Why this is different

- Not 214/212 gating: no candidate/gate split; the conv
  weights themselves vary per position.
- Not 138 MoE: soft dense mixture, no top-k routing, no
  expert collapse/load-balance failure mode.
- Not 216 SWA: no attention/addressing; locality fixed k2.

## Architecture sketch

d~160-168 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl): 6 blocks pre-LN, each block K=4
FULL causal k2 conv kernels (left pad 1), coefficient net
Linear d->K softmax per position from pre-LN input (current
position only, causal), mixed kernel applied as sum_k
alpha_k(t) * (K_k * u)(t), GELU, 1x1 proj, residual, no
pos emb, tied head. Width/proj sized at impl so total
matches (e) despite K kernels (record exact). Screen lr
5e-3, warmup 10, batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) dynamic-kernel primary.
- (c) uniform coefficients DECISIVE: alpha = 1/K fixed,
  identical params AND init; DECISIVE (c)-(b) > 0.2 seq-256.
- (d) shuffled coefficients: alpha permuted across positions
  within sequence (same statistics, wrong positions; causal
  only if permutation uses past positions — record exact
  causal shuffle, e.g. alpha from lag-16 position); gap
  > 0.05 expected if position alignment matters.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: alpha entropy + per-kernel usage per block
(must not collapse to uniform or single kernel), buckets.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding + coefficient net
current-position only asserted, future-swap diff 0.0 b/c/d
both seq, future-coefficient leaky must FAIL. Grad probe:
every kernel + coefficient net grad nonzero every block,
RF lag6 nonzero / lag7 exactly 0 (record exact at impl).
Proof only on PASS/near-miss, lr probe first, second seed
if within ~0.15, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; alpha collapse (uniform or one-hot) is the risk
(log alpha entropy per block, first-batch assert finite);
pre-norm + residual + clip 1.0, fail-fast, grad probe as
above. Proof/16k lr probes as standing (probe past 2000
on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, dynamic kernels add
  nothing over fixed dense conv; input-dependent-weights
  axis closed at screen scale (gating 214 remains located).
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
