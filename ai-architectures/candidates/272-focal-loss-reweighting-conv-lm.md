# Candidate 272 — Focal-loss token reweighting bounded conv LM

> Design Dec 15, 2026 ~05:27 EST during 260 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 261-271; driver dispatches.
> Evidence: trunk is underfit (train/val gap ~0.03,
> 259), and a large share of char positions are near-
> deterministic (spaces, common bigrams) — plain CE
> spends most gradient mass where the model is already
> right. Nobody has touched per-token loss weighting
> on the exact-214 proof trunk (254 MTP changed the
> target, not the weighting).

## Hypothesis (one line)

Exact-214-form trunk trained with focal loss
(gamma=1, pre-registered, mean-normalized per batch
so effective lr scale is preserved) beats plain CE
by >0.1 val ppl at proof scale, because gradient
budget shifts from solved positions to informative
ones in a short 1500-step run.

## Why different / closed axes avoided
Not objective/aux-target (254 MTP closed), not
regularization/noise (242/246/259 closed — focal
adds no noise, it reallocates signal), not data
curriculum (190/194, order unchanged), params and
architecture identical, init b=c=d shared.
(d) control: random per-token weights drawn from the
same marginal distribution focal weights realize
(recorded from a pilot batch statistic, pre-registered
in pre-leg), independent of token difficulty — if (d)
ties (b), any gain is generic loss-scale jitter, not
difficulty targeting.

## Arms
- (b) focal gamma=1 primary (pre-registered, no sweep).
- (c) DECISIVE plain-CE exact-214-form d256
  (val ~3.8418 @2.5e-3 anchor).
- (d) random-weight control as above.
Leak: weights depend only on current-position logits
and target (standard CE already uses target); eval
future-swap 0.0; leaky control = weights computed
from future-token loss must FAIL train-mode swap.
Probe: realized weight distribution (mean/p50/p90),
gradient share of top-decile-loss tokens b vs c,
init b=c=d. Protocol: proof-scale leg d256 batch32
1500 lr probe first (probe on focal arm), PASS gap
(c)-(b) > 0.1 AND (d) worse than (b) by > 0.02.
Diagnostics: per-bucket CE, train/val gap, clip
fraction (focal may raise it — recorded, bars
unmoved). Kill: gap <=0.1 or d-tie = KILLED, no
gamma rescue sweep.
