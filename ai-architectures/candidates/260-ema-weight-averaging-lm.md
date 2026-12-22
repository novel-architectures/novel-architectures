# Candidate 260 — EMA weight-averaging bounded conv LM

> Design Dec 15, 2026 ~00:24 EST during 254 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 255-259; driver dispatches.
> Evidence: proof legs end on a cosine tail still
> bouncing (clip fractions, seed spread ~0.01-0.03);
> eval weights are the final iterate only. EMA/SWA was
> only ever a stack-era gate (075), never on the
> exact-214 proof trunk. Zero extra params, zero extra
> training cost — pure estimator change.

## Hypothesis (one line)

Exact-214-form trunk evaluated at EMA weights
(decay 0.999, updated every step, bias-corrected)
beats the same trunk's final-iterate weights by >0.1
val ppl at proof scale, because 1500 steps is short
enough that iterate noise is a first-order loss term.

## Why different / closed axes avoided
Not optimizer (246 SAM changes the trajectory; EMA
only averages it), not objective (254), no architecture
change, params identical. (d) control: uniform tail
average of last 100 iterates (SWA-style snapshots every
10 steps) — if (d) ties (b), generic averaging, EMA
decay shape earns nothing; verdict still needs (c) gap.

## Arms
- (b) EMA decay 0.999 primary (pre-registered).
- (c) DECISIVE final-iterate exact-214-form, same runs'
  live weights (paired within seed — strongest control).
- (d) tail-average control as above.
Leak: EMA is weights-only, future-swap 0.0; leaky
control = EMA including a future-batch gradient step
must FAIL gate construction check. Probe: EMA-live
distance > 0 and shrinking late, init b=c=d shared.
Protocol: proof-scale leg d256 batch32 1500 lr probe
first (probe judged on live weights, as all proofs),
PASS gap (c)-(b) > 0.1 AND (d) worse than (b) by
> 0.02. Diagnostics: EMA-live param distance, per-seed
paired gaps. Kill: gap <=0.1 or d-tie = KILLED, no
decay rescue sweep.
