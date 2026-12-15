# Candidate 270 — Born-again self-distillation conv LM

> Design Dec 15, 2026 ~05:12 EST during 259 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 260-269; driver dispatches.
> Evidence: trunk at 1500 steps is data/compute-starved
> (val ~3.84, train loss still falling); dark knowledge
> from a same-size teacher is a training-signal axis
> never run here (254 MTP aux hurt, but that changed
> the target positions, not the target distribution).

## Hypothesis (one line)

Exact-214-form student trained 1500 steps on
alpha*hard CE + (1-alpha)*KL to a frozen same-trunk
teacher (trained 1500 steps, different seed) beats a
compute-matched hard-label trunk by >0.1 val ppl at
proof scale, because soft targets carry per-context
uncertainty hard chars do not.

## Why different / closed axes avoided
Not aux-position loss (254), not input noise (259),
not label smoothing (uniform softening — teacher
distribution is context-specific). Compute fairness:
teacher training counts; (c) gets matched total steps
(3000 hard steps or 1500+1500 continued, pre-register
one) so gain is not just extra compute. (d) control:
shuffled-teacher logits (teacher distribution from a
batch-rolled partner position) — if (d) ties (b),
generic softening, not dark knowledge.

## Arms
- (b) distill alpha=0.5, T=1 (pre-registered, no sweep).
- (c) DECISIVE compute-matched hard-label exact-214.
- (d) shuffled-teacher control, same alpha/compute.
Leak: teacher sees same input x only (positions <=t
via causal trunk), eval student future-swap 0.0;
leaky = teacher on future-shifted input must FAIL.
Probe: teacher val recorded, KL magnitude, init
student b=d shared, teacher frozen (no grad).
Protocol: proof d256 batch32, student 1500 + teacher
1500 (timing guard covers both), lr probe first,
PASS gap (c)-(b) >0.1 AND (d)-(b) >0.02.
Diagnostics: KL/CE split, teacher-student agreement,
train/val gap. Kill: gap <=0.1 or d-tie = KILLED,
no alpha/T rescue sweep.
