# Candidate 273 — Small-batch long-trajectory bounded conv LM

> Design Dec 15, 2026 ~05:40 EST during 261 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 262-272; driver dispatches.
> Evidence: every architecture mechanism Dec 14-15 at
> proof scale was worth +0.00..0.06 or hurt (251-260);
> the trunk is underfit (train/val gap ~0.03, 259) and
> all legs used batch32 x 1500 steps = 1500 optimizer
> updates. Update count itself has never been varied
> token-matched. 4x more updates at same tokens is a
> bigger lever than any mechanism tried if optimization,
> not capacity/context, is the binding constraint.

## Hypothesis (one line)

Exact-214-form d256 trained batch8 x 6000 steps
(token-matched to batch32 x 1500) beats batch32 x 1500
by >0.1 val ppl at proof scale, because 4x optimizer
updates fit the underfit trunk further per token.

## Why different / closed axes avoided

Not lr sweep (probe picks lr per arm family as usual;
batch is the variable), not longer training (tokens
matched exact: 6000x8x256 = 1500x32x256), not
curriculum/data-order (190-196; same batch seeds,
sub-batches are quarters of the same stream), not
regularization (242/246/259 closed). Warmup/schedule
scale with steps (warmup 400, cosine over 6000) —
recorded, part of trajectory definition.

## Arms

- (b) small-batch primary: exact-214 d256, batch8,
  6000 steps, seeds 0,1, init identical to (c).
- (c) DECISIVE batch32 x 1500 exact-214 d256 (anchor
  ~3.8418 @2.5e-3), same init/seeds.
- (d) large-batch control: batch64 x 750 steps,
  token-matched, same init — opposite trajectory
  direction. (d) tying/beating (b) = update count is
  not the lever, batch noise direction wrong.
Leak: identical trunk, future-swap 0.0 eval b/c/d;
leaky control future-tap must FAIL. Probe: tokens
matched asserted, init b=c=d, grad/RF lag6/lag7.
Timing guard FIRST with batch8 s/step (6000 steps x2
seeds is the long pole; abort/project before probes,
256 lesson; probe 1600 steps batch8 exact schedule).
Protocol: lr probe first on (b) (grid may need lower
lr at batch8: 1.25e-3/2.5e-3/5e-3 pre-registered),
PASS gap (c)-(b) > 0.1 AND (d) worse than (b) by
> 0.02. 258 caveat: report (c) vs 3.8418 anchor.
Diagnostics: train/val gap per arm, clip fraction,
grad-norm mean (batch-noise scale), loss vs tokens
curve checkpoints. Kill: gap <=0.1 or d-tie = KILLED,
no batch-size sweep rescue, trajectory axis closed.
