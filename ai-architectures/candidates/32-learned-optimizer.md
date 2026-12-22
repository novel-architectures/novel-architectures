# Candidate 32 — Learned Optimizer (meta-learned inner update rule)

## Name
Learned Optimizer (meta-learned test-time update rule)

## Core mechanism (in plain words)
Every fast-weight model in this run (TTT, DeltaNet,
Atlas) updates its memory with a HAND-DESIGNED rule — a
fixed formula written by a human (delta rule, Hebbian,
omega rule). This candidate replaces the hand-designed
rule with a LEARNED one: a small neural network that IS
the update rule. At each step the optimizer network looks
at per-parameter features — the gradient, the current
weight, running averages of the gradient, the loss, and
training progress — and outputs the update (a magnitude
and a direction) for that parameter. It is meta-trained:
unroll K inner steps of the fast-weight model on a task,
take the final held-out loss as the meta-loss, and
backpropagate through the whole unrolled inner loop to
train the optimizer's own weights. The optimizer is
shared across all parameters and all tasks, so it has to
learn a general rule, not memorize one task. Two scopes:
(a) the tractable toy version — replace the fixed Delta
rule inside the TTT/DeltaNet fast-weight update with the
learned per-parameter MLP, same state size; (b) the full
version — replace AdamW for the whole model, deferred,
needs VeLO-scale meta-training and is out of scope for
this box. Start with (a).

## Why it could beat a transformer
- This is the most on-goal candidate in the batch for
  Thomas's recursive-intelligence goal: a model that
  learns HOW to learn is one step from a model that
  improves its own learning. The update rule is the
  model's learning algorithm, and in every other
  candidate that algorithm is human-written. TRM+attn
  wins recall by recursing harder, TTT wins LM by
  writing more memory — but the WRITING rule itself is
  hand-designed in all of them. A learned rule can
  discover things no hand rule has: per-parameter
  adaptive schedules, loss-aware gating (write hard when
  loss is high, freeze when it is low), task-conditional
  updates.
- Published evidence that the mechanism works:
  Andrychowicz et al. 2016 showed a learned optimizer
  can beat hand-designed ones on the tasks it
  meta-trains on; VeLO (Metz et al. 2022) scaled that
  to beating tuned Adam across many tasks; Celo (2025)
  got the same meta-generalization in 12-24 GPU hours.
  Our meta-task distribution is VERY narrow (5 synthetic
  tasks, d=64) — that is exactly the regime where a
  learned optimizer should work: meta-train on 4 tasks,
  test on the 5th.
- It composes with what already works: the fast-weight
  state stays the same size, only the rule that writes
  into it changes. If it works, it upgrades every
  fast-weight candidate in the run (TTT hybrids, DeltaNet,
  Atlas) at once — one learned rule, many models. If
  MoR (candidate 28) also works, the combination is a
  model that learns both how long to think per token and
  how to update its own memory while thinking.

## What it would fail at
- Meta-generalization is the known failure mode — VeLO
  itself collapses on wider, deeper, or longer problems
  than it meta-trained on (muLOs paper, ICLR 2026). At
  toy scale the optimizer can memorize the meta-training
  tasks instead of learning a rule: it learns "MQAR
  wants big writes at step 100" rather than a general
  update. The held-out-task falsifier below exists to
  catch exactly this.
- Meta-training through unrolled inner loops is unstable:
  gradients through K steps explode or vanish, and the
  optimizer can learn to output huge updates that
  diverge the inner model. The classic learned-optimizer
  failure is divergence, not underperformance — the
  stability falsifier below is a kill criterion, not a
  diagnostic.
- Cost: meta-training is Kx the cost of one inner run
  (unroll 20 steps = 20x memory for the backward pass),
  so on a 4-CPU box this is the most expensive candidate
  per result in the batch. Scope it hard: K=20 max,
  small optimizer MLP, few meta-steps, smoke test first.
- The honest ceiling: at d=64 with 2000-step tasks,
  AdamW is already near-optimal for the outer loop, and
  the Delta rule is already good for the inner loop. The
  learned rule's edge may be real but small, and a small
  edge at toy scale is hard to distinguish from noise
  (see the switch seed split: 42% vs 82% from init
  alone). Run the hand-designed twin at the same seed
  and report both numbers — do not claim a win on a
  1-point gap.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): the learned-rule fast-weight model
  must beat the best hand-designed rule at the same
  state size — the DeltaNet-2 / TTT hybrid baseline. Bar:
  beat 86.5% (TRM+attn) OR beat the DeltaNet/TTT
  baseline it replaces by >= 3 points at the same steps.
  If it does not beat its own hand-designed twin, kill
  it — the learned rule added complexity for nothing.
- Meta-generalization (the real test): meta-train on
  copy + switch + charlm, test the FROZEN optimizer on
  MQAR (never meta-trained on). If MQAR with the frozen
  optimizer is within 5 points of the optimizer
  meta-trained ON MQAR, the rule generalized — keep it.
  If it collapses (below the hand-designed baseline or
  diverges), the rule memorized — kill it, and say so
  plainly.
- Stability: if the optimizer diverges (NaN / loss
  explosion) on ANY held-out task, that is a kill on the
  stability criterion even if MQAR passes — an optimizer
  that only works on its training tasks is not an
  optimizer.
- Ablation (mandatory): same fast-weight model with the
  hand-designed Delta rule at the same seed and steps.
  Report both numbers side by side. If the learned rule
  is worse than its own hand-designed twin, say so — the
  finding is "learned rule < hand rule at toy scale",
  not "learned optimizers don't work".

## Prototype plan
- New file prototypes/torch_lab/lopt.py:
  `LearnedOptimizer(nn.Module)` — per-parameter MLP,
  small_fc_lopt style. Inputs per parameter (5
  features): gradient (normalized by its running RMS),
  current parameter value, EMA of gradient (beta 0.9),
  EMA of squared gradient, step fraction t/T. Hidden 32,
  outputs magnitude m (softplus) and direction d (tanh);
  update = -m * d. Init the last layer to near-zero so
  the first updates are tiny — the optimizer must LEARN
  to move, not start by exploding. (~1-2k params total.)
- Replace the update rule inside a fast-weight layer:
  new `LoptFastWeight` layer in models.py wrapping the
  existing fast-weight state (reuse the DeltaNet/TTT
  memory matrix), where the write step calls the learned
  optimizer instead of the delta rule. The optimizer
  network is SHARED across all parameters of the layer
  (same weights for every parameter — that is what makes
  it a general rule, not a per-parameter table).
- Meta-training loop (new script
  prototypes/torch_lab/meta_train.py): outer loop over
  meta-tasks (copy, switch, charlm first); inner loop:
  clone the fast-weight model fresh, run K=20 inner
  steps with the learned optimizer doing the updates
  (unrolled, keeping the graph), meta-loss = held-out
  loss after K steps; backprop through the unrolled loop
  into the optimizer's weights only (inner model weights
  are re-initialized each meta-step — the optimizer is
  the only thing that learns across meta-steps).
  Truncated BPTT: K=20 max, gradient clip on the
  meta-gradient (norm 1.0). Meta-optimizer: AdamW lr
  1e-3 on the optimizer's own weights.
- Cost control: K=20 unroll, d=64, batch 64 — expect
  ~5-10x the wall time of a single 2000-step run for one
  meta-training run of ~200 meta-steps. Do the smoke test
  first: K=5, 10 meta-steps, check finite meta-loss and
  that the learned updates are non-zero and
  non-exploding.
- Tasks, steps, LR: inner tasks mqar 2000 (headline),
  copy 1500, switch 2000, charlm 1500, parity 1000
  (secondary). Inner LR is REPLACED by the learned rule
  (no AdamW inside) — the learned optimizer's outputs
  ARE the step sizes. Outer meta-LR 1e-3.
- Smoke test: K=5 unroll on copy, 10 meta-steps.
  Criteria: finite meta-loss, learned update magnitudes
  in (1e-4, 1e-1), no NaN. Then meta-train 200
  meta-steps on copy+switch, test frozen on MQAR.
- Diagnostics: log the learned update magnitude
  distribution (mean, max) per meta-step in the result
  JSON — a collapsed optimizer shows up as all-zero or
  all-identical updates, and that is a finding, not a
  bug to paper over.

## Sources
- Andrychowicz et al., "Learning to Learn by Gradient
  Descent by Gradient Descent", NeurIPS 2016. The
  original learned optimizer: a small network that
  outputs per-parameter updates, meta-trained by
  unrolling the inner loop. Abstract-level claim
  verified via the Celo paper's background section.
- Metz et al., "VeLO: Training Versatile Learned
  Optimizers", 2022. Scaled learned optimizers to beat
  tuned Adam across many tasks; cost 4000 TPU-months;
  known failure: poor meta-generalization to wider,
  deeper, longer problems than meta-trained on.
- Celo, "Training Versatile Learned Optimizers on a
  Compute Diet", arXiv:2501.12670. Same meta-generalization
  as VeLO in 12-24 GPU hours; the tractability proof for
  the narrow-distribution version of this candidate.
  Code: github.com/amoudgl/celo.
- muLOs, "Train Small, Generalize Large: Unlocking
  Learned Optimizer Meta-Generalization with muLOs",
  ICLR 2026. Derives Maximal Update Parametrization for
  learned optimizers; the fix if the optimizer fails to
  generalize to wider models is to muP the update
  formula, not just meta-train longer.
  Code: github.com/bentherien/mu_learned_optimization.
- Gated DeltaNet-2 (candidate 26) and TTT hybrids
  (candidates 6-8) are the hand-designed rules this must
  beat — the baselines live in the same torch_lab.

## Result (fill in only after running it)
