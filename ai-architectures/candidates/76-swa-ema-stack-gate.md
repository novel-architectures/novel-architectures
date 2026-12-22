# Candidate 76 — SWA / EMA Stack Gate (weight averaging over the training trajectory, evaluated on the seed-0 gate)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 73. This is the first-priority phase-18
> candidate: the cheapest test in the phase (~650 s per seed) aimed at the
> run's #1 open problem, the 68/70 stack's init-dependence. It is 70's third
> named follow-up slot (after the constant anchor and before Professor
> Forcing), attacked from the opposite side: not more supervision, but
> averaging over the trajectory so the evaluated weights never sit in the
> sharp late-training basin.

## Name
SWA / EMA Stack Gate (an exponential moving average of the weights during the
68 gate training; the gate is evaluated on the averaged weights, not the
final ones)

## Core mechanism (in plain words)
70's verdict is precise: the trigger fixes shallow drift (the joint's probe
fell 0.325 → 0.134 after one episode) but not a settled wrong basin (seed 0's
probe rose 0.164 → 0.736 through two full-supervision episodes while the
controller sat at depth 26.9, popping 3.9%). Drift at this scale is structural
once the controller has committed, and a schedule — even a closed-loop one —
does not un-commit it. Every fix so far has tried to change what the
controller is TAUGHT. This candidate changes what weights are EVALUATED.

During the 68 gate training (unchanged — same teacher forcing, same aux
action loss, same entropy floor), maintain an exponential moving average of
the parameters: θ_ema ← 0.999·θ_ema + 0.001·θ after each step, starting at
step 600 (when the teacher forcing ends and the controller starts
free-running — the averaging window covers exactly the drift period, not the
supervised period). At eval, use θ_ema, not θ. The averaged weights are a
point in the middle of the trajectory's late-training wander, including
pre-drift states — a wider, flatter point than the final sharp one. If the
seed-0 failure is a late-training phenomenon (the controller commits to the
wrong basin in the last ~800 steps and then sharpens into it), the averaged
weights should sit outside that basin and the gate should pass. If the basin
is entered early (before step 600, or during the supervised period), the
average is inside it too and the gate fails the same way — which is itself
the diagnosis 70's follow-ups need: WHEN the basin is entered.

This is a training procedure, not a new architecture — stated plainly. The
claim is not "a new stack", it is "the stack's failure is a sharp-minimum /
late-commit phenomenon, and averaging fixes it". The falsifier is about the
gate, not about a mechanism claim: if EMA passes seed 0, the init-fragility
line closes by a procedure, and the composition stack becomes seed-robust
without any new supervision.

## Why it could beat a transformer
- It attacks the exact finding 70 left open, with the strongest precedent in
  this phase for a weight-space fix. Izmailov et al. 2018, SWA,
  arXiv:1803.05407 — averaging weights along the trajectory leads to wider
  optima and better generalization (2,118 citations). Wortsman et al. 2022,
  Model Soups, arXiv:2203.05482 — averaging the weights of fine-tuned
  models improves accuracy with no inference cost (1,957 citations). The
  stack's drift IS a sharp-minimum story by its own numbers: the probe loss
  rises monotonically 0.164 → 0.736 while the task loss stays at 0.000 —
  the controller is sliding into a narrow region that solves the task and
  loses the circuit. Averaging is the textbook response to exactly that.
- It is the cheapest decisive test in the whole run. One gate run per seed,
  ~650 s each, on the existing 68 trainer plus an EMA accumulator (~20
  lines). No new model, no new task, no new diagnostic machinery beyond
  logging the EMA-vs-raw split. If it passes seed 0, a line that has
  survived teacher forcing, an entropy floor, and closed-loop re-supervision
  closes in ~20 minutes of CPU.
- Its failure is informative in a way a schedule tweak is not. The EMA
  start step (600) is a probe of WHEN the basin is entered: if EMA-from-600
  fails, the basin is entered at or before 600, and the constant-anchor
  follow-up (which pins the controller during the supervised period) inherits
  a sharper hypothesis than 70 gave it. If EMA-from-600 passes but
  EMA-from-1200 fails, the basin is entered between 600 and 1200 — the
  follow-up is a two-point EMA ablation, already written below.
- It cannot break the passing seed by construction in a way that hides: the
  seed-1 guard runs the identical protocol, and if EMA breaks seed 1 while
  fixing seed 0, the verdict is WEAKENED PASS with the trade stated, not a
  clean pass.

## What it would fail at
- The basin could be entered early. If the controller commits to the
  push-heavy circuit during the supervised period (steps 0–600) or
  immediately after, the EMA window (600–2000) averages points that are all
  inside the wrong basin, and the averaged weights fail the gate exactly
  like the raw ones. The EMA-start ablation (below) is the test: EMA from
  step 0 vs from step 600 — if neither rescues seed 0, the basin is entered
  before the averaging can help, and the anchor/Professor-Forcing follow-ups
  inherit that.
- Averaging could blur the circuit instead of rescuing it. The gold circuit
  is a sharp phase split (push 68.3% / noop 91.2% / pop 62.6% on seed 1);
  averaging weights across a trajectory that wanders between circuits could
  produce weights that implement NO circuit — rcopy falls, pop stays low,
  and the gate fails on the task leg instead of the pop leg. The rcopy leg
  catches this: an EMA gate with rcopy < 90% is a blur failure, reported as
  such, distinct from a basin failure.
- The EMA decay could be wrong. 0.999 over 1400 steps gives an effective
  window of ~1000 steps — long enough to include pre-drift states, short
  enough to forget the supervised period. If 0.999 is too fast (window too
  short, average ≈ final weights) the test is vacuous; if too slow (window
  too long, average ≈ supervised-period weights) the test measures the
  teacher, not the trajectory. The diagnostic guards this: report the EMA
  weights' distance from the raw weights and from the step-600 checkpoint
  (||θ_ema − θ_final|| vs ||θ_ema − θ_600||); if θ_ema ≈ θ_final, the decay
  was too fast and the run is a build check, not a test.
- The probe loss could stay high while the gate passes. The gate's pop leg
  and the drift diagnostic (probe ≤ 0.30) are separate legs for a reason:
  a model can pop correctly while its probe loss stays high (the probe
  reads a different layer, or the circuit changed shape). The falsifier
  requires both — a pop pass with probe > 0.30 is a WEAKENED PASS with the
  drift claim explicitly failed, same discipline as 68's seed-0 verdict.

## What would falsify it (a test that could kill it)
- Gate seed 0 with EMA weights (mandatory, FIRST): the 68 gate protocol
  verbatim (rcopy-only, 2000 steps, AdamW lr 2e-3, teacher forcing 1.0 → 0
  over steps 0–600, aux action CE cosine 1.0 → 0 over steps 0–1200, entropy
  floor 0.5·max(0, 0.5 − H) while tau > 0.5), with the EMA accumulator on
  from step 600, decay 0.999. Evaluated on θ_ema: rcopy ≥ 90% AND pop ≥ 10%
  AND depth ≥ 2.0 AND probe act loss ≤ 0.30. Raw seed 0 failed pop 6.2%
  (68) / 3.9% (70) and probe 0.736 (70) — every leg must flip. Both seeds
  must be measured (see below); seed 0 is the discriminating one.
- Gate seed 1 with EMA weights (mandatory guard): same protocol, seed 1.
  rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe ≤ 0.30 — the passing
  seed must stay passing under EMA. If EMA fixes seed 0 but breaks seed 1,
  the verdict is WEAKENED PASS (the fix trades one init for another), and
  the composition line stays open on the same terms as 68/70.
- EMA-vs-raw diagnostic (mandatory, report it): the gold split (input push
  / mid noop / output pop) and entropy trajectory for θ_ema vs θ_raw on
  both seeds, plus ||θ_ema − θ_final|| and ||θ_ema − θ_600||. The mechanism
  claim is that the averaged weights sit outside the late basin: the
  diagnostic must show the EMA gold split closer to the gold schedule
  (output pop ≥ 40%) than the raw split on seed 0 (output pop 7.8% in 70).
  If the gate passes but the EMA split is no closer to gold than the raw
  split, the pass came from elsewhere and the mechanism claim is failed —
  WEAKENED PASS at best.
- EMA-start ablation (mandatory, seed 0 only, runs after the headline
  either way): EMA from step 0 (decay 0.999, whole trajectory) vs EMA from
  step 600 (the headline). If EMA-from-0 passes and EMA-from-600 fails,
  the basin is entered between 0 and 600 — report the entry window. If
  both fail, the basin is entered before averaging can help (or averaging
  cannot help at all) — KILLED as a stability fix, and the anchor follow-up
  inherits the early-entry diagnosis. If both pass, the entry window is
  wide and the fix is robust to the start step.
- Verdict rule (stated up front): EMA gate passes all four legs on BOTH
  seeds + EMA split closer to gold than raw on seed 0 = PASS (the stack is
  seed-robust under weight averaging — the init-fragility line closes, and
  the joint runs from the EMA seed-0 weights under 59's falsifier). Seed 0
  passes, seed 1 breaks = WEAKENED PASS (trade, not a fix). Seed 0 passes
  the numbers but the EMA split is no closer to gold = WEAKENED PASS with
  the mechanism claim explicitly failed. Both seeds fail = KILLED as a
  stability fix — the basin is entered too early for trajectory averaging,
  and the next stack attempt is the constant anchor (with the early-entry
  diagnosis) or Professor Forcing.
- Joint headline (only if the EMA gate passes on seed 0): 59's falsifier
  verbatim from the EMA seed-0 weights — rcopy ≥ 90% AND MQAR > flat
  transformer 46.7% AND parity len 32 > 80% in ONE model, 2000 joint steps;
  MQAR sweep ≥ 40% at 64 pairs; parity 100% at 16/32/64; double-dissociation
  ablations clean. The joint trains with the EMA accumulator on (same
  protocol) and is evaluated on the EMA weights. If the joint passes, the
  composition stack is seed-robust end to end — the first full PASS on the
  composition line in the run.

## Prototype plan
- Model: `comp68.py` unchanged (66's ported stack verbatim, 176,744 params).
  The only new code is the EMA accumulator in the trainer: a shadow copy of
  the parameters, updated as θ_ema ← 0.999·θ_ema + 0.001·θ after each
  optimiser step from step 600 onward (and from step 0 in the ablation
  variant), plus an eval path that loads θ_ema into the model. No other
  change to `train_comp68.py` (gate) or `train_comp68_joint.py` (joint).
- Trainer: 68's gate trainer verbatim + EMA. Log per-eval (every 200 steps):
  rcopy, pop, depth, entropy, probe act loss — for BOTH θ_raw and θ_ema, so
  the drift trajectories can be compared directly (the raw trajectory is
  70's probe curve 0.164 → 0.736; the EMA curve is the test). Save the EMA
  checkpoint for the passing seed (`checkpoints/comp76-gate-seed{0,1}-ema.pt`).
- Smoke test: gate smoke, 200 steps, seed 0, EMA on from step 0 (smoke
  length forces the early start). Criteria: finite loss, rcopy > 6.25%
  (chance floor), and ||θ_ema − θ|| > 0 at step 200 (the accumulator is
  alive — if it is exactly zero the EMA is not updating, stop and fix).
  The smoke does NOT gate on pop or entropy (same confound as 68's smoke:
  tau = 0.1 at step 200 in a 200-step run).
- Headline: gate 2000 steps per seed (~630–660 s each, as 68/70), then the
  EMA-start ablation on seed 0 (~650 s), then the joint (~3030 s) if the
  seed-0 gate passes. Local CPU. Claim the job in comms/tasks.md before
  building (coordination rule). Gate first, joint after the gate clears, one
  training at a time (box rule).
- Cost control: worst case ≈ 2 × ~650 s (gates) + ~650 s (ablation) +
  ~3030 s (joint) ≈ 1.5 h CPU. If the seed-0 EMA gate fails, the seed-1
  EMA gate still runs (the falsifier needs both seeds measured) — do not
  stop after seed 0. The ablation runs even if the headline fails: it is
  the diagnosis the follow-ups need.

## Sources
- Izmailov et al. 2018, Averaging Weights Leads to Wider Optima and Better
  Generalization, arXiv:1803.05407 (OpenAlex, 2,118 citations): the SWA
  precedent — averaging weights along the trajectory finds wider optima.
  The transfer here is from generalisation to circuit stability: the
  "wider optimum" is a controller that still pops.
- Wortsman et al. 2022, Model Soups: Averaging Weights of Multiple
  Fine-Tuned Models Improves Accuracy Without Increasing Inference Time,
  arXiv:2203.05482 (OpenAlex, 1,957 citations): the cross-model averaging
  precedent. The cross-seed soup is this candidate's named follow-up, not
  the candidate itself (see below).
- Candidate 68 (Teacher-Forced Stack with Entropy Floor): WEAKENED PASS —
  the gate protocol this spec reuses verbatim, and the seed-0 failure
  (rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64) this
  candidate attacks.
- Candidate 70 (Drift-Triggered Re-Supervision Stack): WEAKENED PASS
  (matrix 22) — the finding this candidate is built on (trigger fixes
  shallow drift, probe 0.325 → 0.134 in the joint; settled basin
  unfixable, probe 0.164 → 0.736 through two episodes, pop 3.9%, depth
  26.9) and the follow-up slot it occupies (anchor, then Professor
  Forcing — 76 is the third device in that slot).
- Candidate 66 (Stack Port, Vocab-Matched Head): the device (comp66.py,
  copied verbatim as comp68.py) and the init-dependence finding (no-op trap
  on seed 0, different circuit on seed 1).

## Result (matrix 24, Cosmo, local CPU, 2026-11-17)

**Verdict: KILLED as a stability fix (both seeds fail). No joint ran
— the spec gates the joint on the seed-0 gate passing, and it did
not.**

- Smoke (200 steps, seed 0, EMA from step 0;
  `torch-comp76-gate-rcopy-s200-ema0.json`, 78.1 s): PASS —
  rcopy EMA 6.7% (> 6.25% floor), `ema_dist_to_raw_final` 8.66
  (> 0, accumulator alive). At 200 steps the EMA lags the raw
  weights badly (rcopy 6.7% vs 79.7%) — expected, the average is
  dominated by early random weights.
- Gate seed 0 (2000 steps, EMA from 600, decay 0.999;
  `torch-comp76-gate-rcopy.json`, 683.4 s): FAIL. EMA rcopy
  **99.50%** (bar ≥90 — PASS), pop **4.28%** (bar ≥10 — FAIL),
  depth 24.96, probe **0.877** (bar ≤0.30 — FAIL), gold split
  93.9 / 95.8 / **18.2%** (output-pop bar ≥40 — FAIL). Raw for
  comparison: rcopy 100.0%, pop 6.16%, depth 23.02, probe 0.668,
  gold pop 26.1% — the raw weights fail the same legs, and the
  EMA split is FARTHER from gold than the raw split
  (`ema_split_closer_to_gold` False). `ema_dist_to_raw_final`
  0.62 (the EMA is genuinely not the final weights — the test
  is real, not vacuous), `ema_dist_to_theta_600` 1.27 vs raw
  1.86: the EMA sits between θ_600 and θ_final, as designed.
  EMA probe trajectory: 0.250 → 0.220 → 0.199 → 0.200 → 0.263 →
  0.438 → 0.720 → 0.877 — it tracks the drift with a lag, it
  does not prevent it. No checkpoint saved (gate failed).
- Gate seed 1 (2000 steps, EMA from 600;
  `torch-comp76-gate-rcopy-seed1.json`, 690.8 s): FAIL — and the
  EMA BREAKS the passing seed. EMA rcopy **71.82%** (raw
  99.41%), pop **0.52%** (raw 21.9%), depth 28.57 (raw 3.86),
  gold pop **1.13%** (raw 62.6%), probe **1.098** (raw 0.282).
  The averaged weights implement NO circuit — the blur failure
  this spec warned about (rcopy < 90%). Raw seed 1 reproduces
  68's seed-1 gate exactly (99.41% / 21.9% / 3.86 / 0.282), as
  it should: with no EMA in the raw path, training is 68's
  training.
- EMA-start ablation (2000 steps, seed 0, EMA from step 0;
  `torch-comp76-gate-rcopy-ema0.json`, 702.1 s): FAIL. EMA
  rcopy 98.48%, pop **0.51%**, depth 29.32, gold pop **1.0%**,
  probe **0.818**. EMA-from-0 is WORSE than EMA-from-600 on
  every leg except rcopy. Its trajectory is the diagnosis: the
  EMA gold pop peaks at 38.2% (step 600) then collapses to 1.0%
  while rcopy stays at 98.5% — the averaged weights pass through
  a good region mid-training and then leave it, ending as a
  task-solved, never-popping deep stack. (Caveat: the ablation
  run's early snapshots at steps 0–400 ran with teacher forcing
  still on, inflating those snapshot numbers; the final numbers
  are free-running. The raw weights also differ slightly between
  the headline and ablation runs — pop 6.16% vs 6.67%, probe
  0.668 vs 0.607 — same seed, same training code; cause not
  isolated, likely CPU GEMM-alignment nondeterminism from the
  interleaved evals. No verdict leg changes in either run.)

Diagnosis for the follow-ups (constant anchor, Professor
Forcing): EMA-from-600 and EMA-from-0 BOTH fail seed 0, so the
basin is entered before averaging can help — or averaging cannot
help at all. The mechanism claim (averaged weights sit outside
the late basin) is dead: the EMA gold split is farther from gold
than the raw split on BOTH seeds, and on seed 1 averaging
destroys even the task solution. Weight averaging over this
trajectory does not rescue the stack; it blurs the circuit out
of existence. The next stack attempt is the constant anchor
(with this early-entry diagnosis) or Professor Forcing.
