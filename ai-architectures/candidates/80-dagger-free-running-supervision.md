# Candidate 80 — DAgger Free-Running Supervision (dataset aggregation on the controller's own induced states)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 78. This is the exposure-bias fix
> from the imitation-learning literature, applied to the stack
> controller: train on the states the controller itself induces, labelled
> by the gold schedule.

## Name
DAgger Free-Running Supervision (after teacher forcing ends, roll out
the controller free-running, collect (hidden state, gold action) pairs
from its own trajectories, and train the action classifier on the
aggregated set)

## Core mechanism (in plain words)
68 supervises the controller's actions only on GOLD trajectories: while
teacher forcing is on, the stack state follows the gold actions, so the
controller only ever sees states a perfect controller would visit. The
moment forcing ends (step 600), the controller visits states its own
errors created — states it was never trained on — and its errors
compound: that is exposure bias (Bengio et al. 2015, arXiv:1506.03099,
2,697 citations), and 70's probe curve (0.164 → 0.736) is what compounding
looks like. 70 tried to fix it AFTER the fact, with re-supervision
episodes triggered when the probe crossed 0.30 (first fired at step
1600) — by then the basin was settled and the episodes did not reverse
it.

DAgger (Ross et al. 2011, arXiv:1011.0686) fixes it BEFORE the fact, by
changing the training distribution: iteratively roll out the current
policy, collect the states IT visits, label them with the expert, and
add them to the training set. The expert here is free and exact — the
gold action schedule (PUSH 0–15, NO-OP 16–48, POP 49–63 on rcopy T=64)
is known from the task structure at every position, so any state the
controller visits can be labelled with the correct action. Concretely:
from step 600 onward, every 200 steps, roll out the current controller
free-running on a batch of rcopy rows, record (controller input, gold
action) at every position, and append to a replay buffer (cap ~20k
pairs, FIFO). The aux action CE is then computed on a 50/50 mix of
gold-trajectory states (68's current supervision) and buffer states
(induced states). The controller learns the right action not only where
a perfect controller would be, but where IT actually goes.

How this differs from 70, stated so there is no confusion: 70's
episodes are TRIGGERED (probe > 0.30), LATE (first at step 1600), and
re-supervise on the PROBE BATCH with full supervision for a fixed
episode. DAgger is CONTINUOUS (every 200 steps from 600), EARLY
(before the basin settles), and AGGREGATES (a growing buffer of induced
states, mixed into the ordinary aux loss — no episodes, no trigger).
How it differs from 68's teacher-force anneal: the anneal IS a form of
scheduled sampling (mixing gold and own actions over time), but it
never trains the controller on its own induced states with gold labels
— once forcing is off, the aux loss is computed on whatever states the
forced-then-free trajectory visits, with no aggregation. DAgger's new
content is the buffer and the induced-state supervision.

## Why it could beat a transformer
- It attacks the exact failure 70 located, at the exact time 70 showed
  matters. 70's verdict splits cleanly: the trigger fixes SHALLOW drift
  (joint probe 0.325 → 0.134 after one episode) but not a SETTLED basin
  (seed-0 probe rose through two episodes). The difference between
  shallow and settled is WHEN the intervention lands. DAgger lands at
  step 600 — when the controller is still near gold (76's ablation: EMA
  gold pop peaks 38.2% at step 600) — and then never stops. If the basin
  is a product of compounding errors on unvisited states, training on
  those states as they arise should prevent it forming, where 70's late
  episodes could only watch it harden.
- The expert is exact and free, which is the rare case where DAgger's
  theory applies cleanly. In robotics DAgger needs a human expert in
  the loop; here the gold schedule labels every induced state for free,
  so the aggregation loop costs only forward rollouts (cheap — no
  gradients) and a buffer. The no-regret guarantee (Ross et al. 2010,
  OpenAlex 2,539 citations) is for the general case; the toy transfer
  is that the labelling is exact, so the aggregated set is clean by
  construction.
- The failure is informative in a way 70's was not. The disagreement
  diagnostic (fraction of induced states where the model's action ≠
  gold) is the verdict: if disagreement is ≈0 at step 600, the
  controller already matches gold on its own states and DAgger is
  vacuous — the basin is entered BEFORE 600 (during the supervised
  period) and the follow-up is a supervised-period intervention, not
  more aggregation. If disagreement is substantial and the gate still
  fails, aggregation on induced states does not prevent the basin and
  the exposure-bias diagnosis is dead for this stack.

## What it would fail at
- The basin could be entered before step 600. If the controller
  commits to the push-heavy circuit during the supervised period
  (steps 0–600) or immediately after, DAgger-from-600 aggregates
  states from inside the wrong basin and labels them gold — the
  controller is told the right action in states it will never
  correctly act from, and the gate fails the same way. The
  disagreement diagnostic catches this: disagreement ≈0 at step 600
  means the controller already agrees with gold on its own states,
  so there is nothing to aggregate and the run is a build check on
  the diagnosis, not a test.
- The buffer could be dominated by easy states. Most induced states
  are in the filler window (positions 16–48), where the gold action
  is NO-OP and the controller already agrees — the buffer fills with
  trivial pairs and the discriminating states (output window, where
  pop is needed) are a minority. The mix rule guards this: sample
  the buffer 50/50 by phase (output-window states oversampled to
  parity with filler states), and log the phase composition of the
  buffer. If the output-window share of the buffer is <20%, the
  sampling is wrong — fix it, do not burn the headline.
- The rollouts could be too slow or too stale. Rollouts every 200
  steps on a batch of 64 rows are forward-only (~seconds); the buffer
  is refreshed continuously, so staleness is bounded by 200 steps.
  If the smoke shows the rollout loop dominating step time (>2× the
  base step cost), reduce the rollout batch or the frequency — the
  spec's numbers are defaults, not sacred.
- It could be 70 by another name. The honest risk: if DAgger's
  continuous supervision behaves like 70's episodes (probe rises
  through it), the verdict is the same shape as 70's and the
  supervision family is closed for this stack — the next attempt must
  change the EXECUTOR (79) or the DYNAMICS (83), not the supervision.
  The probe trajectory is the arbiter: 70's rose 0.164 → 0.736; DAgger
  must flatten or reverse it.

## What would falsify it (a test that could kill it)
- Gate seed 0 with DAgger (mandatory, FIRST): the 68 gate protocol
  verbatim (rcopy-only, 2000 steps, AdamW lr 2e-3, teacher forcing
  1.0 → 0 over steps 0–600, aux action CE cosine 1.0 → 0 over steps
  0–1200, entropy floor 0.5·max(0, 0.5 − H) while tau > 0.5), PLUS
  the aggregation loop from step 600 (rollout every 200 steps, batch
  64, buffer cap 20k FIFO, aux CE on a 50/50 mix of gold-trajectory
  and buffer states, buffer sampled 50/50 by phase). Evaluated
  free-running: rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe
  act loss ≤ 0.30 AND gold split output pop ≥ 40%. Raw seed 0 failed
  pop 6.2% (68) / 3.9% (70) and probe 0.736 (70) — every leg must
  flip.
- Gate seed 1 with DAgger (mandatory guard): same protocol, seed 1.
  rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe ≤ 0.30 — the
  passing seed must stay passing under DAgger. If DAgger fixes seed 0
  but breaks seed 1, the verdict is WEAKENED PASS (trade, not a fix).
- Disagreement diagnostic (mandatory, report it): mean fraction of
  induced (buffer) states where the model's argmax action ≠ gold, per
  200-step window, on both seeds. Disagreement must be NON-TRIVIAL
  (>5%) at step 600–800 — if it is ≈0, DAgger is vacuous (the
  controller already agrees with gold on its own states) and the run
  is a diagnosis, not a test: KILLED on its own diagnosis, with the
  early-entry finding (basin entered before 600) stated as the result.
  If disagreement is substantial and the gate still fails, the
  aggregation did not prevent the basin — KILLED as a stability fix.
- Probe-trajectory diagnostic (mandatory, report it): probe act loss
  per 200 steps, compared against 70's 0.164 → 0.736. DAgger must
  flatten the curve (final probe ≤ 0.30 is the bar; a curve that rises
  past 0.50 by step 1200 is the early signal the mechanism is not
  working, recorded even if the gate somehow passes).
- Buffer-composition diagnostic (mandatory, report it): phase shares
  of the buffer at end of training (input / filler / output). Output
  share must be ≥20% (the 50/50 phase sampling rule) — if it is not,
  the sampling was wrong and the run is a build check, not a test.
- Verdict rule (stated up front): gate passes all five legs on BOTH
  seeds + disagreement non-trivial + probe flat = PASS (the stack is
  seed-robust under DAgger — the init-fragility line closes, and the
  joint runs from the DAgger seed-0 weights under 59's falsifier).
  Seed 0 passes, seed 1 breaks = WEAKENED PASS. Disagreement ≈0 at
  step 600 = KILLED on its own diagnosis (vacuous — early entry).
  Disagreement substantial but gate fails = KILLED as a stability fix
  (aggregation does not prevent the basin; the supervision family is
  closed for this stack).
- Joint headline (only if the DAgger gate passes on seed 0): 59's
  falsifier verbatim from the DAgger seed-0 weights — rcopy ≥ 90% AND
  MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE model,
  2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity 100% at
  16/32/64; double-dissociation ablations clean. The joint trains
  with the DAgger loop on rcopy steps and is evaluated free-running.

## Prototype plan
- Model: `comp68.py` unchanged (66's ported stack verbatim, 176,744
  params). The only new code is the aggregation loop in the trainer:
  a rollout function (free-running forward on a batch, recording
  controller inputs + gold actions), a FIFO buffer (cap 20k pairs),
  and the aux-CE mix (50/50 gold-trajectory / buffer, buffer sampled
  50/50 by phase). Wire checkpoint.py from the first build (`--resume`
  + `--ckpt-interval`, `resumed_from` in the result JSON); the buffer
  goes in checkpoint `extra` (it is small — pairs of (input, action)).
- Trainer: 68's gate trainer verbatim + the DAgger loop. Log per-eval
  (every 200 steps): rcopy, pop, depth, entropy, probe act loss,
  disagreement rate, buffer size and phase shares. Save the checkpoint
  for the passing seed.
- Smoke test: gate smoke, 200 steps, seed 0, DAgger on (rollouts
  active from step 0 in the smoke only, since the smoke is 200 steps
  and the headline starts aggregation at 600 — the smoke checks the
  machinery, not the schedule). Criteria: finite loss, rcopy >
  6.25%, buffer non-empty after the first rollout, disagreement rate
  reported (no bar — at 200 steps the controller is untrained and
  disagreement should be HIGH, ~50%+; if it is ≈0 the rollout is
  recording gold states, not induced states — stop and fix).
- Headline: gate 2000 steps per seed (~700–800 s each, rollout
  overhead included), then the joint (~3000 s) if the seed-0 gate
  passes. Local CPU. Claim the job in comms/tasks.md before building
  (coordination rule). Gate first, joint after the gate clears, one
  training at a time (box rule).
- Cost control: worst case ≈ 2 × ~800 s (gates) + ~3000 s (joint)
  ≈ 1.3 h CPU. If the seed-0 DAgger gate fails, the seed-1 DAgger
  gate still runs (the falsifier needs both seeds measured) — do not
  stop after seed 0.

## Sources
- Ross et al. 2011, DAgger (arXiv:1011.0686); Ross et al. 2010, A
  Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning (OpenAlex, 2,539 citations): dataset
  aggregation on the learner's own induced states, labelled by the
  expert. (OpenAlex verified this session; arXiv id from the
  literature, not re-read.)
- Bengio et al. 2015, Scheduled Sampling for Sequence Prediction with
  Recurrent Neural Networks, arXiv:1506.03099 (OpenAlex, 2,697
  citations): exposure bias — training on gold inputs while testing on
  the model's own outputs. 68's anneal is scheduled sampling in action
  form.
- Lamb et al. 2016, Professor Forcing, arXiv:1610.09038 (OpenAlex, 732
  citations): the other canonical exposure-bias fix (adversarial
  dynamics matching) — candidate 83, not this one; the two are
  complementary, not competing.
- Candidate 68 (Teacher-Forced Stack with Entropy Floor): WEAKENED
  PASS — the gate protocol reused verbatim; seed-0 failure (rcopy
  100.0%, pop 6.2%, depth 23.02) this candidate attacks by changing
  the training distribution, not the supervision.
- Candidate 70 (Drift-Triggered Re-Supervision Stack): WEAKENED PASS
  (matrix 22) — the finding this candidate is built on (trigger fixes
  shallow drift, probe 0.325 → 0.134 in the joint; settled basin
  unfixable, probe 0.164 → 0.736 through two episodes) and the timing
  difference (continuous from 600 vs triggered at 1600+) that is the
  whole claim.

## Result (fill in only after running it)

**Verdict: NOT RUN — deprioritised (matrix 25, Nov 19, 2026).**

80 was never built. The 81 joint passed the full 59 falsifier
(rcopy 100%, MQAR 89.24%, parity 100% at 16/32/64, all three
dissociations clean), closing the composition line, and per the
survey §4 joint-pass rule the remaining stack-fix candidates drop
to guard-only. 80 has no cheap guard — its falsifier IS the full
gate (DAgger aggregation loop, ~700–800 s per seed) — so there is
nothing guard-only to run, and the mechanism question it was built
to answer (does aggregated free-running supervision fix the drift?)
is moot now that the constant anchor fixed the drift and composed.
The spec is intact in the repo if the line is ever reopened.

**Verdict update: KILLED as a stability fix (Matrix 26 leftovers,
Nov 19, 2026).**

The gate WAS run, per the Matrix 26 leftovers order (the drift
question was still open as a mechanism claim even though 81 had
closed the composition line). Trainer:
`prototypes/torch_lab/train_comp80.py` (68's gate trainer verbatim
+ the DAgger loop; `scm.py` gained `last_ctrl_inputs`, a detached
diagnostic, no behavior change). Smoke passed (rcopy 46.6%, pop
23.6%, depth 4.69, buffer 8192 non-empty, disagreement 46.4% —
HIGH, so the rollout records induced states, not gold states).

Seed 0 (617 s): rcopy 99.70% ✓, pop 2.49% ✗, depth 25.67 ✓,
probe final 1.119 ✗, gold output pop 4.9% ✗. Probe trajectory
0.97 → 0.25 (step 1400) → 0.66 → 0.93 → 1.12 — the probe ROSE
through DAgger, the same shape as 70's 0.164 → 0.736, only worse
late. Push-heavy basin: the controller solves rcopy without
popping, exactly the failure DAgger was built to prevent.

Seed 1 (626 s): rcopy 98.57% ✓, pop 43.28% ✓, depth 0.07 ✗,
probe final 0.375 ✗, gold output pop 91.2% ✓. The opposite
degenerate basin: the controller pops almost everything
immediately (depth ~0) and still solves rcopy — the stack is not
used as memory at all. Probe stayed flat-ish (0.22–0.37) but
above the 0.30 bar at the end.

Diagnostics (both seeds): disagreement non-trivial (15.2% /
13.0% at 600–800, >5% bar) — DAgger was NOT vacuous; the
controller genuinely disagreed with gold on its own states.
Buffer output share 23.4% (≥20% bar); buffer used on all 1399
eligible steps. The mechanism ran correctly and still failed:
aggregation on induced states does not prevent the basin — it
just changes which degenerate basin each seed falls into
(push-heavy on seed 0, pop-everything on seed 1). Per the spec's
verdict rule: KILLED as a stability fix, and the supervision
family is closed for this stack. No joint (gate did not pass on
seed 0). Results: `results/torch-comp80-gate-rcopy.json`,
`torch-comp80-gate-rcopy-seed1.json` (+ `-s200` smoke).
