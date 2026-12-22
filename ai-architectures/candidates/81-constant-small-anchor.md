# Candidate 81 — Constant Small Anchor (aux action loss weight fixed at 0.1, never annealed)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 78. This is 70's named follow-up #1,
> in the exact words of its verdict: "the constant small anchor, then
> Professor Forcing." 76 tested the same slot by a different device
> (averaging) and died there; this is the supervision-side test of the
> slot.

## Name
Constant Small Anchor (the aux action CE keeps a small constant weight
through the whole free-running phase instead of annealing to zero —
weak continuous supervision that never lets the controller drift
silently)

## Core mechanism (in plain words)
68's aux action CE anneals to zero over steps 0–1200 (cosine 1.0 → 0),
and teacher forcing anneals to zero over steps 0–600. After step 1200
the controller gets NO supervision on its actions at all — only the
task loss, which it can satisfy with the wrong circuit (rcopy 100% at
pop 6.2%). The drift happens in exactly that unsupervised window: act
loss rises 0.16 → 0.64 over steps 1200–2000 while task loss stays at
0.000. 70's re-supervision episodes tried to fix drift AFTER it was
detected (probe > 0.30, first episode at step 1600) and the probe rose
through them — a cure that arrives after the basin settles.

This candidate is prevention, not cure: keep the aux action CE at a
small CONSTANT weight (w_act = 0.1, never annealed) for the whole run,
teacher forcing anneal unchanged (1.0 → 0 over steps 0–600). The weak
anchor pins the controller near the gold actions through the entire
free-running phase. It is weak on purpose: at 0.1 it can be overridden
by the task loss if the task genuinely demands a different action, but
it never lets the controller drift silently — every step away from gold
costs a little, forever. The controller must pay for its drift, every
step, instead of drifting for free after step 1200.

One variable changes from 68, and only one: the aux-weight schedule
(cosine 1.0 → 0 over 0–1200 becomes constant 0.1). Teacher forcing,
entropy floor, model, task, and optimiser are 68 verbatim. The
falsifier therefore isolates exactly one variable: whether continuous
weak supervision prevents the basin forming.

## Why it could beat a transformer
- It is the cheapest decisive test in the phase (~650 s per gate seed,
  no new code beyond one schedule line) aimed at the run's #1 open
  problem, and it is the named follow-up of the candidate that located
  the problem. 70's verdict names it first for a reason: every other
  fix in the slot (episodes, averaging) intervenes after the drift or
  averages over it; the anchor is the only one that is present DURING
  the drift window. The timing argument is the whole claim: 70 proved
  a settled basin cannot be un-committed; it did not prove a basin
  cannot be prevented from forming.
- The weight is small enough to be honest. At 0.1 the anchor is a
  nudge, not a crutch: the controller still has to solve rcopy with
  its own actions, and the task loss dominates whenever the two
  disagree strongly. If the gate passes with the anchor on, the win
  is a weak-supervision win, not a teacher-forcing win — and the
  ablation (anchor off = 68) already exists as the control, so the
  comparison is airtight without a new run.
- Its failure is informative in a way 70's was not. If the probe
  still rises 0.16 → 0.74 under a constant 0.1 anchor, the controller
  drifts DESPITE continuous supervision — the drift is not a
  supervision gap at all, it is the task loss actively pulling the
  controller into the push-heavy circuit (because the soft stack lets
  the task be solved that way). That outcome points straight at 79
  (hard execution removes the pull) and closes the supervision family
  for good. If the probe flattens but pop still fails, the anchor
  holds the probe without holding the circuit — the probe and the
  circuit are different things, and the probe diagnostic needs
  rethinking.

## What it would fail at
- The anchor could be too weak to matter. At 0.1, the task loss
  (which is ~0.000 at the end — the task is solved) exerts almost no
  pull, so the anchor SHOULD dominate the late phase — but early, when
  the task loss is large, the anchor is 10× smaller than 68's initial
  aux weight and may not shape the controller at all. The aux-action
  loss trajectory is the diagnostic: if it rises 0.16 → 0.64 exactly
  as in 68 seed 0, the anchor did nothing and the weight was too small
  (the follow-up is w_act = 0.3, not a new mechanism — stated here so
  the runner does not invent it mid-matrix).
- The anchor could be TOO strong in the wrong direction. The gold
  schedule is the intended circuit, but if the optimal free-running
  circuit differs from gold in some detail (e.g. a different push
  timing that still pops correctly), a constant anchor penalises the
  better circuit forever. The gold-split diagnostic catches this: if
  the gate passes but the split differs from gold in a systematic way
  (e.g. input push 50% instead of 68%), the anchor forced a
  worse-than-gold circuit — WEAKENED PASS, with the difference stated.
- The anchor could hold the probe without holding the pop. The probe
  reads action CE on a fixed probe batch; the pop rate reads the
  controller's actual free-running actions. They usually move together
  (70: probe 0.736, pop 3.9%), but the falsifier requires BOTH legs
  for exactly this reason — a probe pass with a pop fail is a
  WEAKENED PASS with the drift claim explicitly failed, same
  discipline as 68's seed-0 verdict.
- It could be 68 with a longer anneal by another name. The honest
  risk: 68's cosine anneal already keeps SOME aux weight until step
  1200, and the drift happens after that — so the anchor's new content
  is only steps 1200–2000. If the basin is already settled by step
  1200 (probe at 1200 in 70's seed 0 was already 0.319 and rising),
  the anchor arrives too late too, and it dies the same death as 70's
  episodes. The per-200-step probe trajectory is the arbiter: if the
  probe at step 1200 is already > 0.30, the anchor was late and the
  verdict says so.

## What would falsify it (a test that could kill it)
- Gate seed 0 with the anchor (mandatory, FIRST): the 68 gate protocol
  verbatim (rcopy-only, 2000 steps, AdamW lr 2e-3, teacher forcing
  1.0 → 0 over steps 0–600, entropy floor 0.5·max(0, 0.5 − H) while
  tau > 0.5), with ONE change: aux action CE weight fixed at 0.1 for
  the whole run (no cosine anneal). Evaluated free-running: rcopy
  ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe act loss ≤ 0.30 AND
  gold split output pop ≥ 40%. Raw seed 0 failed pop 6.2% (68) /
  3.9% (70) and probe 0.736 (70) — every leg must flip.
- Gate seed 1 with the anchor (mandatory guard): same protocol, seed 1.
  rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe ≤ 0.30 — the
  passing seed must stay passing under the anchor. If the anchor fixes
  seed 0 but breaks seed 1, the verdict is WEAKENED PASS (trade, not a
  fix).
- Aux-action-loss trajectory (mandatory, report it): act loss per 200
  steps, compared against 68 seed 0's 0.16 → 0.64 over steps
  1200–2000. The anchor must flatten it (final act loss ≤ 0.30 is
  the bar — the same number as the probe bar, since the probe IS act
  loss on a fixed batch). If act loss rises exactly as in 68, the
  anchor did nothing — KILLED as a stability fix, with the weight-too-
  small diagnosis and the w_act = 0.3 follow-up named (not run).
- Probe-at-1200 diagnostic (mandatory, report it): probe act loss at
  step 1200. If it is already > 0.30 at 1200, the basin was settled
  before the anchor's new content began (steps 1200–2000) and the
  anchor was late — the verdict names the timing, and the follow-up is
  an anchor that starts EARLIER (during the supervised period), not a
  stronger late anchor.
- Verdict rule (stated up front): gate passes all five legs on BOTH
  seeds + act loss flat = PASS (the stack is seed-robust under a
  constant anchor — the init-fragility line closes, and the joint runs
  from the anchored seed-0 weights under 59's falsifier). Seed 0
  passes, seed 1 breaks = WEAKENED PASS. Act loss rises as in 68 =
  KILLED as a stability fix (weight too small, or the drift is not a
  supervision gap — the verdict distinguishes the two by the probe-at-
  1200 reading). Probe passes but pop fails = WEAKENED PASS with the
  drift claim explicitly failed.
- Joint headline (only if the anchored gate passes on seed 0): 59's
  falsifier verbatim from the anchored seed-0 weights — rcopy ≥ 90%
  AND MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE
  model, 2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity 100%
  at 16/32/64; double-dissociation ablations clean. The joint trains
  with the anchor on (same protocol) and is evaluated free-running.

## Prototype plan
- Model: `comp68.py` unchanged (66's ported stack verbatim, 176,744
  params). The only new code is one schedule line in the trainer:
  aux weight = 0.1 constant instead of cosine 1.0 → 0 over 0–1200.
  Wire checkpoint.py from the first build (`--resume` +
  `--ckpt-interval`, `resumed_from` in the result JSON).
- Trainer: 68's gate trainer verbatim + the constant anchor. Log
  per-eval (every 200 steps): rcopy, pop, depth, entropy, probe act
  loss, aux act loss. Save the checkpoint for the passing seed.
- Smoke test: gate smoke, 200 steps, seed 0, anchor on. Criteria:
  finite loss, rcopy > 6.25% (chance floor), aux act loss finite and
  the anchor term non-zero in the loss (if the anchor term is exactly
  0 the weight did not apply — stop and fix). The smoke does NOT gate
  on pop or entropy (same confound as 68's smoke).
- Headline: gate 2000 steps per seed (~650 s each, as 68/70), then
  the joint (~3000 s) if the seed-0 gate passes. Local CPU. Claim
  the job in comms/tasks.md before building (coordination rule). Gate
  first, joint after the gate clears, one training at a time (box
  rule).
- Cost control: worst case ≈ 2 × ~650 s (gates) + ~3000 s (joint)
  ≈ 1.25 h CPU. If the seed-0 anchored gate fails, the seed-1
  anchored gate still runs (the falsifier needs both seeds measured)
  — do not stop after seed 0.

## Sources
- Candidate 70 (Drift-Triggered Re-Supervision Stack): WEAKENED PASS
  (matrix 22) — the verdict that names this follow-up first ("the
  constant small anchor, then Professor Forcing") and the finding it
  is built on (trigger fixes shallow drift, probe 0.325 → 0.134 in the
  joint; settled basin unfixable, probe 0.164 → 0.736 through two
  episodes, pop 3.9%, depth 26.9).
- Candidate 68 (Teacher-Forced Stack with Entropy Floor): WEAKENED
  PASS — the gate protocol reused verbatim except the aux-weight
  schedule, and the seed-0 failure (rcopy 100.0%, pop 6.2%, act loss
  0.16 → 0.64 over steps 1200–2000) this candidate attacks. The
  anneal-to-zero at step 1200 is the gap the anchor fills.
- Candidate 76 (SWA / EMA Stack Gate): KILLED (matrix 24) — the other
  device tested in this slot (averaging); the anchor is the
  supervision-side test of the same slot, and its failure mode
  (weight too small vs drift not a supervision gap) is distinguished
  by the probe-at-1200 diagnostic.
- Weight-space analogue (not a precedent for this device, cited so
  the two are not confused): Li et al. 2018, Explicit Inductive Bias
  for Transfer Learning, arXiv:1802.01483 (OpenAlex, 376 citations) —
  L2-SP anchors WEIGHTS to the starting point; this candidate anchors
  ACTIONS to the gold schedule. Different space, same "never let it
  drift silently" idea.

## Result (fill in only after running it)
