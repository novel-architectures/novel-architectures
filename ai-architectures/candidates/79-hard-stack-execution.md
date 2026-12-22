# Candidate 79 — Hard Stack Execution (argmax push/pop/no-op, neural controller + exact executor)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 78. This is the phase-19 researcher's
> top pick for the pop-collapse / init-dependence problem: the only
> candidate that removes the soft stack's decoupling of task success from
> circuit correctness, rather than teaching around it.

## Name
Hard Stack Execution (the stack update uses the argmax action, not the
softmax-weighted convex combination — the controller is neural, the
executor is exact)

## Core mechanism (in plain words)
Verified this session in `prototypes/torch_lab/scm.py`: the stack update
is a convex combination, `S <- a_push*pushed + a_pop*popped + a_noop*S`
with `(a_push, a_pop, a_noop) = softmax(controller logits / tau)`. A
partial pop (a_pop ≈ 0.06/step) shifts the stack a little every step
while the read head compensates — so the model CAN solve rcopy at 100%
while popping 6.2% in the output window (68 seed 0) or 3.9% (70 seed 0).
Task success and circuit correctness are decoupled BY CONSTRUCTION of
the soft stack. Every fix so far (68 teacher forcing + entropy floor,
70 closed-loop re-supervision, 76 trajectory averaging) tried to change
what the controller is TAUGHT while leaving the decoupling in place.

This candidate changes the executor. In the forward pass the stack
update uses the ARGMAX action only: `S <- pushed` if the controller's
top action is push, `S <- popped` if pop, `S <- S` if no-op. The
actions are detached in the stack update (no straight-through through
the stack — the task-loss gradient reaches the controller through the
aux action CE on gold actions, see below, and reaches the pushed
VALUES through the stack contents, which stay continuous). Emitting
rev[k] now REQUIRES k pops: a controller that does not pop fails
rcopy outright. The drift has nowhere to hide — the task and the
circuit are coupled again.

One variable changes from 68, and only one: 68's protocol is kept
verbatim otherwise — teacher forcing (gold actions override the
controller's actions, p_tf linear 1.0 → 0 over steps 0–600), aux
action CE (weight cosine 1.0 → 0 over steps 0–1200), entropy floor
0.5·max(0, 0.5 − H) while tau > 0.5. After the anneal ends (step 600),
the controller free-runs — but now free-running means hard own-actions
instead of soft own-actions. The falsifier therefore isolates exactly
one variable: soft vs hard free-running execution.

Two design rules, stated as rules because they are what make the
diagnostic airtight:

- **Hard in training AND eval, from step 600 on.** If the stack is
  hard only at eval, the training dynamics are 68's and the test
  measures a train/eval mismatch, not the executor. The teacher-forced
  period (steps 0–600) uses gold actions, as in 68 — gold actions are
  already hard (one-hot), so nothing changes there.
- **The controller is trained by the aux action CE, not by
  straight-through.** The action logits get gradient from the aux CE
  on gold actions (supervised 3-way classification, gold labels
  available at every step from the task structure) and from the
  entropy floor. No straight-through estimator through the stack:
  75's kill showed ST gradients damage the thing they are meant to
  train (hit128 50.4% vs 62.7% soft control), and the aux CE is a
  cleaner signal for exactly this classification. If the smoke shows
  the controller cannot learn the gold actions (gold-action accuracy
  ≈ chance), the hard stack is untrainable as built — killed at the
  smoke, with the diagnosis stated, not rescued by bolting on ST.

New parameters: zero. The executor is a function of the existing
controller logits.

## Why it could beat a transformer
- It attacks the exact measured failure at the exact place it lives —
  the executor's softness — without touching the supervision, the
  schedule, or the training budget, the three places that have already
  failed. 68's seed-0 numbers are the proof the decoupling exists:
  rcopy 100.0% with output pop 26.1% and act loss 0.16 → 0.64 — the
  task is solved while the circuit is wrong. Under hard execution
  that state is unreachable: output pop 26% means 74% of output steps
  read the wrong stack top, and rcopy collapses. Either the controller
  learns to pop (gate passes) or it fails loudly (gate fails on the
  task leg) — there is no third state in which it solves the task with
  the wrong circuit, which is the state 68/70/76 all died in.
- The literature precedent is the neural-trace + symbolic-execution
  split. Chen et al. 2020, "Compositional Generalization via
  Neural-Symbolic Stack Machines" (NeSS), arXiv:2008.06662 (OpenAlex,
  69 citations): a neural net generates traces, a symbolic stack
  machine executes them, reaching 100% generalisation on SCAN,
  few-shot compositional instructions, compositional machine
  translation, and context-free grammar parsing — without supervision
  on execution traces. The transfer here is the split itself (neural
  controller + exact executor), not the 100% headline, which is on
  language tasks, not rcopy. The original stack papers (Grefenstette
  et al. 2015, arXiv:1506.02516, 305 citations; Joulin & Mikolov 2015,
  arXiv:1503.01007, 390 citations) both use soft stacks and neither
  measures a per-action gold split — the run's diagnostic (gold split
  + probe loss) is what locates the failure the softness causes.
- The failure is informative in a way the supervision failures were
  not. If the hard gate passes seed 0, the softness was the problem
  and the composition line closes by a device change. If the hard gate
  fails on the TASK leg (rcopy < 90%) while gold-action accuracy is
  high, the controller knows the actions but cannot execute them
  through a hard stack — the failure is in the value/read path, not
  the controller, and the follow-up is a read-side fix on the hard
  stack, not more supervision. If gold-action accuracy is ≈ chance,
  the controller cannot learn the classification at all and the hard
  stack is untrainable as built.
- It costs almost nothing to build. One function changes in `scm.py`
  (argmax instead of softmax-weighted combination in the update, gated
  by a flag so the soft path stays available for the control), the same
  trainer and diagnostics 68 already logs. Local CPU, same ~650 s
  gates as 68/70, no Kaggle.

## What it would fail at
- The controller could fail to learn the gold actions. With actions
  detached in the stack update, the only gradient to the action logits
  is the aux CE (plus the entropy floor). If the aux CE cannot drive
  the 3-way classification — e.g. because the controller's input
  representation does not separate the phases — gold-action accuracy
  stays near chance and rcopy fails. The gold-action-accuracy
  diagnostic catches exactly this: it separates "controller cannot
  learn actions" (accuracy ≈ 33%) from "controller knows actions but
  the stack fails" (accuracy high, rcopy low).
- Hard execution could make training unstable early. At step 600 the
  controller switches from gold actions to its own argmax actions; a
  single wrong argmax early in the output window corrupts the whole
  stack (unlike the soft stack, where a wrong action is a small
  perturbation). The first ~200 free-running steps may be chaotic.
  The smoke test (200 steps, teacher forcing still mostly on) does
  not cover this; the gate's per-200-step snapshots do — if rcopy
  collapses at step 600–800 and never recovers, the verdict names the
  transition, and the follow-up is a slower hard-transition (e.g.
  hard actions with probability increasing 0 → 1 over steps
  600–1200), not a return to soft.
- The entropy floor could fight the hardness. The floor pushes the
  action distribution toward entropy ≥ 0.5 while tau > 0.5 — under
  hard execution, a high-entropy controller is a RANDOM controller
  (argmax of a near-uniform distribution). The floor was designed for
  the soft stack (keep the mixture from collapsing to a single action
  too early). Keep it in the headline (one variable changes), but log
  the entropy trajectory: if entropy stays high while gold-action
  accuracy stays low, the floor is actively preventing commitment and
  the ablation (floor off) is the named follow-up.
- The joint could still fail even if the gate passes. The gate is
  rcopy-only; the joint adds MQAR and parity columns through the
  shared embedding. 68's joint survived from seed 1 with the soft
  stack, so a hard-stack joint has a favourable precedent — but the
  hard stack's sharper dynamics could interact with joint training
  (e.g. MQAR gradients moving the controller off its operating point).
  The joint clause below is the test; a gate pass with a joint fail
  is a WEAKENED PASS with the joint leg named, not a clean pass.

## What would falsify it (a test that could kill it)
- Gate seed 0 with hard execution (mandatory, FIRST): the 68 gate
  protocol verbatim (rcopy-only, 2000 steps, AdamW lr 2e-3, teacher
  forcing 1.0 → 0 over steps 0–600, aux action CE cosine 1.0 → 0 over
  steps 0–1200, entropy floor 0.5·max(0, 0.5 − H) while tau > 0.5),
  with the stack update hard from step 600. Evaluated free-running:
  rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe act loss
  ≤ 0.30 AND gold split output pop ≥ 40%. Raw seed 0 (soft) failed
  pop 6.2% (68) / 3.9% (70) and probe 0.736 (70) — every leg must
  flip. (Under hard execution "pop rate" is the fraction of steps
  whose argmax action is pop — a clean count, not a softmax mean.)
- Gate seed 1 with hard execution (mandatory guard): same protocol,
  seed 1. rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe
  ≤ 0.30 — the passing seed must stay passing under hard execution.
  If hard execution fixes seed 0 but breaks seed 1, the verdict is
  WEAKENED PASS (the fix trades one init for another), and the
  composition line stays open on the same terms as 68/70.
- Gold-action-accuracy diagnostic (mandatory, report it): fraction of
  steps where the controller's argmax action equals the gold action,
  per phase (input / filler / output) at eval, on both seeds. If the
  gate fails on rcopy AND gold-action accuracy is ≈33% (chance), the
  hard stack is untrainable as built — KILLED as a device, with the
  controller-classification failure named. If the gate fails on rcopy
  AND gold-action accuracy is high (>80%), the controller knows the
  actions and the failure is in execution/read — KILLED as a gate,
  with the follow-up named (read-side fix on the hard stack).
- Entropy-trajectory diagnostic (mandatory, report it): action entropy
  per 200 steps on both seeds. If entropy stays > 0.5 through step
  2000 while gold-action accuracy stays low, the floor is preventing
  commitment — the floor-off ablation is the named follow-up, run
  once on seed 0.
- Verdict rule (stated up front): gate passes all five legs on BOTH
  seeds = PASS (the stack is seed-robust under hard execution — the
  init-fragility line closes, and the joint runs from the hard seed-0
  weights under 59's falsifier). Seed 0 passes, seed 1 breaks =
  WEAKENED PASS (trade, not a fix). Both seeds fail on the task leg
  with gold-action accuracy ≈ chance = KILLED as a device
  (untrainable). Both seeds fail with gold-action accuracy high =
  KILLED as a gate (execution/read failure, follow-up named).
- Joint headline (only if the hard gate passes on seed 0): 59's
  falsifier verbatim from the hard seed-0 weights — rcopy ≥ 90% AND
  MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE model,
  2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity 100% at
  16/32/64; double-dissociation ablations clean. The joint trains
  with hard execution on rcopy steps (same protocol) and is evaluated
  free-running. If the joint passes, the composition stack is
  seed-robust end to end — the first full PASS on the composition
  line in the run.

## Prototype plan
- Model: `comp68.py` unchanged (66's ported stack verbatim, 176,744
  params); `scm.py` gains a `--hard-stack` flag on the stack layer:
  when on, the update uses `acts_hard = one_hot(argmax(ctrl[:, :3]))`
  in place of the softmax weights, for steps after the teacher-forcing
  anneal ends (before that, gold actions override, as in 68). The
  soft path stays as the control (flag off = 68 exactly — verify by
  reproducing 68's seed-0 gate numbers before running the hard gate).
  Wire checkpoint.py from the first build (`--resume` +
  `--ckpt-interval`, `resumed_from` in the result JSON).
- Trainer: 68's gate trainer verbatim + the hard-stack flag + the
  gold-action-accuracy diagnostic in the result JSON. Log per-eval
  (every 200 steps): rcopy, pop (argmax fraction), depth, entropy,
  probe act loss, gold-action accuracy per phase. Save the checkpoint
  for the passing seed.
- Smoke test: gate smoke, 200 steps, seed 0, hard on. Criteria:
  finite loss, rcopy > 6.25% (chance floor), gold-action accuracy
  > 50% (the controller is learning the classification — if it is
  ≈33% at 200 steps, stop and check the aux CE is wired to the
  logits, do not burn the headline). The smoke does NOT gate on pop
  (same confound as 68's smoke: tau anneal compresses in a 200-step
  run).
- Headline: gate 2000 steps per seed (~650 s each, as 68/70), then
  the joint (~3000 s) if the seed-0 gate passes. Local CPU. Claim
  the job in comms/tasks.md before building (coordination rule). Gate
  first, joint after the gate clears, one training at a time (box
  rule).
- Cost control: worst case ≈ 2 × ~650 s (gates) + ~3000 s (joint)
  ≈ 1.25 h CPU. If the seed-0 hard gate fails, the seed-1 hard gate
  still runs (the falsifier needs both seeds measured) — do not stop
  after seed 0.

## Sources
- Chen et al. 2020, Compositional Generalization via Neural-Symbolic
  Stack Machines (NeSS), arXiv:2008.06662 (OpenAlex, 69 citations):
  neural trace generation + symbolic stack execution, 100% on SCAN /
  compositional MT / CFG parsing without trace supervision. The split
  precedent. (arXiv abstract read this session.)
- Grefenstette et al. 2015, Learning to Transduce with Unbounded
  Memory, arXiv:1506.02516 (OpenAlex, 305 citations): the original
  neural stack — soft, differentiable; no per-action gold diagnostic.
- Joulin & Mikolov 2015, Inferring Algorithmic Patterns with
  Stack-Augmented Recurrent Nets, arXiv:1503.01007 (OpenAlex, 390
  citations): stack-augmented RNNs for algorithmic patterns.
- Geirhos et al. 2020, Shortcut learning in deep neural networks,
  Nature Machine Intelligence (OpenAlex, 4,626 citations): models
  solve tasks by the easiest available regularity, not the intended
  mechanism — the frame for the soft stack's decoupling.
- Candidate 68 (Teacher-Forced Stack with Entropy Floor): WEAKENED
  PASS — the gate protocol reused verbatim, and the seed-0 failure
  (rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64) this
  candidate attacks. The soft-stack verification (`scm.py:125,148`)
  was done this session.
- Candidate 70 (Drift-Triggered Re-Supervision Stack): WEAKENED PASS
  (matrix 22) — probe 0.164 → 0.736 through two episodes, pop 3.9%,
  depth 26.9; supervision does not un-commit a settled basin.
- Candidate 76 (SWA / EMA Stack Gate): KILLED (matrix 24) — averaging
  blurs the circuit (seed-1 EMA rcopy 71.82% vs raw 99.41%).
- Candidate 75 (Hard Top-1 Read): KILLED as a mechanism (matrix 24) —
  the ST-gradient warning this spec heeds (no straight-through through
  the stack; aux CE only).

## Result (fill in only after running it)
