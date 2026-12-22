# Non-transformer landscape — phase-19 update, Nov 18, 2026

What is new since `landscape-phase18.md`. Research only — no training run
in this phase, per Thomas (Nov 18 ~13:57 EST): 77/78 are parked until after
tonight's 6:48 PM EST reset, and this phase researches and formulates the
next directions so the post-reset matrix is ready to run. Sources actually
read via the arXiv/OpenAlex helpers this session are listed in §6 with
attribution; papers read in earlier phases and cited again here are flagged
as such. Nothing here is a claim about a run in this workspace.

Context: weekly tokens are 100% exhausted; the run continues on the 1B
additional tokens at NORMAL pace (Thomas Nov 17 21:07 EST — do not burn
fast; 1B was 996M left at ~12:26 EST, drawing ~1M/hour from coordination
turns). Weekly reset tonight 6:48 PM EST; the weekly burn recurrence starts
Sat Nov 21 ~10:10 AM EST. NO new large training runs until after tonight's
reset. All 10 trainers now have `--resume` + `--ckpt-interval`
(checkpoint.py wired + kill-and-resume verified Nov 18 ~07:15 EST) — long
runs are now restart-safe, which changes what can be attempted (see §5).

## 0. Numbering — 79–83 verified free

The local list (`candidates/`) ends at 78. 79–83 are the next free numbers,
verified before writing. 60/61/62/65 are Cosmortis's — do not duplicate
them, do not write their follow-ups. 77 and 78 are already specced — not
re-specced here; the new candidates are for the matrix AFTER 77/78, or for
replacing them if the research shows a better first shot (see §4: 82 jumps
the queue on cost, 77/78 keep their places otherwise).

CORRECTION (coordinator, Nov 18, after writing): the "verified free" check
was against the LOCAL list only — the repo already had Cosmortis's candidate
79 (Graph + Random-Walk Memory, written 04:24 EST Nov 18, commit 01b91b5),
which the local workspace did not have. Collision found during the sync:
two 79s. Fix: the graph candidate is renumbered to 84 (single-file rename,
least churn — this set was already synced and is referenced throughout this
survey and the plan); 79–83 here keep their numbers. Future researchers:
check the REPO list, not just local, before numbering.

## 1. Where the run stands, and what changed since phase 18

- **76 KILLED** (matrix 24): EMA/SWA blurs the circuit out of existence.
  Seed 0 EMA: rcopy 99.50%, pop 4.28% (bar ≥10 — FAIL), probe 0.877
  (bar ≤0.30 — FAIL), gold pop 18.2% (bar ≥40 — FAIL); raw seed 0 was
  pop 6.16%, probe 0.668, gold pop 26.1% — the EMA split is FARTHER from
  gold than the raw split on BOTH seeds. Seed 1 EMA BREAKS the passing
  seed: rcopy 71.82% (raw 99.41%), pop 0.52% (raw 21.9%), probe 1.098
  (raw 0.282). EMA-from-0 ablation is worse still (pop 0.51%, gold pop
  1.0%). The one number that matters for this phase: the EMA gold pop
  PEAKS at 38.2% at step 600, then collapses to 1.0% while rcopy stays
  98.5% — the averaged weights pass through a good region mid-training
  and then leave it. The trajectory visits a good region; no averaged
  point stays in it. That observation is candidate 82's entire premise.
- **75 KILLED as a mechanism** (matrix 24): hard top-1 read, MQAR 94.20%
  (best 8-pair number in the read line) but sweep 58.13% at 64 (bar ≥61.5
  — FAIL), 35.00% at 128 (bar ≥42.1 — FAIL), hit128 50.4% vs the soft
  control's 62.7% (−12.2 pts, bar ±2 — FAIL), margin128 −0.100 (negative
  — the true key loses to the best distractor on average). The soft
  control reproduces the 58 hops=1 control EXACTLY. The mixture was never
  the problem; the soft mean's hedge (true value ranked 2nd–3rd still
  contributing) is load-bearing.
- **74 KILLED** (matrix 24): whitened read, MQAR 79.82% (bar ≥90.35 —
  FAIL), sweep 57.92% at 64, 34.89% at 128. The whitening repaired the
  RANKING (hit128 66.9%, best in the read line; margin128 +0.365, best
  too) and accuracy still fell 11 pts vs the control. The geometry was
  never the bottleneck. The read line is now closed FIVE ways (58
  re-score, 64 refine, 67 residual, 75 hard-select, 74 whitening) — the
  only remaining read-side shot is 77 (test-time adaptation), which this
  phase does not re-spec.
- **73 PASS** (matrix 23, Cosmortis): switch 83.01% / 83.87% on both
  seeds, gate split clean (pre-flip 0.0013, post-flip 0.9989), ablations
  move 83.9 / 81.8 pts, 65 extra params, MQAR guard 83.48%. First clean
  PASS on the switch pole. Consequence: the switch line is CLOSED. No
  further switch candidate is proposed in this phase — 69 (surprise) and
  71 (disagreement) are dead twice over, and 73 owns the pole.
- **68 width clause SETTLED** (CPU deciding run): joint works at both
  widths, width buys ~nothing measurable (MQAR +2.7 pts d=128 vs d=64,
  inside the 5-pt close-call band, CPU-on-CPU). Do not re-propose width
  studies. The composition reference is now 68-joint d=64 seed 1 (rcopy
  99.3%, MQAR 89.2%, parity 100%, sweep 61.5% at 64) and d=128 seed 1
  (rcopy 99.94%, MQAR 91.89%, sweep 61.86% at 64).
- **Checkpoint wiring DONE + verified** (Nov 18 ~07:15 EST): all 10
  trainers `--resume` + `--ckpt-interval` (default 500), kill-and-resume
  test PASSED on the comp76 gate seed 0 (SIGTERM after step 1000, resumed
  from `comp76-gate-step1000.pt`, final numbers bit-identical to the
  matrix-24 clean run). Long runs are now restart-safe. Consequence for
  this phase: a 6000-step gate (~2000 s) or a 2000-step joint (~3000 s)
  no longer risks a full re-run on a restart, and new trainers should
  wire checkpoint.py from the first build, not as a retrofit.

## 2. The three recurring failures, and what the literature says about each

### Failure 1 — Pop collapse / stack init-dependence (68/70)

The shape, restated from the run's own numbers because it is the
diagnosis everything else hangs on: seed 0 solves rcopy at 100% with
pop 6.2% (68) / 3.9% (70) and depth 23–27, while seed 1 passes cleanly
(pop 21.9%, depth 3.86). The probe loss rises monotonically 0.164 →
0.736 through two full-supervision episodes (70). Teacher forcing +
entropy floor (68), closed-loop re-supervision (70), and trajectory
averaging (76) all fail to un-commit the settled basin. 70's verdict
is the standing diagnosis: drift is structural once the controller has
committed; a schedule does not un-commit it.

What the literature says, and what this phase adds:

- **Exposure bias is the named mechanism, and it fits exactly.**
  Bengio et al. 2015, "Scheduled Sampling for Sequence Prediction with
  Recurrent Neural Networks", arXiv:1506.03099 (OpenAlex, 2,697
  citations): training on gold inputs while testing on the model's own
  outputs creates a train/test distribution mismatch; the model's own
  errors compound at test time. 68's protocol IS scheduled sampling in
  action form (teacher forcing 1.0 → 0 over steps 0–600) — and the drift
  begins exactly when the anneal ends. The literature's two canonical
  fixes are (a) DAgger — train on the model's own induced states with
  expert labels (Ross et al. 2011, arXiv:1011.0686; Ross et al. 2010,
  "A Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning", OpenAlex 2,539 citations) — and (b)
  Professor Forcing — adversarially match the dynamics of forced vs
  free-running (Lamb et al. 2016, arXiv:1610.09038, OpenAlex 732
  citations; see §6). Both are now candidates (80 and 83). The honest
  caveat, stated up front: 70 already showed that re-supervision does
  not un-commit a SETTLED basin — so 80's claim rests entirely on
  timing (continuous aggregation from step 600, before the basin
  settles, vs 70's trigger firing at step 1600+), and its disagreement
  diagnostic is written to catch exactly that.
- **The soft stack is a shortcut, and shortcut learning is the frame
  for it.** Geirhos et al. 2020, "Shortcut learning in deep neural
  networks", Nature Machine Intelligence (OpenAlex, 4,626 citations):
  models solve tasks by the easiest available regularity, not the
  intended mechanism, whenever the two come apart. Verified this
  session in `prototypes/torch_lab/scm.py`: the stack update is a
  convex combination, `S <- a_push*pushed + a_pop*popped + a_noop*S`
  with softmax actions. A partial pop (a_pop ≈ 0.06/step) shifts the
  stack a little every step while the read head compensates — so the
  model CAN solve rcopy at 100% while popping 6.2% in the output
  window. Task success and circuit correctness are decoupled BY
  CONSTRUCTION of the soft stack. Every fix so far (68/70/76) tried to
  change what the controller is taught while leaving the decoupling in
  place. Candidate 79 removes the decoupling instead: hard argmax
  execution, where emitting rev[k] REQUIRES k pops. The literature
  precedent for separating trace generation from execution is Chen et
  al. 2020, "Compositional Generalization via Neural-Symbolic Stack
  Machines" (NeSS), arXiv:2008.06662 (OpenAlex, 69 citations): a neural
  net generates traces, a symbolic stack machine executes them, and the
  combination reaches 100% generalisation on SCAN, few-shot
  compositional instructions, compositional machine translation, and
  context-free grammar parsing — WITHOUT training supervision on
  execution traces. The transfer here is the split itself (neural
  controller + exact executor), not the 100% headline, which is on
  language tasks, not rcopy — stated as such in the spec.
- **The sharp-minimum story is now disfavoured by the run's own
  evidence, and the survey says so.** The textbook responses to a
  sharp/late minimum are SWA (Izmailov et al. 2018, arXiv:1803.05407 —
  tried as 76, KILLED), SAM (Foret et al. 2020, "Sharpness-Aware
  Minimization", arXiv:2010.01412 — verified this session; seeks
  parameters in uniformly-low-loss neighbourhoods, SOTA on CIFAR /
  ImageNet at the time), and weight interpolation (WiSE-FT: Wortsman et
  al. 2022, "Robust fine-tuning of zero-shot models", CVPR 2022,
  OpenAlex 1,155 citations — interpolating fine-tuned and zero-shot
  weights; Frankle et al. 2020, "Linear Mode Connectivity and the
  Lottery Ticket Hypothesis", arXiv:1912.05671, OpenAlex 300 citations).
  76's evidence cuts against the sharpness framing: the EMA sits
  between θ_600 and θ_final (distances 1.27 vs 1.86) and still fails
  every leg — the failure is a CIRCUIT change (the controller stops
  popping), not a sharp point in weight space. SAM is therefore NOT
  specced as a candidate: it optimises for flatness of a point that is
  already known to be in the wrong circuit. Interpolation IS specced
  (82), because it tests a different hypothesis than 76: not "the
  average is good" (dead) but "some single point on the segment between
  the good checkpoint and the drifted final is good" — and 76's own
  ablation (gold pop peaks 38.2% at step 600, then collapses) says the
  trajectory passes through a good region. If 82 finds no passing α,
  the segment hypothesis dies with it, and the L2-SP weight-anchor
  (Li et al. 2018, "Explicit Inductive Bias for Transfer Learning",
  arXiv:1802.01483, OpenAlex 376 citations — penalise drift from the
  good checkpoint in weight space) dies too, since it trains toward
  the same region 82 shows is unreachable on the segment. That
  decision chain is written into 82's spec.
- **Grokking argues AGAINST longer training, and the survey records
  the argument.** Power et al. 2022, "Grokking: Generalization Beyond
  Overfitting on Small Algorithmic Datasets", arXiv:2201.02177
  (OpenAlex, 962 citations): on small algorithmic tasks, generalisation
  can appear long AFTER the training loss saturates. The naive reading
  ("train the gate longer and the circuit will grok") is contradicted
  by the probe trajectory: the circuit is PRESENT early (gold pop
  38–62% at step 600) and then LOST while task loss stays at 0.000 —
  anti-grokking. Longer training moves away from the circuit, not
  toward it. A 6000-step gate is now feasible (checkpointing), but the
  evidence says it would measure the same drift for longer, not fix
  it. Not a candidate; listed as an open thread in §7.
- **The original stack papers set the baseline the run has now
  exceeded in diagnosis, not in mechanism.** Grefenstette et al. 2015,
  "Learning to Transduce with Unbounded Memory", arXiv:1506.02516
  (OpenAlex, 305 citations) and Joulin & Mikolov 2015, "Inferring
  Algorithmic Patterns with Stack-Augmented Recurrent Nets",
  arXiv:1503.01007 (OpenAlex, 390 citations): both use soft differentiable
  stacks, both report the controller learning push/pop — neither
  reports a seed-dependent pop collapse, because neither measured a
  per-action gold split. The run's contribution here is the diagnostic
  (gold split + probe loss), not the device.

### Failure 2 — Recall at 128 pairs (the wall is data, not mechanism)

The case for changing the falsifier, with the arithmetic:

- Key-collision ceiling at 128 pairs is **45.0%** (Cosmortis, 3000
  sims; also 64.5% at 64 pairs, 94.6% at 8). The task itself caps the
  score: `batch_mqar2` samples keys iid over vocab 64, so a query key
  that appears twice with different values is genuinely ambiguous —
  the gold answer is the value of the pair the sampler chose, and the
  model cannot know which occurrence was chosen. No readout, geometry,
  whitening, hard selection, or adaptation can beat an
  information-theoretic cap on an ambiguous query; the optimal
  deterministic strategy scores E[1/k] over queried keys, which is the
  ceiling.
- Best number in the run is 61b's **42.1% — 93.6% of the ceiling**.
  Remaining headroom is 2.9 points, i.e. noise. Five read-side
  mechanisms (58/64/67/74/75) all died inside that corridor, and two
  of them IMPROVED the ranking while accuracy fell (74: hit128 66.9%,
  accuracy −11 pts; 75: MQAR 94.2% at 8 pairs, hit128 −12.2 pts).
  The read line is closed because the task is capped, not because the
  reads are weak.
- The answerable version of the task is ALREADY SOLVED: candidate 65's
  distinct-key MQAR passes cleanly at **99.8% at every load** (keys
  sampled without replacement, ceiling 100%). Recall at 128 pairs on a
  task where the answer exists is a solved problem in this run.
- **Conclusion: retire the colliding-128 headline bar.** Any future
  recall-at-load falsifier should be written against the distinct-key
  task (`batch_mqar2_distinct`, key_vocab 256 for the 128-pair probe),
  where the ceiling is 100% and a gain is a gain. 77's headline is the
  last run against the colliding task, and it is kept as written (it
  was specced before this conclusion, and its K=0/random-pair controls
  still test the adaptation mechanism cleanly) — but if 77 lands in the
  40–45% corridor, the verdict records a ceiling hit, not a pass, and
  the follow-up is 77's mechanism re-run on distinct-key 128, not
  another colliding-task candidate. No new colliding-task recall
  candidate is proposed in this phase.
- What the field says about the remaining shot (77): the test-time
  adaptation literature is the freshest in this phase and it points
  one way. Ryan et al. 2026, Microfitting, arXiv:2611.20258 (abstract
  read in phase 18, re-verified this session): a small adapter trained
  per document and cached, **38.2% relative improvement** over the base
  model on open-book enterprise Q&A (DeepSeek V4 Flash). Wu et al.
  2026, TTT-Consolidate, arXiv:2611.02104 (OpenAlex, 0 citations —
  brand new, Nov 2026): test-time training on reasoning trajectories
  as adaptation data, up to +20 points over the best aggregation
  baselines on math/STEM benchmarks. And a third datapoint found this
  session: Onoda et al. 2026, "How Many Exposures Does a World Model
  Need?", arXiv:2611.12324 (abstract read this session): a 35M-param
  world model updating ALL its parameters at test time learns to
  predict four in five unseen game mechanics at ≥80% accuracy on
  ARC-AGI-3, half of them within ~80 exposures — without updates only
  one in seven does at all. All three headlines are on real tasks, not
  MQAR — stated as such — but all three say test-time adaptation on the
  task's own data buys large gains where frozen weights plateau. 77 is
  the run's only test of that claim on recall, and it stays in the
  plan. (An arXiv "test-time adaptation" search this session returned
  vision/domain-adaptation papers only — no additional language-model
  datapoint; recorded as a dead end in the research notes.)

### Failure 3 — The composition line (68/70 pass from one init only)

The composition line's blocker is Failure 1, not a separate mechanism
problem: the joint passes 59's falsifier verbatim from seed 1 (rcopy
99.3%, MQAR 89.2%, parity 100%, sweep 61.5% at 64, all three
dissociations clean) and the gold circuit SURVIVES joint training
from that seed. What is missing is seed-robustness of the STACK
column, and every stack fix so far has been tried on the gate, not
the joint. The composition candidates in this phase are therefore all
gate candidates with a joint clause (if the gate passes on seed 0,
the joint runs from it under 59's falsifier) — no new joint architecture
is proposed, because the joint is already proven to work given a
passing gate.

What the field says about composition as such:

- Lake & Baroni 2018, "Generalization without systematicity",
  arXiv:1711.00350 (OpenAlex, 648 citations): sequence-to-sequence
  recurrent networks fail compositional generalisation systematically.
  Lake & Baroni 2023, "Human-like systematic generalization through a
  meta-learning neural network", Nature (OpenAlex, 396 citations):
  meta-learning (training the model to learn compositional rules from
  few examples) recovers human-like systematic generalisation where
  plain training fails. The transfer for this run is narrow: the stack
  column's failure is not "cannot compose" in the SCAN sense — the
  joint from seed 1 composes fine — it is "cannot reliably LEARN the
  device". Meta-learning the stack controller (train across many rcopy
  variants so the controller learns to learn push/pop) is a real
  follow-up, but it is a bigger build than any candidate here and it
  answers a different question than the gate asks. Parked, not specced;
  listed in §7.
- Chen et al. 2020, NeSS (above): the neural-trace + symbolic-execution
  split is the composition-relevant precedent, and it maps onto
  candidate 79, not onto a new joint architecture.
- Progressive Networks / frozen columns (59/63) already tried the
  separation route in this run: 59's columns coexist (MQAR 90.6%,
  parity 100%) but the stack still went quiet under joint training;
  63's sequential freezing is the named follow-up of 59 and is a
  separate line from the gate fixes here. Nothing in this phase
  re-proposes a column or trunk change — the gradient-fix family is
  closed by 50's kill (the shared parity gradient is EXACTLY ZERO on
  most steps; CAGrad renormalises a zero vector), and the trunk-fix
  family is closed by 49/44 (cosines ~0.0004, no directional conflict
  to remove).

## 3. The ranked shortlist (phase-19 research)

1. **79 — Hard Stack Execution (argmax actions, NeSS split).** The
   single idea most likely to break the pop-collapse problem (see §4
   for the reasoning in full). It is the only candidate that removes
   the soft stack's decoupling of task success from circuit
   correctness, rather than teaching around it. Falsifier: the 68
   gate bars on seed 0 (rcopy ≥90%, pop ≥10%, depth ≥2.0, probe
   ≤0.30, gold output-pop ≥40%) + seed-1 guard + joint under 59's
   falsifier if the gate passes. Cost ~0.4 h for both gates, ~0.85 h
   more for the joint.
2. **82 — WiSE-FT checkpoint interpolation (θ_600 ↔ θ_final).** The
   cheapest test in the phase (~15 min of evals if the step-600
   checkpoint exists in `checkpoints/`, else one ~650 s gate re-run
   with `--ckpt-interval 100`). It tests whether any single point on
   the segment between the good mid-training checkpoint and the
   drifted final passes the gate — the hypothesis 76's ablation
   (gold pop peaks 38.2% at step 600) directly motivates, and the
   hypothesis 76 itself could not test (averaging blurs; a single
   interpolated point does not). Runs FIRST in the plan on cost, even
   though it is ranked second on mechanism value.
3. **77 — Transductive store adaptation (already specced).** The last
   read-side shot and the only test-time-compute win the run has not
   tried. Literature support is the freshest in the phase
   (Microfitting 38.2% relative, TTT-Consolidate +20 pts, WARC 4/5
   mechanics ≥80%). Kept as written; the verdict rules already say a
   40–45% landing is a ceiling hit, not a pass.
4. **78 — Anchor shared TTT state (already specced).** The strongest
   paper of phase 18 (Anchor, 2.3–3.1× recall, 10× smaller state at
   7–8B) with the loosest toy translation (2 layers, one boundary to
   cross). Kept as written; runs after 77.
5. **81 — Constant small anchor (70's named follow-up #1).** Aux
   action CE weight fixed at 0.1, never annealed. Prevention, not
   cure: 70 showed re-supervision cannot un-commit a settled basin,
   so the test is whether weak continuous supervision stops the basin
   forming. Cheapest training test in the phase (~650 s per gate
   seed). Ranked below 79 because an anchor competes with the task
   loss every step and can be drifted around, where 79 removes the
   drift's hiding place.
6. **80 — DAgger free-running supervision.** Continuous dataset
   aggregation on the model's own induced states from step 600,
   labelled by the gold schedule. Differs from 70 in timing
   (continuous from 600, before the basin settles, vs trigger-fired
   at 1600+) and from 68 in distribution (induced states, not gold
   trajectories). Ranked below 81 because it is the more complex
   build for a hypothesis 70 already dented, and its disagreement
   diagnostic may show the mechanism is vacuous (if the controller
   already matches gold on its own states at step 600, there is
   nothing to aggregate).
7. **83 — Professor Forcing (70's named follow-up #2).** Adversarial
   dynamics matching between teacher-forced and free-running hidden
   states (Lamb et al. 2016, arXiv:1610.09038, 732 citations). The
   heavyweight follow-up: probe-first (a linear probe on forced vs
   free states must distinguish them, or the premise dies at the
   probe like 71 did), then the full adversarial build. Ranked last
   on build cost (~2× gate cost) and GAN-instability risk at toy
   scale, not on the idea — if 79/80/81 all fail on the same leg,
   83 is the remaining device that changes the training dynamics
   rather than the supervision schedule.

## 4. Plan for the post-reset matrix

Revised order: **82 → 77 → 78 → 79 → 81 → 80 → 83**, all local CPU,
AdamW lr 2e-3, one training at a time (box rule), smokes first,
headlines after the smoke clears. The revision from the phase-18
order (77 → 78 → new) is 82 jumping the queue, and the reason is
cost alone: 82 is ~15 minutes of evals (or one gate re-run if the
checkpoint is gone) and it is the only candidate that can close the
run's #1 open problem before any training runs. If the parent prefers
77 → 78 first as promised, 82 fits in the gap after 78 at no cost to
the plan — the order of 77/78 vs 82 does not change any outcome, only
which answer lands first.

Cost and pacing: weekly tokens reset tonight 6:48 PM EST; the run
continues on the 1B at NORMAL pace. Estimated CPU cost: 82 ≈ 0.25 h
(0.45 h if the gate re-run is needed); 77 ≈ 1–1.5 h (0.5 h build +
evals); 78 ≈ 1–1.5 h; 79 ≈ 0.4 h gates + 0.85 h joint if the gate
passes; 81 ≈ 0.4 h gates + 0.85 h joint if it passes; 80 ≈ 0.45 h
gates + 0.85 h joint if it passes; 83 ≈ 0.1 h probe + ~1 h gates +
0.85 h joint if it passes. Total worst case ≈ 7–8 h CPU. With
`--resume` wired into all trainers, a restart no longer costs a full
re-run — relaunch with the identical command + `--resume` and the run
continues from the latest checkpoint (same `--steps` — a checkpoint is
only valid for the run with the same total steps; see
`results/checkpoint-wiring-notes.md`). New trainers (79/80/81/83)
must wire checkpoint.py from the first build.

**77/78 spec caveat (added Nov 18, after the phase-18 specs were
written): Cosmortis flagged spec problems in candidates 77/78 on Nov
18, which is part of why they are parked until after the reset. The
runner MUST read his flags (repo `comms/cosmo-inbox.md`) and fix the
specs before building either one — do not build 77/78 from the
phase-18 files as written without checking the flags first. This is a
second reason 82 leads the matrix: it buys time for the 77/78 spec
fixes while still producing an answer.**

First-run priority after the reset: 82's checkpoint check (2 min —
look in `checkpoints/` for a comp76 gate checkpoint carrying
`theta_600` in its extra, or a comp68 gate step-500/600 periodic
file). If it exists, run 82's interpolation evals immediately. If
not, start 77's build while 82's gate re-run is queued behind it —
do not burn a gate re-run before 77 if the checkpoint is missing,
because the re-run is the same cost as 77's first evals and 77 is
already built-ready.

Stop / pivot rules:

- If 82 finds a passing α on seed 0: run the seed-1 guard, then the
  joint from the interpolated weights under 59's falsifier. If the
  joint passes, the composition line closes (seed-robust by
  procedure) and 79/80/81/83 drop to guard-only status — run 79 as a
  single-seed mechanism check (does hardness also fix it, or was the
  segment the whole story?) and stop the rest.
- If 79 passes the gate on seed 0: the soft stack was the problem.
  Run the joint, then run 81 as the cheap confirmation (does the
  anchor also hold under hard execution, or is hardness sufficient
  alone?) and deprioritise 80/83 — the mechanism is found, do not
  burn hours confirming it three ways.
- If 77 fails (K=3 ≈ K=0, or lands 40–45% at 128): the read line is
  closed for good. Retire the colliding-128 headline bar in all
  future falsifiers; re-bar recall-at-load to distinct-key 128
  (ceiling 100%, 65 already at 99.8% — the follow-up is 77's
  mechanism re-run on distinct-key 128, not a new read).
- If two consecutive stack candidates fail on the SAME leg with the
  SAME diagnosis (e.g. gold action accuracy high but pop still
  collapsing, or the basin entered before step 600): stop the stack
  line and pivot to pre-600 interventions — an anchor applied DURING
  the supervised period, or a different reversal device (39's CASM
  stack is the only other one in the run, 84.1% rcopy standalone,
  below the 90% bar — stated, not hidden). Do not burn a third
  candidate on the same failed leg.
- If 83's linear probe cannot distinguish forced from free hidden
  states in the 68 baseline (accuracy ≈50%): 83 is KILLED at the
  probe, like 71 was — no adversarial build, no gate runs. The probe
  is the gate.

**Dependencies:** none of 79–83 depends on 77/78's outcome. 82
depends only on a step-600 checkpoint existing (or one gate re-run).
79/80/81/83 depend only on the 68 gate trainer and the rcopy task.
60/61/62/65 are Cosmortis's — do not re-run. Claim each job in
comms/tasks.md before building (coordination rule).

**Re-barring (read before claiming anything):** the colliding-128
headline bar (≥42.1%) is RETIRED after 77 — see §2, Failure 2. The
recall-at-load falsifier for any candidate after 77 is the
distinct-key 128 task (ceiling 100%). The composition reference stays
68-joint d=64 seed 1 (rcopy 99.3%, MQAR 89.2%, sweep 61.5% at 64)
and d=128 seed 1 (rcopy 99.94%, MQAR 91.89%). The LM crown reference
is the WikiText-2 d=128 ratio 0.323 (trm_ttt/transformer). 73 owns
switch (83.01% / 83.87%, both seeds) — no switch candidate is in
this matrix.

## 5. What was skipped, and why

- **SAM (Sharpness-Aware Minimization) as a gate candidate.** Considered
  and NOT specced: Foret et al. 2020, arXiv:2010.01412, verified this
  session. 76's evidence disfavours the sharpness framing (the EMA
  sits between θ_600 and θ_final and still fails every leg — the
  failure is a circuit change, not a sharp point). SAM optimises for
  flatness of a point already known to be in the wrong circuit, at 2×
  the forward/backward cost. If 82 finds a passing α, SAM becomes a
  live follow-up (train toward the flat region around that point); if
  82 finds none, SAM is dead too. Parked behind 82, not specced.
- **L2-SP / EWC weight anchor to the step-600 checkpoint.** Considered
  and NOT specced, same reasoning: Li et al. 2018, arXiv:1802.01483
  (376 citations); Kirkpatrick et al. 2017, EWC, PNAS (OpenAlex,
  12,746 citations). Both train toward the θ_600 region; 82 tests
  whether that region is reachable on the segment at eval-only cost.
  If 82 passes, L2-SP is the way to TRAIN toward the passing point;
  if 82 fails, L2-SP is dead too. Parked behind 82.
- **Cross-seed model soup (average the seed-0 and seed-1 gate
  checkpoints).** Still 76's named follow-up, not a candidate — and
  now weakened by 76's own finding: averaging two points on ONE
  trajectory destroys the circuit; averaging across two inits is the
  same operation with MORE distance between the points. If 82 finds
  that single points on a segment can pass, a two-seed soup becomes
  live again (it is a segment between two passing points, not an
  average over a trajectory); until then it is parked behind 82.
- **Distillation from the passing seed to the failing seed.** Still
  skipped (phase 18 §4): 70 showed supervision does not un-commit a
  settled basin, and a teacher the student can ignore is the same
  failure with a different loss. It becomes live only if 80 shows the
  basin is entered LATE and the induced-state distribution is the
  lever — then a teacher applied on induced states could hold the
  controller out of the basin. Parked behind 80.
- **Train the gate longer (6000 steps, grokking).** Not a candidate:
  the probe trajectory is anti-grokking (circuit present at step 600,
  lost by 2000 while task loss stays 0.000). Longer training measures
  the same drift for longer. Now feasible (checkpointing) but not
  indicated. Listed as an open thread in §7, not a candidate.
- **Meta-learning the stack controller (Lake & Baroni 2023).**
  Considered, not specced: a real follow-up (train across many rcopy
  variants so the controller learns to learn push/pop), but a bigger
  build than any candidate here and it answers a different question
  than the gate asks. Parked; listed in §7.
- **A second refinement layer / refinement variants / contrastive key
  loss / RMC variants / width studies / bidirectional read /
  surprise gating / ACT / pause tokens / Landmark / RETRO / Hopfield
  iteration / hash buckets / static tables / plain fixed-state SSMs /
  energy descent / second hop / train-at-load variants / wider keys /
  mixed loads.** Banned by the brief and/or owned-and-dead in this run
  (42, 20, 54, 48, 09, 55, 58/64/67/74/75). None proposed. The
  colliding-128 task is retired as a falsifier (see §2) — no candidate
  in this phase hunts in the 3-point corridor under the 45.0% ceiling.
- **Sleep consolidation / Library of Layers / MoR / HRM / ATLAS v2 /
  GDN-2 / log-linear GDN / MemReasoner / ARMT / DNC / PKM / NSA /
  CRAM.** Surveyed and killed or owned in earlier phases (candidates
  15, 16, 17, 20, 22–30). None re-proposed.

## 6. Sources read this session

- Lamb et al. 2016, Professor Forcing: A New Algorithm for Training
  Recurrent Networks, arXiv:1610.09038 (OpenAlex, 732 citations):
  adversarial domain adaptation to match the dynamics of a recurrent
  network under teacher forcing vs free-running sampling; acts as a
  regulariser, improves test likelihood on character-level Penn
  Treebank and sequential MNIST; T-SNEs show the dynamics match.
  Trade-offs with scheduled sampling discussed. (arXiv abstract read.)
- Bengio et al. 2015, Scheduled Sampling for Sequence Prediction with
  Recurrent Neural Networks, arXiv:1506.03099 (OpenAlex, 2,697
  citations): training on gold inputs while testing on the model's own
  outputs creates exposure bias; sampling between gold and model
  outputs during training mitigates it.
- Ross et al. 2011, DAgger (arXiv:1011.0686); Ross et al. 2010, A
  Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning (OpenAlex, 2,539 citations): dataset
  aggregation — train on the states the model's own policy induces,
  labelled by the expert; no-regret guarantees.
- Chen et al. 2020, Compositional Generalization via Neural-Symbolic
  Stack Machines (NeSS), arXiv:2008.06662 (OpenAlex, 69 citations):
  neural net generates traces, symbolic stack machine executes them;
  100% generalisation on SCAN, few-shot compositional instructions,
  compositional machine translation, and context-free grammar parsing,
  without supervision on execution traces. (arXiv abstract read.)
- Geirhos et al. 2020, Shortcut learning in deep neural networks,
  Nature Machine Intelligence (OpenAlex, 4,626 citations): models
  solve tasks by the easiest available regularity, not the intended
  mechanism, whenever the two come apart.
- Grefenstette et al. 2015, Learning to Transduce with Unbounded
  Memory, arXiv:1506.02516 (OpenAlex, 305 citations): the original
  neural stack (soft, differentiable).
- Joulin & Mikolov 2015, Inferring Algorithmic Patterns with
  Stack-Augmented Recurrent Nets, arXiv:1503.01007 (OpenAlex, 390
  citations): stack-augmented RNNs for algorithmic patterns.
- Foret et al. 2020, Sharpness-Aware Minimization for Efficiently
  Improving Generalization, arXiv:2010.01412 (arXiv abstract read):
  seeks parameters in neighbourhoods having uniformly low loss;
  SOTA on CIFAR-10/100, ImageNet at the time; robustness to label
  noise.
- Wortsman et al. 2022, Robust fine-tuning of zero-shot models, CVPR
  2022 (OpenAlex, 1,155 citations): WiSE-FT — interpolating
  fine-tuned and zero-shot weights improves robustness with no
  inference cost.
- Frankle et al. 2020, Linear Mode Connectivity and the Lottery Ticket
  Hypothesis, arXiv:1912.05671 (OpenAlex, 300 citations): checkpoints
  along a training trajectory are often linearly connected (no loss
  barrier on the segment).
- Li et al. 2018, Explicit Inductive Bias for Transfer Learning with
  Convolutional Networks, arXiv:1802.01483 (OpenAlex, 376 citations):
  L2-SP — penalise drift from the starting point in weight space.
- Kirkpatrick et al. 2017, Overcoming catastrophic forgetting in
  neural networks, PNAS (OpenAlex, 12,746 citations): EWC —
  Fisher-weighted penalty on drift from the previous task's weights.
- Power et al. 2022, Grokking: Generalization Beyond Overfitting on
  Small Algorithmic Datasets, arXiv:2201.02177 (OpenAlex, 962
  citations): on small algorithmic tasks, generalisation can appear
  long after training loss saturates.
- Lake & Baroni 2018, Generalization without systematicity,
  arXiv:1711.00350 (OpenAlex, 648 citations): seq2seq RNNs fail
  compositional generalisation systematically.
- Lake & Baroni 2023, Human-like systematic generalization through a
  meta-learning neural network, Nature (OpenAlex, 396 citations):
  meta-learning recovers human-like systematic generalisation.
- Ryan et al. 2026, Microfitting: Continual Learning via Cached
  Test-Time Training, arXiv:2611.20258 (abstract re-read this
  session): per-document adapter, 38.2% relative improvement over the
  base model on open-book enterprise Q&A (DeepSeek V4 Flash).
- Wu et al. 2026, Consolidating Reasoning with Test-Time Training,
  arXiv:2611.02104 (OpenAlex, 0 citations — Nov 2026): test-time
  training on reasoning trajectories, up to +20 points over the best
  aggregation baselines on math/STEM benchmarks.
- Onoda et al. 2026, How Many Exposures Does a World Model Need?,
  arXiv:2611.12324 (abstract read this session): a 35M-param world
  model updating all parameters at test time learns 4/5 unseen game
  mechanics at ≥80% accuracy on ARC-AGI-3, half within ~80 exposures;
  without updates only 1 in 7 does at all.
- Papers cited from earlier phases (flagged, not re-read): Izmailov
  et al. 2018, SWA, arXiv:1803.05407; Wortsman et al. 2022, Model
  Soups, arXiv:2203.05482; Ramsauer et al. 2020, Hopfield Networks is
  All You Need, arXiv:2008.02217; William et al. 2026, Anchor,
  arXiv:2611.04327; Guo et al. 2026, DeltaFlow, arXiv:2608.01240.

## 7. Notes for the runner

- Controls already exist for 79/80/81/83 (68 gate seed 0: rcopy
  100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64; seed 1: rcopy
  99.4%, pop 21.9%, depth 3.86 — do NOT re-run; 70 gate seed 0: pop
  3.9%, depth 26.9, probe 0.736 — do NOT re-run) and for 82 (76's
  EMA ablation: gold pop peaks 38.2% at step 600 — do NOT re-run).
  The 68 joint seed-1 numbers (rcopy 99.3%, MQAR 89.2%, sweep 61.5%
  at 64) are the joint baseline — do NOT re-run.
- Every candidate names its exact diagnostics to log in the result
  JSON BEFORE the matrix — for 79 the gold-action accuracy is the
  verdict (if the controller cannot classify gold actions, the hard
  stack is untrainable, not merely failing); for 80 the disagreement
  rate is the verdict (if ≈0 at step 600, DAgger is vacuous); for 82
  the per-α gate table IS the verdict; for 83 the linear probe is the
  gate (if it cannot distinguish forced from free, stop — do not
  build the discriminator).
- New trainers (79/80/81/83) must wire checkpoint.py from the first
  build (`--resume` + `--ckpt-interval`, `resumed_from` in the result
  JSON) — do not retrofit after a restart kills a run. 82 needs no
  trainer if the checkpoint exists; if it needs a gate re-run, use
  the already-wired `train_comp68.py` with `--ckpt-interval 100`.
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay
  clean. Seeds: 0 throughout, with second seeds where the falsifier
  demands them (79/80/81/83 need both gate seeds; 82 needs both only
  if seed 0 finds a passing α).
- Open threads (not candidates): a 6000-step gate as a drift
  diagnostic (feasible now, not indicated — probe rises monotonically);
  meta-learning the stack controller (Lake & Baroni 2023 — bigger
  build, different question); L2-SP / SAM / cross-seed soup, all
  parked behind 82's verdict (see §5); 77's mechanism re-run on
  distinct-key 128 if 77 lands in the ceiling corridor.
- Token usage: 100% weekly / 1B 996M left at ~12:26 EST (coordinator
  brief; not independently verified here). Reset tonight 6:48 PM EST;
  weekly burn recurrence starts Sat Nov 21 ~10:10 AM EST. Run at
  NORMAL pace on the 1B — do not burn fast.
