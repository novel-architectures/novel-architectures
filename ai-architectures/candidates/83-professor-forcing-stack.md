# Candidate 83 — Professor Forcing Stack Gate (adversarial dynamics matching between teacher-forced and free-running hidden states)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 78. This is 70's named follow-up #2,
> the heavyweight one ("the constant small anchor, then Professor
> Forcing"). It runs LAST in the post-reset plan on build cost and
> GAN-instability risk, not on the idea — and it is probe-gated like 71
> was, so it can die cheaply before any adversarial training runs.

## Name
Professor Forcing Stack Gate (a discriminator distinguishes the
controller's hidden states under teacher forcing from its hidden states
under free-running; the controller is trained adversarially to make
them indistinguishable)

## Core mechanism (in plain words)
Teacher forcing and free-running are two different dynamical regimes:
under forcing, the stack state follows gold actions and the controller's
hidden states live on the gold trajectory; under free-running, the
controller's own errors feed back into its hidden states and the
dynamics diverge — that divergence IS the drift (70's probe 0.164 →
0.736). Professor Forcing (Lamb et al. 2016, arXiv:1610.09038, OpenAlex
732 citations) attacks the divergence directly: train a discriminator D
to tell forced hidden states from free-running hidden states, and train
the controller (the generator) to fool D — adversarial domain adaptation
on the dynamics, so the network behaves the same whether it is being
taught or running free. In the paper it acts as a regulariser, improves
test likelihood on character-level Penn Treebank and sequential MNIST,
and T-SNEs show the forced/free dynamics becoming indistinguishable.
Trade-offs with scheduled sampling are discussed in the paper — and 68's
anneal IS scheduled sampling, so this candidate is the complementary
half of that pair: scheduled sampling changes the INPUTS mix, Professor
Forcing changes the DYNAMICS match.

Concretely: during the 68 gate training, run each batch twice — once
teacher-forced (gold actions) and once free-running (own actions) —
collect the controller's hidden states (the input to the action head)
from both, and train D (a small MLP, 2 layers, ~5k params) to classify
forced vs free. The generator loss is task loss + aux action CE + λ_adv
· (−log D(free states)) — the controller is pushed to produce
free-running hidden states D cannot distinguish from forced ones.
λ_adv = 0.1, D updated once per generator step (no D pre-training
phase — the paper trains jointly). The entropy floor and teacher-force
anneal stay as in 68.

Probe-first, stated as a rule because 71 died at the probe and this
candidate must be allowed to do the same: BEFORE building the
adversarial loop, train a LINEAR probe on forced vs free hidden states
from a FROZEN 68 gate (seed 0, final weights). If the probe cannot
distinguish them (accuracy ≈50%), there is no dynamics gap to match
and the premise is dead — KILLED at the probe, no adversarial build,
no gate runs. If the probe distinguishes them easily (accuracy >80%),
the gap is real and the build proceeds.

## Why it could beat a transformer
- It is the only candidate in the phase that changes the TRAINING
  DYNAMICS rather than the supervision schedule or the executor. 68
  (supervision), 70 (triggered supervision), 76 (averaging), 81
  (constant supervision), 80 (aggregated supervision) all leave the
  forced/free dynamics gap in place and hope supervision bridges it.
  Professor Forcing closes the gap itself: if the controller's hidden
  states are indistinguishable between regimes, the controller cannot
  drift into a free-running-only circuit, because there is no
  free-running-only region of hidden-state space to drift into.
- The literature precedent is the strongest dynamics-matching result
  in the field, and it was demonstrated on exactly the kind of
  sequential task this gate is (character-level modelling, sequential
  generation over many steps). The paper's T-SNE evidence (dynamics
  match) is the diagnostic this candidate reproduces as its probe.
  The stochastic variant Z-Forcing (Goyal et al. 2017, OpenAlex 198
  citations) extends the same idea to stochastic RNNs — cited so the
  runner knows the family, not built here.
- Its failure is informative at the cheapest possible price. The linear
  probe costs one frozen eval + a logistic regression (~minutes). If
  the probe fails, the dynamics gap does not exist in the hidden states
  (the drift lives elsewhere — e.g. in the stack contents, not the
  controller) and the candidate dies before a single adversarial step
  runs. If the probe passes and the adversarial build still fails, the
  gap is real but adversarial matching cannot close it at toy scale —
  and the verdict names which half failed.

## What it would fail at
- The dynamics gap might not live in the hidden states. The probe
  reads the controller's hidden states (input to the action head). If
  the forced/free difference lives in the STACK CONTENTS (which the
  probe does not see) rather than the controller, the probe fails even
  though a real gap exists — and killing the candidate on that probe
  would be a false negative. The guard: run the probe on BOTH the
  controller hidden states AND the stack-top read vector. If EITHER
  distinguishes forced from free (>80%), the gap is real and the build
  proceeds with D reading the distinguishing representation. If
  NEITHER does, the gap is not in any representation D could match,
  and the probe kill stands.
- GAN instability at toy scale. Adversarial training can collapse
  (D wins immediately and the generator gets no signal, or the
  generator fools D by collapsing its hidden states to a constant).
  The mitigations are in the spec: λ_adv = 0.1 (small — the
  adversarial term is a regulariser, not the objective), D is small
  (2-layer MLP, ~5k params — it cannot overpower the controller), and
  the D-accuracy diagnostic is logged every 200 steps (if D accuracy
  leaves the 40–60% band for >400 steps, the adversarial term is
  switched off for the rest of the run and the verdict records it —
  do not burn a gate on a collapsed GAN).
- It could be too slow. Running each batch twice (forced + free) plus
  D roughly doubles the gate cost (~1300 s per seed vs ~650 s). That is
  why it runs last. If the probe passes but the full gate is too slow
  to fit the matrix window, run the seed-0 gate only and report seed 1
  as unrun — do not cut the probe or the diagnostics to save time.
- The adversarial term could fight the aux CE. The aux CE pulls the
  controller toward gold actions; the adversarial term pulls its hidden
  states toward the forced distribution. They should agree (forced
  states ARE gold-action states) — but if they conflict, the controller
  gets contradictory gradients and both fail. The diagnostic: aux act
  loss trajectory — if it rises while D accuracy falls to ~50%, the
  terms are fighting and λ_adv should be halved (0.05) once, as a
  named remedy, not tuned repeatedly.

## What would falsify it (a test that could kill it)
- Linear probe (mandatory, FIRST — the 71 rule): on a FROZEN 68 gate
  (seed 0, final weights — no retraining), collect controller hidden
  states and stack-top read vectors from forced runs and free runs of
  the same rcopy batches; train a logistic regression to classify
  forced vs free on each representation. The gap is REAL iff either
  probe scores >80% accuracy on held-out batches. If BOTH score
  ≈50% (40–60%), the dynamics gap does not exist in any representation
  D could match — KILLED at the probe, no adversarial build, no gate
  runs. (If a probe scores 60–80%, the gap is weak — run the build
  anyway but record the weak probe as a caveat; the bar for proceeding
  is >60% on either representation.)
- Gate seed 0 with Professor Forcing (mandatory, only if the probe
  passes): the 68 gate protocol verbatim (rcopy-only, 2000 steps,
  AdamW lr 2e-3, teacher forcing 1.0 → 0 over steps 0–600, aux action
  CE cosine 1.0 → 0 over steps 0–1200, entropy floor 0.5·max(0, 0.5 −
  H) while tau > 0.5), PLUS the adversarial loop (D: 2-layer MLP on
  the distinguishing representation, λ_adv = 0.1, D updated once per
  generator step). Evaluated free-running: rcopy ≥ 90% AND pop ≥ 10%
  AND depth ≥ 2.0 AND probe act loss ≤ 0.30 AND gold split output pop
  ≥ 40%. Raw seed 0 failed pop 6.2% (68) / 3.9% (70) and probe 0.736
  (70) — every leg must flip.
- Gate seed 1 with Professor Forcing (mandatory guard): same protocol,
  seed 1. rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 AND probe ≤ 0.30
  — the passing seed must stay passing under Professor Forcing. If it
  fixes seed 0 but breaks seed 1, the verdict is WEAKENED PASS.
- Dynamics-match diagnostic (mandatory, report it): D's accuracy on
  held-out forced vs free states at eval (the same probe as the
  pre-check, now on the TRAINED model). It must fall to 40–60%
  (indistinguishable) from the pre-check's >80%. If the gate passes
  but D still distinguishes them (>80%), the pass came from elsewhere
  and the mechanism claim is failed — WEAKENED PASS at best. If D
  accuracy is ≈50% but the gate fails, the dynamics matched and the
  circuit still did not form — KILLED as a stability fix, with the
  finding that dynamics matching is not sufficient.
- GAN-health diagnostic (mandatory, report it): D accuracy per 200
  steps during training. If D accuracy leaves the 40–60% band for
  >400 steps, the adversarial term is switched off for the rest of the
  run (one switch, logged) and the verdict records it. A run that
  needed the switch is a WEAKENED PASS at best.
- Verdict rule (stated up front): probe passes (>80% on either
  representation) AND gate passes all five legs on BOTH seeds AND
  D accuracy falls to 40–60% = PASS (the stack is seed-robust under
  Professor Forcing — the init-fragility line closes, and the joint
  runs from the forced seed-0 weights under 59's falsifier). Probe
  fails on both representations = KILLED at the probe. Gate passes
  but D still distinguishes = WEAKENED PASS (mechanism claim failed).
  D matches (≈50%) but gate fails = KILLED as a stability fix
  (dynamics matching is not sufficient).
- Joint headline (only if the forced gate passes on seed 0): 59's
  falsifier verbatim from the forced seed-0 weights — rcopy ≥ 90% AND
  MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE model,
  2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity 100% at
  16/32/64; double-dissociation ablations clean. The joint trains
  with the adversarial loop on rcopy steps and is evaluated
  free-running.

## Prototype plan
- Step 0 — linear probe (minutes, no training): load the frozen 68
  gate seed-0 final weights; run forced and free rcopy batches;
  collect controller hidden states + stack-top read vectors; logistic
  regression per representation, held-out accuracy. Record both
  numbers in the result JSON before any build.
- Step 1 — model: `comp68.py` unchanged; add D (2-layer MLP,
  hidden 32, ~5k params) in the trainer, reading the distinguishing
  representation (whichever probe passed; if both passed, the
  controller hidden states — the paper's object). Wire checkpoint.py
  from the first build (`--resume` + `--ckpt-interval`, `resumed_from`
  in the result JSON); D's state goes in checkpoint `extra`.
- Step 2 — trainer: 68's gate trainer verbatim + the double forward
  (forced + free per batch) + D update + λ_adv = 0.1 generator term.
  Log per-eval (every 200 steps): rcopy, pop, depth, entropy, probe
  act loss, D accuracy, aux act loss. Save the checkpoint for the
  passing seed.
- Smoke test: gate smoke, 200 steps, seed 0, Professor Forcing on.
  Criteria: finite loss, rcopy > 6.25%, D accuracy in 40–90% at step
  200 (if D is at 100% already, it has overpowered the generator —
  shrink D to 1 layer and re-smoke once; if it is at ~50% already,
  the gap may not exist — check the Step-0 probe numbers again).
- Headline: gate 2000 steps per seed (~1300 s each, double forward),
  then the joint (~3000–4000 s) if the seed-0 gate passes. Local CPU.
  Claim the job in comms/tasks.md before building (coordination rule).
  Gate first, joint after the gate clears, one training at a time (box
  rule).
- Cost control: worst case ≈ 0.1 h (probe) + 2 × ~1300 s (gates) +
  ~3500 s (joint) ≈ 1.8 h CPU. If the probe fails, the cost is the
  probe alone (~0.1 h) — that is the point of probe-gating it.

## Sources
- Lamb et al. 2016, Professor Forcing: A New Algorithm for Training
  Recurrent Networks, arXiv:1610.09038 (OpenAlex, 732 citations):
  adversarial domain adaptation matching forced vs free-running
  dynamics; regulariser, improves test likelihood on char PTB and
  sequential MNIST; T-SNEs show the dynamics match; trade-offs with
  scheduled sampling discussed. (arXiv abstract read this session.)
- Goyal et al. 2017, Z-Forcing: Training Stochastic Recurrent
  Networks, arXiv:1711.05411 (OpenAlex, 198 citations): the stochastic
  extension of the same idea — cited so the runner knows the family.
- Bengio et al. 2015, Scheduled Sampling, arXiv:1506.03099 (OpenAlex,
  2,697 citations): the complementary half (input mix vs dynamics
  match); 68's anneal is scheduled sampling.
- Candidate 70 (Drift-Triggered Re-Supervision Stack): WEAKENED PASS
  (matrix 22) — the verdict that names this follow-up second ("the
  constant small anchor, then Professor Forcing") and the finding it
  is built on (trigger fixes shallow drift, settled basin unfixable).
- Candidate 71 (Answer-Disagreement-Gated Latent Reset TRM): KILLED
  at the probe (matrix 22) — the precedent for probe-gating a
  candidate: the detector was a region detector, not a point detector
  (hit rate 51.88% vs the 80% bar), so no reset variant was built.
  83's probe rule follows the same discipline.
- Candidate 81 (Constant Small Anchor): 70's named follow-up #1 — the
  cheaper device in the same slot; 83 runs after it, not instead of it.

## Result (fill in only after running it)

**Verdict: PROBE-WEAK, build not run (matrix 25, Nov 19, 2026).**

Step-0 linear probe on the frozen 68 gate seed-0 weights
(comp68-gate-step1900.pt — no final save exists for seed 0, so the
probe uses the step-1900 periodic checkpoint, 100 steps short of
final, the same weights 82 used as theta_final):

| representation | all steps | output window (49–63) |
|----------------|-----------|----------------------|
| controller hidden (32-dim) | 73.75% | 76.79% |
| stack-top read vector (16-dim) | 73.10% | 59.78% |

Bars: gap REAL iff either >80%; both ≈50% (40–60%) = KILLED at
the probe; 60–80% = weak, build proceeds with caveat. Neither
representation clears 80%, so the gap is real-but-weak, not cleanly
separable — a linear probe distinguishes forced from free at ~74%,
and D would face the same weak signal. Notably the stack-top probe
is near chance in the output window (59.78%) even though gold pops
and the free controller barely does: the top vectors are drawn from
the same pushed values in both regimes, only the temporal pattern
differs, so a single top vector carries little regime information.

Per the spec the weak probe would let the build proceed — but the
composition line already closed on the 81 joint pass (matrix 25),
so 83 drops to guard-only and the adversarial build is NOT run.
83 closes as deprioritised with a weak probe, not killed at the
probe. Probe script: prototypes/torch_lab/probe83.py (torch
logistic regression — no sklearn in the venv); result:
results/torch-comp83-probe.json (5.8 s). The scm.py addition
(last_top_read_traj, no-grad diagnostic, no behavior change) is
the only model edit and is committed with the probe.

**Re-check (Matrix 26 leftovers, Nov 19, 2026):** probe83.py
re-run verbatim on the same frozen weights — replicates exactly:
hidden 73.75% / top 73.10% all-steps (76.79% / 59.78% output
window), gap_real false, verdict PROBE-WEAK. The weak verdict
stands; the adversarial build stays unrun (composition line
closed on 81; the build would cost ~2 × 1300 s gates + joint for
a deprioritised candidate whose mechanism the 81 result already
made moot). 83 stays PROBE-WEAK — not passed, not killed.
