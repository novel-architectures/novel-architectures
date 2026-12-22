# Candidate 200 — Iterative Energy Retrieval (IER): the read is a fixed-point clean-up, not one dot product

> Design batch 199, Dec 9, 2026 (~15:30 EST). Local only, no AWS touched,
> no Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> This candidate is a TOY-PROTOYPE candidate, not a char-LM screen: it
> tests the last untried idea on the Nov 14 divergent list at MQAR scale
> first, with a hard gate before any char-LM work is owed. See
> logs/design-199.md for why this one survives scrutiny and what was
> rejected.

## Name

Iterative Energy Retrieval: stored items are attractors of an energy
function, and reading is gradient descent on that energy for a few
steps — a corrupted or partial cue converges to the right stored item,
where a single dot product returns a blurry average of near-matches.

## Core mechanism (in plain words)

Every retrieval mechanism in this run reads in one shot: one dot
product, one scan, one weighted average. A noisy or partial query —
the realistic case in reasoning, where the cue is not an exact key —
smears across every near-match at once. IER trades retrieval compute
for state size: the stored patterns are attractors of an energy
function, and the read starts from the query and iterates 3-5 gradient
steps toward the nearest stored pattern. A half-remembered cue gets
cleaned up by the iteration instead of averaged away by it. The
weights and stored items do not change during reading; the query state
does — this is a different axis from test-time weight updates (Titans)
and from bigger states (the pigeonhole answer).

## Why this, why now

- This is the last untried idea on the Nov 14 divergent list, and the
  list is now otherwise fully measured. Six of the seven ideas have
  screen or toy verdicts: SKM killed at MQAR 7.4% (candidate 04/35 —
  keys collapse late); SCM killed on parity at chance (candidate 05);
  HPM killed as a recall candidate, MQAR 47.7% with a collapsing pair
  sweep (candidate 37); GRWM failed single-hop recall, heldout 0.436
  at 64 pairs (torch-grwm-mqar2hop.json); SOM (bounded surprise) dead
  at the DeltaNet floor, MQAR 0.1248 (torch-bounded_surprise-mqar.json);
  WCA killed at Gate 0, the bit does not survive 16 steps (candidate
  122). IER (#6) is the only one never built. The brainstorm ranked
  it behind SKM/SCM/HPM/GRWM precisely because it needs stable
  iteration — and every idea ahead of it has now failed, so the
  remaining question is whether retrieval *compute* (iteration) buys
  what storage *size* could not.
- The run's own MQAR numbers say where the gate has to be. Comp101
  is at ceiling on the easy variants (0.9494 at 8 pairs, ~1.0 on the
  64-pair distinct task) but NOT on the standard colliding task:
  0.8886 at 16 pairs (mqar-16-c1-comp101.json) and ~0.89-0.90 at 64
  pairs (load52 0.9035 / load54 0.8896 variants). The discriminating
  regime is standard MQAR with key collisions at 16-64 pairs, and
  the noisy-query variant (25% of query-key dims masked) is where a
  one-shot read smears worst. That is the gate: IER has to beat its
  own 1-step ablation where the cue is degraded and the store is
  crowded, not where the task is already saturated.
- The counter-evidence is named first, because it is strong. Every
  recall primitive tried in this run has failed the same way: the
  pair sweep collapses as pairs grow (HPM 58.8 -> 4.3%, GRWM hit
  rate 0.78 -> 0.35 from 8 to 128 pairs, kNN 68.7 -> 6.3%). IER's
  iteration is supposed to *resist* that collapse by disambiguating
  near-matches — but the collapse shape has now beaten five different
  mechanisms, and the honest prior is that it beats IER too. The
  screen is designed to fail cheaply and exactly if so: the
  iteration-count curve (1 vs 3 vs 5 steps) is the mechanism, and a
  flat curve kills the claim for the cost of the prototype, ~$0.
- The second counter-consideration: the 124 Coconut lesson (latent
  thought: extra compute per position, 6.9x cost, no win) and the 137
  ACT lesson (the halting unit learned to take ~1 step) both say
  extra compute at read time is a mechanism the optimizer routes
  around. IER's iteration is read-time compute of the same family —
  but it is *prescribed* iteration (a fixed 3-5 steps on a fixed
  energy), not a learned halting/gating decision, so the 137
  failure mode (the unit learns to skip) does not apply by
  construction. If the prescribed iteration still buys nothing, the
  read-compute axis closes with it.

## Mechanism (exact)

Prototype scale, per the Nov 14 brainstorm sketch (d=64, 2 layers,
tiny CPU — the same scale as candidates 01-09):

- State: a set of stored patterns `P` (up to 32 patterns, each d=64)
  — for the prototype, store raw projected tokens, not a matrix.
  Update appends the projected token to `P` (drop oldest /
  least-used when full). No per-step matrix update.
- Energy: `E(y) = - Σ_i exp(-||y - p_i||² / τ)` (soft-min distance
  to stored patterns), τ learned or tuned — the distance version
  first, it is easier to debug than a Hopfield-style `-yᵀWy`.
- Read: initialise `y_0 = W_q q`. Iterate 3-5 steps:
  `y_{k+1} = y_k - η·∇E(y_k)` (gradient step toward the nearest
  stored pattern), with η learned / tuned. Return `y_final` (and
  optionally the nearest stored pattern itself) to the output head.
  All real arithmetic — no complex tensors in any hot loop (141
  lesson: complex exp is ~70x slower on CPU; IER is real-valued
  anyway, state it so no one "optimises" it into complex form).
- The model is a new `SequenceModel` in `prototypes/torch_lab/
  models.py` (the SKMLayer precedent — the module lives in the
  shared file, the candidate is one model constructor). Two blocks,
  same d=64 as the Nov 14 prototypes.

## The gate (stage 0 — MQAR toy, local CPU only)

Harness: the run's existing MQAR harness
(`prototypes/torch_lab/train_comp85_mqar.py` +
`scripts/cpu-screen/run_mqar_screen.sh` family, protocol v1: d=64,
batch 64, steps 2000, lr 2e-3, seed 0, vocab 64). Train on clean
queries; evaluate on clean AND noisy queries (noisy = 25% of the
query-key dims masked, the brainstorm's partial-cue test). Pair
counts 16 and 64, standard `batch_mqar2` WITH collisions (the
discriminating regime — the distinct variant is saturated at ~1.0
for comp101 and cannot distinguish mechanisms).

Comparators, re-measured in the same batch (do not cite stale
numbers as the gate): (a) comp101 (`c1-comp101`) at 16 and 64
pairs — anchors 0.8886 @ 16, ~0.89-0.90 @ 64 standard; (b) the
1-step ablation — the identical IER build with the read iteration
count set to 0 (return `y_0`, no gradient steps), at both pair
counts, clean and noisy. Sanity floors (not gates): DeltaNet 0.13,
flat transformer 0.467 @ 8-pair — if IER lands near either, the
build is broken, not the idea; diagnose, do not verdict.

Decisive quantities (seed 0; a second seed is owed ONLY if the
decisive gap lands in the 0.05-0.10 band, 156/158 precedent):
(1) IER-minus-1-step accuracy on NOISY queries at 64 pairs
(positive = iteration cleans the cue); (2) IER-minus-comp101
accuracy on noisy queries at 64 pairs; (3) IER-minus-1-step on
CLEAN queries at both pair counts (the exact-recall falsifier —
iteration must not hurt clean recall); (4) the iteration-count
curve: accuracy at 1 vs 3 vs 5 steps on noisy 64-pair queries;
(5) mode collapse: the rate at which distinct queries retrieve
the same stored item, IER vs 1-step (must not exceed the 1-step
rate by > 0.10).

- PASS (stage 0): IER beats 1-step by >= 0.10 on noisy 64-pair
  queries AND matches comp101 within 0.05 on noisy 64-pair
  queries AND clean-query exact recall is not hurt (IER >= 1-step
  - 0.02 at both pair counts) AND no mode collapse. The recall
  primitive is real. Follow-up: Q-design-201 designs the char-LM
  attachment (IER read as an auxiliary recall module on 169(c)),
  and Q-screen-200 (the conditional char-LM screen) is designed
  then. Propose no GPU proof on a toy result.
- LOCATED FINDING (iteration helps, not enough): IER beats 1-step
  by >= 0.10 on noisy 64-pair queries but trails comp101 by >
  0.05 there — iteration is a real mechanism that does not reach
  the best model. Follow-up: iteration on top of a TTT state
  (rather than a raw pattern store) is the next design question,
  not this candidate's.
- LOCATED FINDING (iteration helps small stores only): IER beats
  1-step by >= 0.10 at 16 pairs but < 0.05 at 64 pairs — iteration
  cleans small stores, not crowded ones; the scaling claim fails
  and the pigeonhole answer is still "no".
- KILLED: IER beats 1-step by < 0.05 on noisy 64-pair queries, OR
  hurts clean exact recall by > 0.02, OR mode-collapses (same-item
  rate exceeds 1-step by > 0.10), OR the iteration-count curve is
  flat (3 ≈ 5 ≈ 1 within 0.02 — iteration is decoration, the 130
  shape). The divergent brainstorm closes entirely: all seven
  ideas measured, none surviving at toy scale.
- INCONCLUSIVE: the decisive gap lands in the 0.05-0.10 band — a
  second seed is owed (pre-registered above), not a third seed.
  Pre-registered tie-break (163d lesson): a gap within 0.02 of
  the 0.10 threshold reads INCONCLUSIVE, not a located branch.
- DEFERRED (not killed): the build fails — gradients do not flow
  through the read iteration (grad probe fails) or the energy
  gradient is ~0 (the read is a no-op and the gate is vacuous, the
  160 shape) — the question is untested, not disproven (192/193
  precedent: generation-infeasible, not killed). Record what
  blocked it; no second build variant is owed.

Falsification list (gate stops, verdict deferred, not killed):
the grad probe fails (loss does not fall in 5 steps); the read
does not move the query (mean ||y_final - y_0|| ≈ 0 at smoke
scale — the iteration is a no-op); the energy gradient is ~0;
the 1-step ablation is not the identical build with iteration
count 0 (a different model is not an ablation, the 128 lesson);
the comp101 re-measure misses its anchors by > 0.05 at either
pair count (a broken harness, not a result — the 172-paired
anchor lesson); train/eval seeds overlap (memorisation, the
harness's own rule).

## What the sibling prototypes measured (why this is not a repeat)

- 04/35 SKM: MQAR 7.4%, keys collapse late — the sort key never
  learned a usable ordering. IER has no learned key: patterns are
  stored directly and the read iterates on the query, so the
  key-collapse failure mode does not apply by construction. If IER
  fails, it fails on the iteration, not on a key.
- 05/36 SCM: parity at chance (48.6%); the stack's win was on
  reversed copy (99.1% vs 71.1%), a different task. IER is not a
  stack and is not tested on parity — its claim is recall under
  noisy cues, and its gate is MQAR, not parity.
- 37 HPM: MQAR 47.7%, pair sweep collapses 58.8/47.7/28.1/11.9/4.3%
  — the same collapse shape IER must resist. HPM's failure is the
  bar: IER's noisy-64-pair number has to hold where HPM's fell
  to 4.3%.
- GRWM: single-hop heldout 0.436 at 64 pairs (multihop 1.0) — the
  walk finds paths but cannot do basic recall. IER's gate is
  single-hop recall first; a multihop variant is not owed until
  single-hop passes.
- 09 SOM (bounded surprise): MQAR 0.1248, at the DeltaNet floor —
  the surprise gate never learned a useful write rule. IER writes
  everything (append to the pattern store); there is no write gate
  to learn, so the SOM failure mode does not apply.
- 122 WCA: killed at Gate 0, the bit does not survive 16 steps —
  the channel was broken at the primitive level before any LM task.
  IER's Gate 0 equivalent is the read-movement check above: if the
  iteration does not move the query, the candidate dies at the
  probe, before the MQAR runs.

## NOT-included list

- A char-LM screen for IER in this batch: premature — the recall
  primitive is unproven at toy scale, and a char-LM screen cannot
  adjudicate a recall claim (char-LM val is not a recall metric;
  the 155 lesson: H-Net already copies at ~0.19 without any
  intervention). The char-LM attachment is Q-design-201's job,
  only if stage 0 passes.
- Supervised sort keys for SKM (the untested variant in 04's file):
  supervising the key to encode pair identity hands the model the
  answer's address — it changes the task, not the mechanism. Not
  a follow-up, a different claim.
- IER on top of a TTT state (iteration cleaning a fast-weight
  read): confounds the iteration claim with the TTT claim. Only
  after stage 0 shows iteration helps on a raw pattern store.
- More iterations (10+ steps) or a learned step count: confounds
  iteration-count with the read mechanism; 3-5 steps is the
  brainstorm's prescription and the gate's curve (1/3/5) is the
  measurement. A learned halting unit is the 137 failure shape.
- Hopfield-style `-yᵀWy` energy: the distance energy is easier to
  debug and is specified first; the Hopfield form is a variant,
  not the claim. Only if the distance form shows legs.
- Parity / copy-with-delay as the decisive task: the brainstorm's
  SKM/SCM falsifiers used them, but IER's claim is specifically
  noisy-cue recall — MQAR with masked query dims is the decisive
  task, and copy-with-delay is a reported diagnostic, not a gate.

## Implementation

- Reuse everything verified: the MQAR harness
  (`prototypes/torch_lab/train_comp85_mqar.py`,
  `scripts/cpu-screen/run_mqar_screen.sh` family, protocol v1),
  the comp101 MQAR build (re-measured in-batch, do not cite stale
  numbers as the gate), the `SequenceModel` pattern from
  `prototypes/torch_lab/models.py` (SKMLayer precedent — new model
  constructor in the shared file, 2 blocks, d=64). New code is the
  IER layer only (pattern store + energy + iterated read) plus the
  noisy-query eval variant (mask 25% of query-key dims at eval
  only — train on clean queries).
- The grad probe must verify: loss falls in 5 steps; the read moves
  the query (mean ||y_final - y_0|| > 0 at smoke scale — if it is
  ~0 the iteration is a no-op and the gate is vacuous); the energy
  gradient is nonzero; the 1-step ablation (iteration count 0) is
  the identical build (same weights path, iteration count only).
  If the probe fails, the candidate is DEFERRED, not killed (see
  Verdict).
- Gate runs (seed 0; second seed only if the decisive gap lands in
  the grey band): IER (3 steps) + IER (5 steps) + 1-step ablation
  + comp101, at 16 and 64 pairs, clean and noisy eval — 16 runs.
  Report per run: heldout accuracy (clean + noisy), the
  iteration-count curve, the mode-collapse rate, the read-movement
  distance, and the distance-to-correct vs distance-to-nearest-wrong
  gap before vs after iteration (the brainstorm's log: the claim
  is that the gap widens with iteration — report it, do not gate
  on it).
- Expected cost: local CPU only, $0 AWS. Each 2000-step MQAR run
  is ~15 min for comp101 (877s measured) and ~2-3x for IER (the
  read iteration dominates); the batch is ~4-6h wall, run nohup'd
  like a screen batch (fire-and-forget pattern — the impl agent
  exits after launch verification, the driver collects on its
  ticks). No instance, no backstop, no AWS CLI.

## Screen (conditional — Q-screen-200)

There is no char-LM screen in this batch for candidate 200. The
QUEUE row Q-screen-200 is the CONDITIONAL char-LM screen: it is
gated on (a) Q-impl-200's stage-0 gate PASS (driver-verified) AND
(b) a follow-up design (Q-design-201) specifying the char-LM
attachment (IER read as an auxiliary recall module on 169(c),
with its own ablation and verdict branches). Do NOT dispatch
Q-screen-200 until both are recorded. If stage 0 fails (KILLED
or LOCATED with no pass), Q-screen-200 closes as
KILLED-at-smoke / deferred with no launch, and the divergent
brainstorm list closes entirely (see Follow-up).

Follow-up: if stage 0 PASSES, Q-design-201 designs the char-LM
attachment — the open question is where the iterated read lives
(auxiliary module beside the TTT state, or replacing the recall
column's one-shot read) and the spec must carry the stage-0
numbers as its prior; if stage 0 is a LOCATED FINDING
(iteration helps, not enough), the follow-up is iteration on top
of a TTT state, designed only if the driver judges the gap
closeable; if KILLED, the Nov 14 divergent list is fully
measured — SKM, SCM, HPM, GRWM, SOM, WCA, IER all closed — and
the next design must come from the screen-scale diagnostics
(199's outcome) or a genuinely new idea, not that list. If
DEFERRED, record the blocker exactly; no second build variant is
owed.

## Sources

- Divergent brainstorm (Nov 14): IER ranked #6, "tests whether
  retrieval compute can trade for state size"
  (candidates/brainstorm-divergent.md §6).
- Candidate 04/35 SKM: MQAR 7.4%, keys collapse
  (candidates/04-sorted-key-memory.md).
- Candidate 05/36 SCM: parity chance; stack wins reversed copy
  (candidates/05-stack-counter.md).
- Candidate 37 HPM: MQAR 47.7%, pair sweep collapses
  (candidates/45-knn-memory.md).
- GRWM: single-hop heldout 0.436 at 64 pairs
  (results/torch-grwm-mqar2hop.json).
- Candidate 09 SOM: MQAR 0.1248
  (results/torch-bounded_surprise-mqar.json).
- Candidate 122 WCA: killed at Gate 0, bit does not survive 16
  steps (candidates/122-wave-cellular-automaton-memory.md).
- MQAR screen brief (Nov 26): protocol v1, comp101 0.9494 @ 8
  pairs, 0.8886 @ 16 pairs, distinct variant saturated
  (results/mqar-screen-brief-2026-11-26.md).
- 124 lesson: latent thought, extra compute per position, 6.9x
  cost, no win (LESSONS.md Dec 2).
- 137 lesson: ACT halting unit learned ~1 step (LESSONS.md Dec 2).
- 155 lesson: H-Net already copies rare tokens at ~0.19
  (LESSONS.md Dec 3).
- 192/193: DEFERRED generation-infeasible, untested not disproven
  (LESSONS.md Dec 8-9).
- 163d: tie-break precedent (LESSONS.md Dec 5).

## Verdict (filled by the driver after the gate)

## Result
