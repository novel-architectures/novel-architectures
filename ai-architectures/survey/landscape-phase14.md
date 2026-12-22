# Non-transformer landscape — phase-14 update, Nov 17, 2026

What is new since `landscape-phase13.md`. Research only — no training run in
this phase. Sources actually read via the arXiv helper / browser this session:
Joulin & Mikolov 2015, Stack-Augmented Recurrent Nets, arXiv:1503.01007
(abstract, §4.2, §5.1, §6 read in full); He et al. 2015, Deep Residual
Learning, arXiv:1512.03385 (abstract read). Papers read in earlier phases and
cited again here are flagged as such (Progressive Networks 1606.04671, Set
Transformer 1810.00825). The arXiv helper itself timed out twice this session
(socket read timeout, not a 429) — the two papers above were read through the
browser instead, from the arXiv HTML / ar5iv copies the search returned, and
are cited from what was actually read. Nothing here is a claim about a run in
this workspace.

Context: matrix 19 killed both of its candidates (63 at Stage 1, 64 at smoke)
and narrowed the LM crown (WikiText-2 ratio 0.394 vs the ≤0.39 bar), while 53's
standard chain landed with no verdict change (WEAKENED PASS). On Cosmortis's
side since phase 13: 61 KILLED (61b 42.1% at 128, guard 83.8%) and 62 KILLED
at smoke (the reranker trades the guard for the 128 number) — and his
key-collision ceiling finding plus the 65 distinct-key probe now frame the
whole 128-pair question. Usage ~70% at the time of writing (1B additional
tokens 0%, untouched); target ~95% by Wed Nov 18 4 PM EST, stop heavy work by
6:40 PM, reset 6:48 PM.

## 0. Numbering — 66 and 67 verified free

The repo (`ai-architectures/candidates/`) list ends at 65 (Cosmortis's
Distinct-Key MQAR Probe). 66 and 67 are the next free numbers, verified before
writing. 65 is Cosmortis's and its headline is in flight on his Kaggle — do
not duplicate it, do not write a distinct-key task candidate. 60/61/62 are
Cosmortis's and killed — do not re-run them, do not write their follow-ups
without his queue note.

## 1. The 45.0% ceiling — what the bar should be now

The oracle ceiling over the MQAR task itself (Cosmortis,
`ai-architectures/results/mqar-key-collision-ceiling.md`, 3000 sims, vocab 64):
97.9 / 94.6 / 89.2 / 79.1 / 64.5 / **45.0%** at 4/8/16/32/64/128 pairs. The
sweep's fall is mostly the ceiling falling, not the read failing — every
load-family model's gap to ceiling is roughly flat (3–9 pts) across loads.

The bars that were impossible, stated plainly: "beat 53a by ≥5 pts at 128"
demands 45.4%, above the 45.0% ceiling. That bar killed 60's and 61's +5 legs
and sits written in 62's spec (line 34) — none of those three models could
have cleared it in principle. 64's re-bar to 61b's 42.1% left 2.9 pts of
headroom total. The 128-pair wall is, to first order, a data problem (key
collisions in `batch_mqar2` itself) rather than a model problem — the read
holds up and the task gets ambiguous.

What the bar should be now, for any collision-task candidate:

- Judge 128-pair numbers as gap-to-ceiling and as deltas vs an in-matrix
  control trained at the same load — never as +5 over the best 128-trained
  model. Concrete: for a tp64 model, the honest bar is the control headline
  (34.6%) + 5 = **39.6%** — half the 10.4-pt headroom from control to
  ceiling, 5.4 pts under it. For a tp128 model, the honest bar is gap-to-
  ceiling ≤ 3 pts (61b's 2.9) with the guard held — the guard is the leg
  that actually killed 61b, not the 128 number.
- The 8-pair guard (≥90% vs ceiling 94.6%) stays a live, attainable bar.
  It is the leg that kills now.
- Hit and accuracy must not be conflated: hit128 (63.7% on the matrix-19
  control) already exceeds the 45.0% accuracy ceiling, because hit counts
  exact-pair top-1 ranking, which value ambiguity does not cap the way
  accuracy is capped. Hit is the ranking metric, accuracy the conversion
  metric. Bars on accuracy128 above 42.1% are not ambitious, they are
  unphysical — do not write another one.
- Until 65 lands, no 128-pair accuracy bar above 42.1% should be written
  for any collision-task candidate. If 65 confirms the ceiling (sweep holds
  flat on distinct keys), the task-side fix is proven and the collision
  task's 128-pair bars stay ceiling-aware forever; if it refutes it, the
  ceiling note gets corrected and the bars re-think from the 65 numbers.

## 2. The 36-vs-59 stack diff — the exact differences

Done line by line this session (`scm.py` + `train_scm.py` vs `comp59.py` +
`train_comp59.py` / `train_comp63.py`). The stack layer, tau anneal, LR, data,
steps and forward path are identical; the shared-embedding gradient and the
joint schedule are exonerated by 63 (stage 1 is single-task and still fails);
36's recorded `aux_counter_weight: 1.0` is inert on rcopy (the code applies
aux only on parity). Two live differences remain:

1. **Head/vocab width.** 36 trains with head `Linear(64, 16)` and a 16-row
   embedding; 59/63 use head `Linear(64, 64)` and a 64-row embedding. CE
   over 64 classes, 48 of which never appear as rcopy targets, dilutes the
   early gradient into the read during exactly the soft window when the
   controller must discover push-then-pop.
2. **Random init draw.** 36's stack is built first after `manual_seed(0)`; in
   59/63 the recall column is built first, so the stack init is a later draw.
   And 59 and 63 are the same init failing twice, not two independent
   failures — both do `manual_seed(0)` then build the same `Comp59Model`.

The failure shape is a trap, not slow learning: 36's entropy stayed ~0.97
for ~400 steps, then fell to 0.001 with push 18.5% and loss 0.03; 63's loss
stuck at ~2.7 from step ~200 with entropy 0.012, push 4.9%, pop 1.29% — the
controller committed early to mostly no-op, and a saturated softmax has a
~zero Jacobian, so it cannot escape. Joulin & Mikolov (§4.2) say it outright:
learning a stack controller "is often too hard to learn only with SGD" and
they use random restarts on top; §6 questions whether a continuous
representation is appropriate for discrete stack ops at all. Candidate 66
is the port that removes difference #1 plus their random-restart
prescription as a seed clause for difference #2.

## 3. The ranked shortlist (phase-14 research)

1. **66 — 36's Stack, Ported Faithfully.** 59's `Comp59Model` unchanged
   except the rcopy head `Linear(d, 64)` → `Linear(d, 16)`; construction
   order kept so the stack column's seed-0 init is identical to 63's failing
   init. Falsifier: standalone-stack gate FIRST (63's stage-1 protocol,
   rcopy ≥90% AND pop ≥10% AND depth ≥2.0) with a seed-1 clause — seed-1
   pass = init luck, joint proceeds from seed-1 weights (WEAKENED PASS
   discipline); both seeds failing = KILLED, head-width theory dead — then
   59's joint falsifier (rcopy ≥90% AND MQAR >46.7% AND parity len 32 >80%
   in one model, sweep ≥40% at 64, double dissociation) plus
   phase-split push/pop and per-layer diagnostics. Ranked first because it
   is the named follow-up to the run's sharpest open kill, the diff is
   exact (two differences, one removed, one measured), the gate is 10 min
   of CPU and decides the whole composition line before any joint headline
   burns.
2. **67 — Residual Value-Refinement Read.** 64's Set-Transformer refinement
   over the top-k=8 values, added as a zero-init residual onto the hop-1
   weighted mean (final read = mean + refine), so at init the model IS 52
   and the keys keep the exact gradient path 52 trains through. Falsifier:
   smoke gate MQAR ≥80% AND stem hit8 ≥90% (gradient-flow check #1); headline
   MQAR ≥90.27% AND sweep64 ≥61.4% AND guard ≥90% AND accuracy128 ≥39.6%
   (+5 over the control's 34.6%, 5.4 pts under the 45.0% ceiling) AND gap128
   ≤24.1 (narrowed ≥5 from 29.1) AND hit128 within ±2 pts of the control's
   63.7%, plus stem hit8 ≥90% at headline (gradient-flow check #2) and a
   refine-off ablation recovering control numbers. Ranked second because it
   is the other named follow-up from matrix 19 (64's kill names it), its
   mechanism is diagnosed rather than guessed, and its bars are the first
   in the run built under the ceiling — but the residual branch may simply
   be ignored by a model that already has a working stem, and 64's smoke
   says the value side punishes optimism.

All files are in the repo (`ai-architectures/candidates/66-`, `67-`, this
file) and locally (`candidates/66-`, `67-`, `survey/`), build-ready,
following the template exactly, each with a numeric falsifier against a named
baseline from this run's own tables.

## 4. Matrix-20 plan

Order: **66 → 67**, all local CPU, seed 0, AdamW lr 2e-3, one training at a
time (box rule), smokes first, headlines after the smoke clears. 66 first:
its 10-min gate decides the composition line — if the gate passes, the joint
headline runs; if it fails at both seeds, the composition line is closed
and the matrix's remaining time goes to 67. 67 second: smoke (both arms,
~11 min), then the refine-on headline (~38 min); the matrix-19 control
headline stands as the headline control, re-run only if 67's residual-off
smoke control deviates >5 pts from the matrix-19 control smoke.

Cost and pacing: usage ~70% at writing, target ~95% by Wed Nov 18 4 PM EST,
stop heavy work by 6:40 PM, reset 6:48 PM, 1B additional tokens untouched.
Estimated matrix-20 cost: 66 ≈ gate 594 s + joint ~2875 s (+594 s seed-1
gate only if seed 0 fails) ≈ 1–1.2 h CPU; 67 ≈ smokes ~11 min + headline
~38 min ≈ 0.8 h CPU. Total ~2–2.5 h of CPU training — fits with slack for
one re-run, and roughly two research+matrix cycles fit before the wind-down,
so this plan is deliberately tight: two candidates, no third item except the
still-open WikiText-2 d=128 secondary probe as filler if time remains (it
changes no verdict).

Bar note for the runner: 66's gate reuses 63's stage-1 bars exactly — do not
re-bar them. 67's bars are ceiling-aware by construction; if 65's headline
lands mid-matrix, read it before 67's headline runs — a ceiling confirmation
corroborates the bars, a refutation means the coordinator re-thinks them
before the headline, not the runner re-barring on the fly. Check
comms/tasks.md before claiming either (65's headline and 53's seed-1
replication are both live on Cosmortis's Kaggle).

## 5. What was skipped, and why

- **A distinct-key task candidate (65's territory).** Skipped as owned, not
  as wrong: 65 is Cosmortis's, its headline is in flight on Kaggle
  (kernel 145589931, 2000 steps tp128/kv256). Its smoke already leans
  ceiling-confirming (82.8% MQAR at 200 steps tp64, drop 8→64 only 12.4 pts
  vs 34 for 61a's smoke). Do not write a second distinct-key design.
- **Aux-loss-on-hop-1 variant of 67.** The other branch of the matrix-19
  note ("a residual hop-1 read, or an auxiliary loss on the hop-1 read").
  Not run alongside 67: two variants at once would confound the
  attribution. It is the named follow-up if the residual branch is ignored
  (refine-magnitude ~0) or if the residual fails.
- **Mahalanobis / whitened read.** Still parked, sixth phase running: 67
  tests the value side without touching the scoring function, and the
  whitened read changes the scoring function (a ranking attack, not a
  conversion attack). If 67 fails with hit flat and accuracy flat, the
  whitened read is the named follow-up.
- **Hard top-1 read.** Still parked behind 67 for the same reason: it
  changes which value is selected (ranking), not how the selected values
  convert. If 67 shows the top-k values carry no recoverable signal beyond
  the hop-1 mean, hard top-1 is the next probe — it tests whether the
  mixture itself is the failure.
- **A second refinement layer / refinement over the full store / refinement
  that sees the keys.** Skipped as 67 variants: a key-seeing refinement is
  58a again, and a second layer is a different candidate with a different
  attribution. If one residual layer passes, a second layer is the named
  follow-up with its own falsifier.
- **RMC distinct per-slot writes** (the notebook follow-up from 46/51, named
  by 57's verdict: "the write is the failure"). Legitimate and open — 57
  fixed every 51-blamed diagnostic and MQAR stayed 7.2%. But it was not
  specced this phase: the mechanism (per-slot write addressing) exists only
  as a notebook sketch, and the two ranked candidates answer sharper holes
  with controls already run. It stays the named RMC follow-up for phase 15,
  not a matrix-20 item.
- **A fresh stack design** (as opposed to 66's port). Not specced now: the
  port has to fail first. 66's falsifier names it explicitly as the fallback
  if the gate fails at both seeds — writing it before the port runs would
  duplicate the question the gate answers.
- **39's CASM stack as the 59-column replacement.** Below the bar
  (84.1% rcopy standalone) and already named in 59's spec as the fallback
  carrying a stated risk. It is not a rescue for a gate that demands ≥90%.
- **Freezing the embedding after Stage 1 (63 variant).** Moot: 63 died at
  Stage 1, not on drift. It stays parked behind a 66 gate pass.
- **61/62 follow-ups (61 at d=128, 61 + 58, 62 + wide keys, 62 seed 1).**
  Skipped: both are killed (61 on the guard leg, 62 at smoke on the guard),
  and 62's own queue note says the next probe after both is a different
  store, not a different read — which is 65, already running.
- **53 follow-ups (53 at d=128, 53 seed-1 replication).** 53's seed-1
  replication is already running on Cosmortis's Kaggle (kernel 145501592)
  — do not duplicate. A 53 scale-up would duplicate 61's question at 4×
  the step cost.
- **60 follow-ups (mixed loads with more steps at 128, curriculum
  small→large).** Skipped: 60's per-load losses (0.16/1.17/2.02) say the
  128-pair loss never converged under dilution, and 53a already shows full
  2000 steps at 128 gives 40.4% — the schedule question is answered in both
  directions. A 4000-step mixed-load run would test step count, not a
  mechanism.
- **Contrastive key loss at any new load or width.** Skipped on the merits,
  fifth kill: 48, 52b, 53b, 60b and now 61b's contrast — 61b is the one
  place it helped (+16.7 pts over 61a at 128), and that help still left the
  guard missed. It is not a mechanism for either ranked candidate (67 runs
  lam 0.0 by design).
- **Gradient fixes on composition, further variants** (GradNorm, uncertainty
  weighting, MGDA standalone, second PCGrad/CAGrad variant). Family closed
  by 50's kill. 66 needs no gradient fix by construction — and if 66's gate
  fails at both seeds, no gradient fix would save it either.
- **Separate embeddings per column** (the parked follow-up from 49). Not
  indicated: 49's and 59's embedding-gradient cosines (~0.00) say the shared
  embedding is not an interference site, and 66 keeps the shared embedding
  deliberately so the port changes one variable.
- **ACT / ponder variants** (55 owns that, dead). 55 collapsed MQAR to 45.6%
  and switch to 53.1% with a flat ponder split. No ponder variant gets a
  candidate.
- **Pause tokens, Landmark Attention, RETRO-style chunk retrieval, Hopfield
  iteration, hash buckets, static tables, plain fixed-state SSMs, energy
  descent, surprise gating, load-scaled temperature, orthogonal-key
  penalties.** Banned by the brief and/or owned-and-dead in this run (42,
  20, 54, 48). None proposed.

## 6. Notes for the runner

- Candidate 65 is Cosmortis's and its headline is in flight — do not run
  it, do not write a 65 follow-up, and read its headline the moment it
  lands (it re-frames 67's bars if it refutes the ceiling). Candidate 62 is
  Cosmortis's too (KILLED at smoke — do not re-run). 60/61 are KILLED (do
  not re-run). 53's seed-1 replication is running on Cosmortis's Kaggle
  (kernel 145501592) — do not duplicate.
- Matrix 20 order: 66, 67. 66 builds on 59's files (`comp59.py` /
  `train_comp59.py` / `train_comp63.py`) — the only new code is the 16-way
  rcopy head; 67 builds on 64's verified files (`load64.py` /
  `train_load64.py`). Claim each job in comms/tasks.md before building
  (coordination rule). The lesson from matrix 18 (54b): before claiming a
  variant, read the candidate file's Result section IN FULL, not just the
  results dir.
- Controls already exist for 66 (63's stage-1 headline: rcopy 11.5%, pop
  1.29%, depth 2.34 — the gate's failing control, do NOT re-run) and 67
  (matrix-19 refine-off control headline: MQAR 90.27%, sweep64 61.4%,
  128-pair 34.6%, hit128 63.7% — do NOT re-run the headline; the
  residual-off smoke control is mandatory on the 67 code path). Do not
  re-run 52a or 51 as controls — cite them. 66's gate bars stop the run:
  a failed gate at both seeds stops 66, it does not get re-run with a
  different order. 67's stem-hit checks are build checks: a stem hit8
  below 90% is a stop-and-fix signal, not a headline.
- Every file names its exact diagnostics to log in the result JSON. Add
  them BEFORE the matrix — the NSA lesson was that unlogged diagnostics
  are lost diagnostics, and for 66/67 the diagnostics ARE the verdict
  (phase-split push/pop for 66, refine-magnitude and stem hit for 67).
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay clean.
  Seeds: 0 throughout, with 66's seed-1 gate as the one exception (runs
  only if seed 0 fails the gate).
- Token usage: ~70% at writing (1B additional tokens 0%, untouched).
  Pacing target ~95% by Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM,
  reset 6:48 PM. Matrix 20 fits in the remaining budget with slack (see
  §4). Roughly two more research+matrix cycles fit before the wind-down.
