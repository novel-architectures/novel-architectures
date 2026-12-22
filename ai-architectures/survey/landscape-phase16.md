# Non-transformer landscape — phase-16 update, Nov 17, 2026

What is new since `landscape-phase15.md`. Research only — no training run in
this phase. Sources actually read via the arXiv helper / browser this session:
Lamb et al. 2016, Professor Forcing, arXiv:1610.09038 (abstract);
Kirkpatrick et al. 2017, Overcoming catastrophic forgetting (EWC),
arXiv:1612.00796 (abstract); Lakshminarayanan et al. 2017, Deep Ensembles,
arXiv:1612.01474 (abstract — the ID was verified by browser search after the
helper returned a different paper for the misremembered 1612.03211);
Adams & MacKay 2007, Bayesian Online Changepoint Detection, arXiv:0710.3742
(abstract); Wang et al. 2022, Self-Consistency, arXiv:2203.11171 (abstract).
Papers read in earlier phases and cited again here are flagged as such
(Bengio et al. 1506.03099, Mnih et al. 1602.01783, Chung et al. 1609.01704,
Sun et al. 2407.04620, Joulin & Mikolov 1503.01007). Nothing here is a claim
about a run in this workspace.

Context: matrix 21 finished with 68 at WEAKENED PASS (the run's first
composition model holding all three poles in one model, init-dependent) and
69 KILLED as a mechanism at smoke (surprise inverted by construction).
Cosmortis confirmed at 13:33 EST that the 67 headline died (log frozen at
the torch-import warning since 09:07, no JSON) and he will not relaunch
before the Fri Nov 20 reset; he is PAUSED on heavy work until then (Ralph's
call), so Cosmo's side runs alone. Usage ~77% at the time of writing
(coordinator brief; not independently verified here), 1B additional tokens
untouched; target ~95% by Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM,
reset 6:48 PM. This is the LAST full research+matrix cycle: after matrix 22
the remaining time is final-report polish + summary. The plan is tight:
67 headline re-run first, then two candidates, no third item.

## 0. Numbering — 70 and 71 verified free

The repo (`ai-architectures/candidates/`) list ends at 69 (Surprise-Gated
Latent Reset TRM, killed matrix 21). 70 and 71 are the next free numbers,
verified before writing. 60/61/62/65/67 are Cosmortis's — do not duplicate
them, do not write their follow-ups, do not run a competing 67. 67's
headline re-run is the coordinator's already-made decision (first item of
matrix 22, Cosmo's box, committed load67.py/train_load67.py) — it is NOT
re-specced here and NOT counted as a research candidate.

## 1. What matrix 21 actually taught (the two findings, restated)

1. **68's drift is the failure mode, and it is measured, not hypothesised.**
   Gate seed 0 solves rcopy perfectly (100.0%, eval loss 0.00008) and then
   drifts off gold after supervision ends: aux action loss 0.16 → 0.64 over
   steps 1200–2000 while task loss stays 0.000, output pop 26.1% (seed 1's
   gold circuit holds 62.6%), layer-0 pop 6.2% fails the ≥10% bar. Gate
   seed 1 passes everything (rcopy 99.4%, pop 21.9%, depth 3.86,
   entropy@600 0.843, gold split 68.3% / 91.2% / 62.6%) and the joint from
   seed 1 passes 59's falsifier verbatim (rcopy 99.3%, MQAR 89.2%, parity
   100% at 16/32/64, sweep 61.5% at 64, all 3 dissociations clean, gold
   split survived joint training 50.4% / 88.8% / 81.9%). The supervision
   works; the sustainment does not — on one init. Once the task loss is
   ~0 there is no task gradient left to hold the controller anywhere, so
   it random-walks off gold and nothing notices, because the supervision
   was annealed to exactly zero. The next stack attempt must watch the
   drift and act on it, not re-run the same anneal.
2. **69's signal was inverted by construction, and the inversion is
   structural.** The flip is deterministic given the sequence grammar
   (always after exactly 4 query keys), so next-token surprise is LOWEST
   there; the query keys are random draws, so they carry the highest
   surprise. Change-point histogram 0/640 at flip position 21, hit rate
   20.9%, aux-0.5 remedy 18.9%. More training sharpens the inversion (the
   aux head learns the grammar), so no aux-weight tweak can fix it. A real
   fix needs a different surprise definition — task/answer error, not
   next-token CE — and it must prove the new signal fires at the flip
   before any headline is run. Also recorded: 69's spec chance baseline
   was wrong ("chance ≈ 11%" is the exact-hit chance; the ±1 metric's
   chance is 3/9 ≈ 33%, so the 30% smoke bar was below chance as written;
   the headline bar ≥80% was unaffected). The line is fixed in the 69 spec
   this session (see §5 housekeeping).

## 2. The ranked shortlist (phase-16 research)

1. **70 — Drift-Triggered Re-Supervision Stack (68 + closed-loop
   re-teaching).** 68's build unchanged; after supervision anneals off
   (step 1200) the trainer probes the controller's gold-action loss on a
   fixed probe batch every 100 steps, and if it exceeds θ = 0.30 (seed 0
   drifted 0.16 → 0.64; 0.30 sits between, catching drift while it is
   still reversible) a 100-step re-teach episode fires — teacher forcing
   p_tf = 1.0 + aux action weight 1.0, 68's full supervision briefly
   re-engaged — then a 100-step cooldown, max 3 episodes. No new
   parameters; the episode log (trigger step, act loss before/after) is
   the diagnostic that separates "drift is a schedule gap" (re-teach
   recovers gold and it sticks) from "drift is structural" (recovers and
   re-drifts until episodes exhaust). Precedent: Professor Forcing (Lamb
   et al. 1610.09038 — match free-running dynamics to teacher-forced
   dynamics) as the heavyweight version and named follow-up; EWC
   (Kirkpatrick et al. 1612.00796 — pin the solution after teaching ends)
   as the anchor precedent and the other named follow-up (constant
   w_act = 0.1). Falsifier: the 68 gate on seeds 0 AND 1 (rcopy ≥90% AND
   pop ≥10% AND depth ≥2.0 on BOTH, plus entropy@600 ≥0.5 and the gold
   phase split on BOTH — the diagnostic seed 0 failed was the phase
   split, output pop 26.1%, not entropy, which it passed at 0.875), plus
   probe act loss at step 2000 ≤ 0.30 and output pop ≥40% on both seeds;
   then 59's joint falsifier verbatim from the better seed. Both seeds +
   diagnostic clean = PASS (not weakened); one seed = WEAKENED PASS
   again; both fail = the drift is not a schedule problem. Ranked first
   because it is the brief's first priority, its mechanism is aimed at a
   measured trajectory rather than a hypothesis, and its gate is 2 × 10
   min of CPU.
2. **71 — Answer-Disagreement-Gated Latent Reset TRM (TRM-ADR).** Host
   trm_attn exactly, no new parameters (the detector reuses the main
   output head on intermediate latents). After iteration 1, read the
   answer distribution at each query position (p1); after iteration 2,
   read it again (p2); disagreement D_t = total-variation distance
   between p1 and p2; change point = argmax D_t over the 8 query
   positions; reset the latent past it; 1 rebuild iteration (total 3 =
   control's R). The signal is task/answer error, not next-token
   surprise: the rule change is where the deeper pass revises the
   shallow pass's answer, and it uses TRM's measured property (latent
   never converges, z_delta 0.74–1.11) instead of fighting it. The gold
   target moves from 69's flip position 21 to the first post-flip QUERY
   position 22 (answers exist only at query positions), chance for the
   ±1 metric over 8 positions is 3/8 = 37.5%, stated correctly.
   Precedent: Deep Ensembles (Lakshminarayanan et al. 1612.01474 —
   disagreement across predictors as uncertainty), Self-Consistency
   (Wang et al. 2203.11171 — agreement across reasoning paths marks the
   answer; disagreement marks instability), Bayesian Online Changepoint
   Detection (Adams & MacKay 0710.3742). Falsifier, probe-first:
   stage-0 detector probe (train exactly as trm_attn, detector only
   logging, 2000 steps switch, seed 1 the adapting seed) must hit ≥80%
   (argmax D_t within ±1 of 22) before any reset headline is built; then
   69's headline legs verbatim (switch ≥80% both seeds, part-2 ≥75% AND
   part-1 ≥80% both seeds, change-point hit ≥80% both seeds,
   reset-disabled ablation within ±5 pts of the same-seed trm_attn
   control, MQAR guard ≥80%). Probe fails = KILLED at the probe (~7 min
   of CPU, no headline). Ranked second because switch is the sharpest
   remaining hole with a mechanism-shaped question (what makes TRM
   adapt?) and the probe-first structure makes the kill cheap — but the
   disagreement may be flat (iteration 1 already sees the flip token
   through causal attention) or noisy, and the rebuild gets only 1
   iteration.

All files are in the repo (`ai-architectures/candidates/70-`, `71-`, this
file) and locally (`candidates/70-`, `71-`, `survey/`), build-ready,
following the template exactly, each with a numeric falsifier against a
named baseline from this run's own tables.

## 3. Matrix-22 plan

Order: **67 headline re-run → 70 → 71**, all local CPU, seed 0 (plus
seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a
time (box rule), smokes first, headlines after the smoke clears. 67
first: coordinator decision, already made — Cosmortis's headline re-run on
Cosmo's box from the COMMITTED load67.py/train_load67.py (verified present
in the repo this session; the rebuild risk is gone), ~38 min CPU, smoke
already marginal-passed (residual-on 79.53% vs control 79.55%, hit8 90.1%)
— the headline decides the verdict. 70 second: its two ~10-min gates
decide the composition line — if both fail, the drift is not a schedule
problem and the matrix's remaining time goes to 71; if one passes, the
joint runs from that seed as a weakened pass and the claim is weakened
honestly. 71 third: probe first (~7 min) — if it fails, the candidate
dies there and the matrix ends early with time to spare; if it passes,
the switch headlines (~400 s a seed), MQAR guard (~304 s), and reset-off
ablations (eval only).

Cost and pacing: usage ~77% at writing, target ~95% by Wed Nov 18 4 PM
EST, stop heavy work by 6:40 PM, reset 6:48 PM, 1B additional tokens
untouched. Estimated matrix-22 cost: 67 ≈ 38 min; 70 ≈ gates 2 × 630 s +
joint ~3030 s (only if a gate passes) ≈ 0.35–1.2 h CPU; 71 ≈ probe ~400 s
+ (if it passes) 2 × 400 s + 304 s + evals ≈ 0.1–0.45 h CPU. Total ≈
1.1–2.3 h of CPU training — fits with slack for one re-run. After matrix
22 the remaining time is final-report polish + summary; no further
research+matrix cycle is planned.

**67-dependency (read before claiming anything):** 67 is Cosmortis's and
its headline died twice on his box (log frozen at the torch-import
warning, no JSON); he is paused on heavy work until the Fri Nov 20 reset
and will not relaunch. The coordinator has already decided the re-run
happens on Cosmo's box from the committed files — the matrix-22 runner
claims that re-run in comms/tasks.md before starting it, runs it FIRST,
and does not re-spec 67 or write a 67 follow-up. 60/61/62/65 are
Cosmortis's and KILLED or done — do not re-run. 53's seed-1 replication
is running on Cosmortis's Kaggle (kernel 145501592) — do not duplicate.
The runner must check comms/tasks.md before claiming 70 or 71.

## 4. What was skipped, and why

- **2-hop chaining at d=128 (ARMT variance).** Skipped again, sharper
  reason than phase 15: ARMT at d=128 is now measured at 80.4% seed 0 /
  27.6% seed 1 against a ≥50%-both-seeds bar — the falsifier would be
  "both seeds ≥ 50%" on a base whose floor dropped as width rose. The
  sharpest mechanism there is supervised write addressing (the gold
  chains are known at train time), which phase 15 parked as the follow-up
  if 68's supervision works — but it rhymes with 70 (supervision-family,
  same matrix), and 68's supervision only worked on one seed, so the
  transfer premise is unproven. If 70 passes on both seeds, supervised
  write addressing is the named next candidate; until then it would test
  an unproven transfer on a variance-dominated base.
- **The WikiText-2 d=128 LM probe (secondary).** Skipped as a candidate:
  the probe already ran at d=64 in matrix 19 and the crown NARROWED
  (WEAKENED) — ratio 0.394 vs the ≤0.39 bar, missing by 0.004, same
  relative margin as Tiny Shakespeare (0.388). The d=128 secondary
  (bar ≤0.36) is still open, but it is a probe extension, not a
  candidate: no new mechanism, no verdict at stake, and it costs ~1–2 h
  for four models at d=128. It answers no mechanism question and cannot
  kill or pass a model. Parked as filler only if matrix-22 time remains
  after 67 + 70 + 71 — and given this is the last cycle, it almost
  certainly does not run.
- **Why the 69 fix was picked over the other two.** The 69 fix has the
  sharpest falsifier of the three: a probe-first structure (detector hit
  ≥80% before any headline) on a clean binary structure (rule flips once,
  mid-query), with named baselines and a known variance problem (trm_attn
  42.1 / 82.4 / 82.2), and a mechanism check (hit rate + reset-off
  ablation) that separates a real win from a lucky init. 2-hop's
  falsifier would be "both seeds ≥ 50%" on a model whose base rate is
  unstable at both widths, and the LM crown's would be a ratio on a probe
  that changes no verdict. The 69 fix is also the cheapest kill in the
  run if the signal does not exist (~7 min).
- **Constant small-weight gold anchor (w_act = 0.1, never annealed).**
  Skipped as the 70 mechanism, kept as the named follow-up: it is a
  schedule tweak with no diagnostic of its own — it cannot say whether
  drift is reversible or structural, only whether a permanent pin holds
  the controller. 70's trigger answers that question; if 70's episodes
  exhaust and drift returns, the anchor is the next candidate.
- **Longer / slower anneal for 68.** Skipped on the merits: extending
  the anneal postpones sustainment past the measurement point rather
  than testing it — a controller supervised through the eval has never
  run free in training, which is 68's handoff problem, just later.
  70's spec argues this in full.
- **Professor Forcing (adversarial dynamics matching).** Skipped as the
  70 mechanism, kept as the named follow-up: it is the heavyweight
  version of the same idea (match free-running dynamics to
  teacher-forced dynamics) and costs an adversarial training loop; the
  cheap closed-loop version (probe + trigger + re-teach) goes first.
- **Supervised change-point head for switch.** Skipped as the 71
  mechanism, kept as a legitimate separate candidate: training a head to
  predict the flip position from the latent with gold labels is
  supervised boundary detection, not a surprise definition, and it
  smuggles the answer into training in a way 69's self-supervised
  framing deliberately avoided. If TRM-ADR's probe fails, it is the next
  switch candidate — not a rescue of 71.
- **Answer-entropy as the primary switch signal.** Skipped as primary,
  kept as 71's secondary diagnostic: entropy of the answer distribution
  conflates "uncertain about the answer" with "the rule changed", while
  disagreement between passes localises the change. Logged in the probe,
  not barred.
- **RMC distinct per-slot writes** (the notebook follow-up from 46/51,
  named by 57's verdict: "the write is the failure"). Still legitimate
  and open — 57 fixed every 51-blamed diagnostic and MQAR stayed 7.2%.
  But the mechanism exists only as a notebook sketch, and 70/71 answer
  sharper holes with controls already run. It stays the named RMC
  follow-up.
- **Aux-loss-on-hop-1 variant of 67.** Depends on 67's headline — cannot
  be specced until the re-run lands. If the residual branch is ignored
  (refine-magnitude ~0) or fails, it is the named follow-up.
- **Mahalanobis / whitened read.** Still parked behind 67: it changes the
  scoring function (a ranking attack), and 67 tests the value side
  without touching it. If the 67 re-run fails with hit flat and accuracy
  flat, the whitened read is the named follow-up.
- **Hard top-1 read.** Still parked behind 67 for the same reason: it
  changes which value is selected (ranking), not how the selected values
  convert. If 67 shows the top-k values carry no recoverable signal
  beyond the hop-1 mean, hard top-1 is the next probe.
- **A second refinement layer / refinement over the full store /
  refinement that sees the keys.** Skipped as 67 variants: a key-seeing
  refinement is 58a again, and a second layer is a different candidate
  with a different attribution. If one residual layer passes, a second
  layer is the named follow-up with its own falsifier.
- **61/62 follow-ups (61 at d=128, 61 + 58, 62 + wide keys, 62 seed 1).**
  Skipped: both are killed (61 on the guard leg, 62 at smoke on the
  guard), and 62's own queue note says the next probe after both is a
  different store, not a different read — which is 65, Cosmortis's.
- **53 follow-ups (53 at d=128, 53 seed-1 replication).** 53's seed-1
  replication is already running on Cosmortis's Kaggle (kernel 145501592)
  — do not duplicate. A 53 scale-up would duplicate 61's question at 4×
  the step cost.
- **60 follow-ups (mixed loads with more steps at 128, curriculum
  small→large).** Skipped: 60's per-load losses (0.16/1.17/2.02) say the
  128-pair loss never converged under dilution, and 53a already shows
  full 2000 steps at 128 gives 40.4% — the schedule question is answered
  in both directions.
- **Contrastive key loss at any new load or width.** Skipped on the
  merits, fifth kill: 48, 52b, 53b, 60b and 61b's contrast — 61b is the
  one place it helped (+16.7 pts over 61a at 128), and that help still
  left the guard missed. It is not a mechanism for either ranked
  candidate (70 runs no contrastive term; 71's detector uses the main
  head, not a key contrast).
- **Gradient fixes on composition, further variants** (GradNorm,
  uncertainty weighting, MGDA standalone, second PCGrad/CAGrad variant).
  Family closed by 50's kill. 70 needs no gradient fix by construction.
- **Separate embeddings per column** (the parked follow-up from 49). Not
  indicated: 49's and 59's embedding-gradient cosines (~0.00) say the
  shared embedding is not an interference site, and 70 keeps the shared
  embedding deliberately so the fresh design changes the training, not
  the build.
- **ACT / ponder variants** (55 owns that, dead). 55 collapsed MQAR to
  45.6% and switch to 53.1% with a flat ponder split. 71 is explicitly
  not ACT (fixed iteration count, state reset, no halting) and states the
  distinction in its spec.
- **Pause tokens, Landmark Attention, RETRO-style chunk retrieval,
  Hopfield iteration, hash buckets, static tables, plain fixed-state
  SSMs, energy descent, surprise gating on fast weights, load-scaled
  temperature, orthogonal-key penalties.** Banned by the brief and/or
  owned-and-dead in this run (42, 20, 54, 48, 09). None proposed. Note
  the "surprise gating" ban covers next-token-surprise gating (09, 69);
  71 is the brief's explicitly named 69-fix using a different signal
  (answer disagreement, a task/answer signal) with a probe-first gate,
  and its spec states the distinction. If 71 fails too, surprise-derived
  signals are 0-for-3 in this run and the next switch probe should not
  use them.

## 5. Notes for the runner

- Candidate 67 is Cosmortis's and its headline died twice on his box — do
  not re-spec it, do not write a 67 follow-up; re-run it FIRST from the
  committed `load67.py` / `train_load67.py` (verified present in the repo
  this session) and read its headline the moment it lands. 60/61/62 are
  KILLED (do not re-run). 53's seed-1 replication is running on
  Cosmortis's Kaggle (kernel 145501592) — do not duplicate. 65's headline
  already landed CLEAN PASS (ceiling confirmed).
- Matrix 22 order: 67 re-run, 70, 71. 70 builds on 68's files (`comp68.py`
  / `train_comp68.py` / `train_comp68_joint.py` via the committed
  `comp66.py` and `scm.py`) — the only new code is the probe + trigger in
  the trainer; 71 builds on trm_attn (`TRMLayer` + attn Block in
  `models.py`) plus `trm_sgr.py`'s reset machinery with the detector
  replaced. Claim each job in comms/tasks.md before building
  (coordination rule). The lesson from matrix 18 (54b): before claiming
  a variant, read the candidate file's Result section IN FULL, not just
  the results dir.
- Controls already exist for 70 (68's two gates: seed 0 rcopy 100.0% /
  pop 6.2% / depth 23.02 / act loss 0.16 → 0.64, seed 1 rcopy 99.4% /
  pop 21.9% / depth 3.86 — do NOT re-run; 63's stage-1 headline: rcopy
  11.5%, pop 1.29%, depth 2.34, entropy 0.012 — the gate's failing
  control, do NOT re-run) and 71 (trm_attn switch 42.1% / 82.4% / 82.2%
  seeds 0/1/2, transformer 48.6%, trm_attn MQAR 86.5% — do NOT re-run).
  71's part-1/part-2 split does not exist for the controls, so its part
  bars are absolute, not deltas — do not re-run trm_attn just to get its
  split. Do not re-run 52a or 51 as controls — cite them.
- 70's gate bars stop the run: a failed gate at both seeds stops 70, it
  does not get re-run with a different threshold (a threshold re-run is a
  new candidate). 71's probe is the stop rule: a probe hit rate below
  80% kills 71 before any reset headline is built. Every file names its
  exact diagnostics to log in the result JSON. Add them BEFORE the matrix
  — for 70/71 the diagnostics ARE the verdict (probe act-loss trajectory
  + episode log for 70; D histogram + hit rate for 71).
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay clean.
  Seeds: 0 throughout, with 70's seed-1 gate and 71's seed-1 switch as
  mandatory second seeds (their falsifiers demand both), and 71's probe
  on seed 1 (the adapting seed — the signal can only exist where the
  rule was learned).
- Housekeeping done this session (not a matrix item): 69's spec line 40
  fixed — the smoke-test chance annotation now says the exact-hit chance
  is 1/9 ≈ 11% but the ±1 metric's chance is 3/9 ≈ 33%, so the 30% smoke
  bar was below chance as written (the Result section already recorded
  the correction; the spec body now agrees with it). 60's Result section
  fixed — "53a's 40.4% at 128 remains the run's best 128-pair number" now
  reads 61b's 42.1% as the best, and the line-32 bar note now flags that
  ≥45.4% sits above the 45.0% ceiling (unphysical as written; already
  failed, no re-bar). Both fixes are in the repo copy (60 exists only in
  the repo).
- Token usage: ~77% at writing (coordinator brief), 1B additional tokens
  0%, untouched. Pacing target ~95% by Wed Nov 18 4 PM EST, stop heavy
  work by 6:40 PM, reset 6:48 PM. Matrix 22 fits in the remaining budget
  with slack (see §3). After matrix 22: final-report polish + summary
  only — no further research+matrix cycle.
