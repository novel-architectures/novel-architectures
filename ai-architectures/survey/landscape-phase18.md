# Non-transformer landscape — phase-18 update, Nov 17, 2026

What is new since `landscape-phase17.md`. Research only — no training run in
this phase. Sources actually read via the arXiv/OpenAlex helpers this session:
William et al. 2026, Anchor, arXiv:2611.04327 (abstract); Ryan et al. 2026,
Microfitting, arXiv:2611.20258 (abstract); Wu et al. 2026, TTT-Consolidate,
arXiv:2611.02104 (abstract); Guo et al. 2026, DeltaFlow, arXiv:2608.01240
(abstract); Wortsman et al. 2022, Model Soups, arXiv:2203.05482 (OpenAlex,
1,957 citations); Izmailov et al. 2018, SWA, arXiv:1803.05407 (OpenAlex,
2,118 citations); Xu et al. 2015, Show Attend and Tell, arXiv:1502.03044
(OpenAlex, 10,554 citations); Ramsauer et al. 2020, Hopfield Networks is All
You Need, arXiv:2008.02217 (OpenAlex, 880 citations); Huang et al. 2018,
Decorrelated Batch Normalization (OpenAlex, 256 citations); Huang et al.
2019, Iterative Normalization (OpenAlex, 218 citations). Papers read in
earlier phases and cited again here are flagged as such. Nothing here is a
claim about a run in this workspace.

Context: matrix 23 belongs to Cosmortis (72 anti-diagonal reversal attention
+ 73 rule-gated answer transform, conditional on 71 failing — 71 has now
failed at the probe, so 73 is live). This phase specs the candidates for the
matrices AFTER 23: 74–78 below. Usage ~87% at writing (coordinator brief;
not independently verified here), target ~95% by Wed Nov 18 4 PM EST, stop
heavy work 6:40 PM, reset 6:48 PM. Thomas has officially opened the 1B
additional tokens for full burn — token budget is no longer the binding
constraint; wall-clock time to the reset is. That matters for the plan in
§3: the post-23 matrices may not fit before the reset, and these specs are
written to survive it (all CPU-decidable, no Kaggle dependency).

## 0. Numbering — 74–78 verified free

The local list (`candidates/`) ends at 73. 74–78 are the next free numbers,
verified before writing. 60/61/62/65 are Cosmortis's — do not duplicate them,
do not write their follow-ups. 72/73 are Cosmortis's matrix-23 claims — not
re-specced here. Candidates 01–71 were skimmed by title this session; the
dead ideas not re-proposed are listed in §4.

## 1. Where the run stands, and what changed since phase 17

- **67 KILLED** (matrix 22): residual value-refinement buys +5.26 pts at 64
  pairs and +3.05 at 128, but MQAR lands 88.85% vs the 90.27% bar and the
  8-pair guard sags to 88.85%. Refinement helps the read at high load and
  dilutes the stem slightly at low load. Consequence that matters for this
  phase: **64's parked follow-ups are now unparked.** 64's file names them
  explicitly — "the Mahalanobis/whitened read and the hard top-1 read …
  stay parked behind 64; if 64 fails with accuracy ≈ control and hit flat,
  the whitened read is the next probe" — and 64 failed exactly that way,
  and 67 (the second refinement shot) failed the same way. The read-side
  follow-ups are therefore live, and they are candidates 74 and 75 here.
  The refinement family itself (58/64/67) is now closed: three shots, all
  killed on the same shape (conversion gain < guard cost). No fourth
  refinement variant is proposed.
- **70 WEAKENED PASS** (matrix 22): the trigger fixes shallow drift (joint
  probe 0.325 → 0.134 after one episode) but not a settled wrong basin
  (seed-0 probe rose 0.164 → 0.736 through two full-supervision episodes,
  pop 3.9%, depth 26.9). Drift at this scale is structural once the
  controller has committed; a schedule — even a closed-loop one — does not
  un-commit it. Named follow-ups stand: constant small anchor, then
  Professor Forcing. This phase adds a THIRD follow-up in the same slot,
  candidate 76 (weight averaging), because it attacks the same finding from
  the opposite side: not more supervision, but averaging over the trajectory
  so the evaluated weights never sit in the sharp late-training basin.
- **71 KILLED at the probe** (matrix 22): disagreement is a region detector,
  not a point detector (mean D 0.124–0.140 pre-flip, 0.543–0.554 flat across
  all four post-flip positions; hit rate 51.88% vs the 80% bar), and
  reset-on hurts (75.92% vs 82.42% reset-off). Consequence: 73 is live for
  matrix 23 (its conditional is met), and no further reset/detection
  candidate is proposed here — the detection route is dead twice over
  (69 surprise, 71 disagreement), and 73 is the last switch shot in flight.
- **Kaggle track landed** (final-report §29): WikiText-2 d=128 probe — the LM
  crown holds and strengthens (trm_ttt/transformer ratio 0.323 valid, bars
  ≤0.39 brief / ≤0.36 spec). 68-joint d=128 — passes 59's falsifier
  (rcopy 99.98%, MQAR 91.9%, parity 100%, sweep 62.3% at 64); the
  width-beats-d=64 clause is provisional (+2.7 pts MQAR, inside the 5-pt
  close-call band, cross-device). **Re-bar:** the best-composition-model
  reference is now the d=128 joint MQAR 91.9% (provisional), not the d=64
  89.2%. The falsifier bars in the candidates below are absolute (they do
  not move), but any "claim the composition lead" comparison uses 91.9%
  and must flag the cross-device provisional status.
- **The 128-pair wall is a data problem, confirmed twice over:** key-collision
  ceiling 45.0% at 128 pairs; candidate 65's distinct-key MQAR passes
  cleanly (99.8% at every load). The best 128-pair number on the colliding
  task is 61b's 42.1% — i.e. the field is within 3 pts of the ceiling. Any
  candidate whose whole claim is "beat 42.1% at 128" is therefore hunting
  in a 3-point corridor. Candidates 74/75/77 are written against that
  corridor honestly: their headline bars require beating 42.1% AND
  narrowing the hit−accuracy gap, so a win means a real conversion gain,
  not ceiling noise. A candidate that lands 43–45% at 128 with the gap
  un-narrowed has hit the ceiling, not broken the wall — the verdict rules
  say so.

## 2. The ranked shortlist (phase-18 research)

1. **76 — SWA / EMA stack gate (weight averaging over the training
   trajectory, evaluated on the seed-0 gate).** The cheapest test in this
   phase (~650 s per seed, one gate run each) aimed at the run's #1 open
   problem: the 68/70 stack is init-dependent because the controller
   commits to a wrong basin late in training and no schedule un-commits
   it. Weight averaging attacks exactly that — the evaluated weights are
   an average over the trajectory, including pre-drift states, instead of
   the final sharp point. Precedent: Izmailov et al. 2018, SWA,
   arXiv:1803.05407 — "averaging weights leads to wider optima and better
   generalization" (2,118 citations); Wortsman et al. 2022, Model Soups,
   arXiv:2203.05482 — averaging fine-tuned weights improves accuracy with
   no inference cost (1,957 citations). Falsifier: the 68/70 gate bars on
   seed 0 with EMA weights (rcopy ≥ 90%, pop ≥ 10%, depth ≥ 2.0, probe
   act loss ≤ 0.30), where raw seed 0 failed pop 3.9%/6.2% and probe
   0.736 — plus a seed-1 guard (EMA must not break the passing seed).
   Ranked first because it is the only candidate in this phase that can
   close the init-fragility line in a single ~20-minute run, it needs no
   new mechanism (an EMA accumulator on the existing 68 trainer), and its
   failure is informative in a way a schedule tweak is not: if averaging
   over the trajectory does not rescue seed 0, the wrong basin is entered
   early, not late, and the anchor/Professor-Forcing follow-ups inherit a
   sharper diagnosis (when the basin is entered) than 70 gave them.
2. **75 — Hard top-1 read (straight-through argmax read on 52's load-trained
   read).** 64's diagnosis is that the read's failure is the MIXTURE: hop 1
   returns a weighted mean of eight values and the answer head cannot
   unmix it. 64 tried to unmix with a refinement and paid the guard; 67
   tried again and paid the guard again. The direct attack is to stop
   mixing: the read emits the single argmax value, trained with a
   straight-through estimator (forward hard, backward soft). Precedent:
   Xu et al. 2015, Show Attend and Tell, arXiv:1502.03044 — hard attention
   as the alternative to soft attention, trained by REINFORCE (10,554
   citations); the straight-through estimator is the modern drop-in for
   the same hard selection. Falsifier: 64's bars (MQAR ≥ 90.35%, sweep ≥
   61.5% at 64, accuracy128 ≥ 42.1%) plus the conversion diagnostic (hit
   flat, accuracy up ≥ 5 pts at 128, gap narrowed ≥ 5 pts). Ranked second
   because it is 64's other named follow-up, it changes one line of the
   read (mean → argmax + straight-through), and its failure mode is
   cleanly separable from 64/67's: if the hard read scores ≈ the soft
   control, the mixture was never the problem — the ranking itself caps
   the answer, and the read line is closed for real.
3. **74 — Whitened / Mahalanobis read (store-conditioned key whitening
   before scoring).** 64's named next probe, in the exact words of its
   file. The read scores keys by dot product in a space whose directions
   have wildly unequal variance (key covariance is uncontrolled), so a few
   high-variance directions dominate the ranking and the margin at 128
   pairs collapses (+0.073 for 53a). Whiten the store keys by their own
   covariance at read time — score by Mahalanobis distance in the store's
   geometry — so every direction counts equally. Precedent: Huang et al.
   2018, Decorrelated Batch Normalization (256 citations) and Huang et al.
   2019, Iterative Normalization (218 citations) — whitening as a learned
   decorrelation of representations; Ramsauer et al. 2020, Hopfield
   Networks is All You Need, arXiv:2008.02217 (880 citations) — the
   Hopfield energy whose landscape the whitening reshapes (52's read is a
   sparse Hopfield read). Falsifier: 64's bars plus the whitening
   diagnostic (key-covariance condition number must fall at read time;
   hit128 must not fall — if it does, the whitening re-ranked, 58a's
   failure). Ranked third because it is the named probe and the mechanism
   is a one-module change, but below 75: whitening reshapes the ranking,
   and every ranking-side attack so far (54 orthogonal keys, 56 wider
   keys, 48/52b/53b contrastive) has been decoration or worse — the base
   rate for key-geometry fixes is poor, and the file says so.
4. **77 — Transductive store adaptation (test-time gradient steps on the
   store pairs before answering).** The newest idea in this phase, from
   papers published this month. No candidate in the run has ever adapted
   at test time on the context itself: TTT updates fast weights during
   the sequence, but always on the generic next-token loss and always as
   part of training. This candidate freezes the trained model and, at
   eval, runs K small gradient steps on a low-rank adapter using ONLY the
   current row's store pairs (key→value association loss) before the
   query is answered — the store becomes training data for its own row.
   Precedent: Ryan et al. 2026, Microfitting, arXiv:2611.20258 — a small
   adapter trained per document and cached, 38.2% relative improvement
   over the base model on open-book enterprise Q&A (DeepSeek V4 Flash);
   Wu et al. 2026, TTT-Consolidate, arXiv:2611.02104 — test-time training
   on reasoning trajectories as adaptation data, up to +20 points over
   the best aggregation baselines. Both are toy-task headlines in the
   honest sense (enterprise Q&A / math benchmarks, not MQAR), stated as
   such in the spec. Falsifier: on 52a's frozen read, K=3 steps must lift
   accuracy128 from ~34.3% to ≥ 42.1% while MQAR stays ≥ 90.35%, with a
   K=0 ablation reproducing the control — if K=3 ≈ K=0, the adaptation is
   decoration. Ranked fourth because the literature is the freshest and
   the angle is genuinely new for this run, but the per-row adaptation
   loop is the most complex build in this phase and the toy-scale transfer
   of a per-document adapter idea is the least certain.
5. **78 — Anchor shared TTT state (one fast-weight matrix written once,
   read by every layer through learned read maps).** A direct transplant
   of the strongest TTT paper found this session. William et al. 2026,
   Anchor, arXiv:2611.04327: retrieval is sparse across depth, concentrated
   in a few anchor layers; TTT memory placed only at the anchor layers,
   with a cross-layer recurrent state written once and read by many layers
   through learned read maps, delivers 2.3–3.1× higher recall and 6.7–8.9
   points higher MMLU than LoLCATs with a 10× smaller recurrent state,
   retaining 91–95% of the teacher's MMLU (Llama-3.1-8B, Mistral-7B).
   Toy translation: a trm_ttt variant with ONE shared fast-weight matrix
   instead of per-layer TTT states. Falsifier: match trm_ttt on both poles
   (MQAR ≥ 69.5%, char-LM ppl ≤ 3.86) with ≤ 80% of its parameters. Ranked
   last because the paper's numbers are at 7–8B scale with a teacher
   (both flagged as toy-task caveats in the honest sense — large-scale LM,
   not MQAR), and the toy translation is the loosest in this phase: at
   d=64 with 2 layers, "cross-layer sharing" has only one boundary to
   cross, so the mechanism may have nothing to bite on. It is the
   highest-upside, lowest-certainty candidate; it runs last.

All files are in the repo (`ai-architectures/candidates/74-` … `78-`, this
file) and locally (`candidates/74-` … `78-`, `survey/`), build-ready,
following the template exactly, each with a numeric falsifier against a
named baseline from this run's own tables.

## 3. Plan for the matrices after 23

Order: **76 → 75 → 74 → 77 → 78**, all local CPU, AdamW lr 2e-3, one
training at a time (box rule), smokes first, headlines after the smoke
clears. The order is cost-first: 76 is two ~650 s gate runs; 75/74 are
single ~35–70 min MQAR headlines on the 52/53 trainer; 77 needs the
per-row adaptation loop built before its headline; 78 is the trm_ttt
variant and runs last. Claim each job in comms/tasks.md before building
(coordination rule). Matrix 23 (Cosmortis) owns 72/73 — do not touch them;
these five are for matrix 24 onward.

Cost and pacing: usage ~87% at writing, target ~95% by Wed Nov 18 4 PM
EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B additional tokens opened
for full burn. Estimated cost: 76 ≈ 2 × ~650 s ≈ 0.4 h CPU; 75 ≈ 1–1.2 h;
74 ≈ 1–1.2 h; 77 ≈ 0.5 h build + 1–1.5 h headline; 78 ≈ 1–1.5 h. Total
≈ 4–6 h CPU — this does NOT all fit before the Wed 6:48 PM reset
alongside matrix 23. The specs are written to survive the reset: run 76
first (it is the only one that can close a line before the reset), then
take the rest in order after the reset. Do not rush 77/78 into the
pre-reset window by cutting their smokes.

**Re-barring (read before claiming anything):** the 68-joint d=128 numbers
(rcopy 99.98%, MQAR 91.9%, sweep 62.3% at 64) are the new composition
reference, provisional on the cross-device close call. No candidate below
has a composition falsifier, so no bar moves — but any "best composition
model" comparison uses 91.9%, flagged provisional. The LM crown reference
is the WikiText-2 d=128 ratio 0.323 (trm_ttt/transformer); 78's LM bar
stays calibrated to Tiny Shakespeare (trm_ttt 3.86 ppl at d=64) because
78 runs at d=64 — do not re-bar it to the WT2 ratio.

**Dependencies:** none of 74–78 depends on matrix 23's outcome. 76 depends
only on the 68 trainer and its checkpoints existing (68 seed-1 checkpoint
is saved locally; the seed-0 gate needs re-running with the EMA
accumulator — the spec does not require the original seed-0 checkpoint).
75/74 depend only on the 52/53 trainer (`load48.py`/`train_load64.py`
lineage). 77 builds on 52a's frozen read. 78 builds on trm_ttt
(`models.py` TTT + TRM). 60/61/62/65 are Cosmortis's — do not re-run.

## 4. What was skipped, and why

- **Bidirectional / non-causal read over the store.** Skipped on a NEW
  finding, not on taste: in every task here the query comes AFTER the
  store (MQAR queries follow the pairs; copy outputs follow the input;
  switch queries follow the store), so causal attention already sees the
  whole store. A bidirectional mask over the store region changes nothing
  the query can attend to — it is vacuous at this task layout, not a
  mechanism. The arXiv search for it returned DeltaFlow
  (arXiv:2608.01240, bidirectional GDN for diffusion-LM denoising,
  perplexity 24.218 → 21.228 on OpenWebText) — a real paper, but for
  iterative denoising where every position is generated jointly, which is
  not this harness. If a future task ever puts the query BEFORE the store,
  this becomes a candidate; until then it is a no-op.
- **Cross-seed model soup (average the seed-0 and seed-1 gate
  checkpoints).** Kept as 76's NAMED follow-up, not a candidate: the
  seed-0 gate checkpoint was not saved (only seed 1's
  `checkpoints/comp68-gate-seed1.pt` is on disk), so a soup cannot be
  built without re-running the seed-0 gate with checkpointing, and the
  within-run EMA (76) answers the sharper question first (when the basin
  is entered). If 76 passes, the soup is the obvious next test of whether
  the fix is trajectory-averaging or basin-averaging; if 76 fails, the
  soup tests whether two basins average better than one trajectory.
- **Distillation from the passing seed to the failing seed (seed-1 gate
  teaches seed-0's controller).** Skipped as a candidate, kept as a
  follow-up behind 76: it is 70's supervision delivered as a teacher
  instead of a schedule, and 70 already showed that supervision does not
  un-commit a settled basin (probe rose through two episodes). A teacher
  that the student can ignore is the same failure with a different loss.
  It becomes live only if 76 shows the basin is entered LATE (EMA
  rescues seed 0) — then a teacher applied early could plausibly hold the
  controller out of the basin.
- **Constant small-weight gold anchor (w_act = 0.1, never annealed).**
  Still 70's named follow-up, not a phase-18 candidate — unchanged from
  phase 17. Its fate is decided by 70's episode log (episodes exhaust and
  drift returns on seed 0), and 76 now tests the same slot by a different
  device. If 76 fails, the anchor is next in the stack-stability queue.
- **Professor Forcing (adversarial dynamics matching).** Still the
  heavyweight follow-up if episodic re-teaching (70) fails — unchanged
  from phase 16/17. 76 is cheaper and goes first.
- **A second refinement layer / refinement over the full store /
  refinement that sees the keys (67 variants).** Closed with the
  refinement family: 58/64/67 are three kills on the same shape
  (conversion gain < guard cost). A fourth refinement variant is not a
  new idea, it is a refusal to read the verdicts.
- **64's residual-hop-1 variant (aux loss on the hop-1 read to preserve
  the key-training signal).** 64's named follow-up, not a phase-18
  candidate: it is a rescue of the refinement family, and the family is
  closed by 67's kill. If 75 (hard read) passes, the aux-loss question
  returns in a different form — whether the hard read still trains the
  keys — and 75's spec carries that diagnostic instead.
- **Contrastive key loss at any new load or width.** Still skipped on the
  merits, fifth kill (48, 52b, 53b, 60b, 61b's contrast). It is not a
  mechanism for any ranked candidate (74 whitens keys geometrically, it
  does not contrast them; 75/77/78 do not touch key losses).
- **Gradient fixes on composition, further variants.** Family closed by
  50's kill. None of 74–78 needs one by construction.
- **RMC variants, further per-slot writes.** Dead ×3 (46, 51, 57's
  verdict: "the write is the failure"). None proposed.
- **2-hop chaining at d=128 (ARMT variance).** Still skipped (phase 17
  §1 finding 2): seed-1 d=128 train loss 2.34 means the run never learned
  the task, so a "both seeds ≥ 50%" falsifier tests convergence luck.
  Unchanged.
- **Parity+LM joint (40's counter + trm_ttt's LM trunk).** Still skipped
  (phase 17): 59 already proved columns coexist; it answers no mechanism
  question. Unchanged.
- **Supervised change-point head for switch.** Still skipped (phase 17
  §1 finding 1): the flip position is FIXED at index 21, so the probe
  would pass trivially. Unchanged — and 71's kill now adds that even a
  real disagreement signal is a region detector, not a point detector.
- **Surprise gating on fast weights, load-scaled temperature,
  orthogonal-key penalties, ACT / ponder variants, pause tokens,
  Landmark Attention, RETRO-style chunk retrieval, Hopfield iteration,
  hash buckets, static tables, plain fixed-state SSMs, energy descent,
  second hop, train-at-load variants, wider keys, mixed loads.** Banned
  by the brief and/or owned-and-dead in this run (42, 20, 54, 48, 09, 55).
  None proposed. Note the "surprise gating" ban covers next-token-surprise
  gating (09, 69); none of 74–78 uses a surprise signal. 77's inner loss
  is key→value association error on the store, not next-token surprise.
- **Sleep consolidation / Library of Layers / MoR / HRM / ATLAS v2 /
  GDN-2 / log-linear GDN / MemReasoner / ARMT / DNC / PKM / NSA / CRAM.**
  Surveyed and killed or owned in earlier phases (candidates 15, 16, 17,
  20, 22–30). None re-proposed. NSA remains UNTESTED on its shape bug —
  that is a fix, not a research candidate, and it is not claimed here.

## 5. Notes for the runner

- Controls already exist for 74/75/77 (58's control headline: MQAR 90.9%,
  sweep 92.4/90.9/86.2/71.4/61.7/34.3%, hit128 62.7%, margin128 +0.219;
  52a: MQAR 90.35%, sweep 61.5% at 64; 61b: 42.1% at 128 — do NOT re-run)
  and for 76 (68 gate seed 0: rcopy 100.0%, pop 6.2%, depth 23.02, act
  loss 0.16 → 0.64; seed 1: rcopy 99.4%, pop 21.9%, depth 3.86 — do NOT
  re-run; 70 gate seed 0: pop 3.9%, depth 26.9, probe 0.736 — do NOT
  re-run) and for 78 (trm_ttt: MQAR 69.5%, char-LM 3.86 ppl, ~100k;
  transformer char-LM 9.96 ppl — do NOT re-run). Do not re-run 52a or 51
  as controls — cite them.
- Every candidate names its exact diagnostics to log in the result JSON.
  Add them BEFORE the matrix — for 74/75 the diagnostics ARE the verdict
  (hit vs accuracy at 128, gap, covariance condition number / hard-agreement
  rate); for 76 the EMA-vs-raw gold split is the verdict; for 77 the K=0
  ablation is the verdict; for 78 the per-layer read-map norms are the
  verdict.
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay clean.
  Seeds: 0 throughout, with second seeds where the falsifier demands them
  (76 needs both gate seeds; 74/75/77 run seed 0, seed 1 only if seed 0
  passes — the falsifiers say so).
- Token usage: ~87% at writing (coordinator brief), 1B additional tokens
  opened for full burn Nov 17 ~20:39 EST. Pacing target ~95% by Wed Nov 18
  4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM. Matrix 24 fits
  only 76 before the reset; the rest survive it.
