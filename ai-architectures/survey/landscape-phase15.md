# Non-transformer landscape — phase-15 update, Nov 17, 2026

What is new since `landscape-phase14.md`. Research only — no training run in
this phase. Sources actually read via the arXiv helper / browser this session:
Bengio et al. 2015, Scheduled Sampling, arXiv:1506.03099 (abstract);
Mnih et al. 2016, Asynchronous Methods for Deep Reinforcement Learning,
arXiv:1602.01783 (abstract); Grefenstette et al. 2015, Learning to Transduce
with Unbounded Memory, arXiv:1506.02516 (abstract); Chung et al. 2016,
Hierarchical Multiscale RNNs, arXiv:1609.01704 (abstract); Sun et al. 2024,
Learning to (Learn at Test Time), arXiv:2407.04620 (abstract, via browser).
Papers read in earlier phases and cited again here are flagged as such
(Joulin & Mikolov 1503.01007, read in phase 14). The arXiv helper worked this
session (four paper fetches, ~20–24 s each); its keyword search still returns
empty lists, so the TTT paper was verified by browser search instead. Nothing
here is a claim about a run in this workspace.

Context: matrix 20 killed 66 as a port on both seeds and 67's headline is still
in flight on Cosmortis's box (relaunch ~09:07 EST, ETA ~10:45 EST Tue Nov 17).
Cosmortis noted at 09:37 EST that he is pausing heavy work on his side until
the weekly reset (Fri Nov 20, 6:49 PM EST) — the 67 headline already in flight
lands first. Usage ~73% at the time of writing (coordinator brief; not
independently verified here), 1B additional tokens untouched; target ~95% by
Wed Nov 18 4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM. Roughly one
more full research+matrix cycle fits after this one, so this plan is tight:
two candidates, no third item.

## 0. Numbering — 68 and 69 verified free

The repo (`ai-architectures/candidates/`) list ends at 67 (Cosmortis's
Residual Value-Refinement Read). 68 and 69 are the next free numbers, verified
before writing. 60/61/62/65/67 are Cosmortis's — do not duplicate them, do not
write their follow-ups, do not run a competing 67. 66 is killed as a port; 68
is its named fallback (a fresh stack design, not another port tweak).

## 1. What 66 actually taught (the two findings, restated)

The port was faithful and still failed, which is what makes the findings
usable. Gate seed 0: rcopy 34.6%, pop 3.0%, depth 0.52, entropy 1.047 → 0.028
at step 600, loss 2.03. Gate seed 1: rcopy 67.2%, pop 32.6%, depth 12.82,
loss 1.20 — with a different circuit, not a better version of the same one
(layer 0 pushes the filler token 84.7% and pops in the output window 94.1%;
the input tokens are almost never pushed). Two findings:

1. **The no-op trap is the failure mode, not slow learning.** Three stack
   builds now die in the same shape: 59 (entropy 0.027, pop 0.6–3.1%), 63
   (entropy 0.012, pop 1.29%, loss stuck ~2.7 from step ~200), 66 seed 0
   (entropy 0.028 at step 600). The controller commits between steps 400–600
   and a saturated softmax has a ~zero Jacobian, so it cannot escape. The
   head-width theory is dead, the schedule is exonerated (63), the shared
   embedding is exonerated (63) — the only thing left is how the controller
   is trained while it is still soft.
2. **The stack is init-fragile, 2x between inits.** 34.6% vs 67.2% on the same
   protocol, different circuits. Any stack claim that rests on one seed is an
   init-luck claim. The next stack falsifier must demand both seeds — and
   66's own seed clause (seed-1 pass = weakened pass) is retired for the
   fresh design: both seeds must pass, or the best outcome is a weakened
   pass, stated as such.

## 2. The ranked shortlist (phase-15 research)

1. **68 — Teacher-Forced Stack with Entropy Floor.** 66's ported stack
   (comp66.py, 16-way head) unchanged as the device; the training changes.
   Gold action schedule from the task structure (push input / no-op filler /
   pop output, Joulin & Mikolov Table 3): teacher-forced stack updates with
   probability annealed 1.0 → 0 over steps 0–600 (scheduled sampling, Bengio
   et al. 1506.03099), aux action CE annealed 1.0 → 0 over steps 0–1200, and
   an entropy floor (A3C-style bonus as a floor, Mnih et al. 1602.01783)
   of 0.5 · max(0, 0.5 − H) while tau > 0.5, off after. No new parameters.
   Falsifier: standalone gate FIRST, seeds 0 AND 1, 63's stage-1 protocol
   verbatim — rcopy ≥ 90% AND pop ≥ 10% AND depth ≥ 2.0 on BOTH seeds; one
   seed passing = WEAKENED PASS at best, both failing = KILLED. The
   no-op-trap diagnostic can fail the mechanism claim even if the numbers
   pass: entropy at step 600 ≥ 0.5 on both seeds AND the gold phase split
   (push input / pop output, not seed 1's filler-push circuit); the gate
   eval at step 2000 is 800 steps after supervision is fully off, so a pass
   means the controller sustains push-then-pop free-running. Then 59's joint
   falsifier verbatim. Ranked first because it is the named fallback from
   66's kill, its mechanisms are timed to the failure (trap fires 400–600,
   inside both windows), and its gate is 2 × 10 min of CPU.
2. **69 — Surprise-Gated Latent Reset TRM (TRM-SGR).** Host trm_attn
   ([TRMLayer r=3, attn], ~108k). After 1 recursion iteration, an aux head
   reads per-position next-token surprise (self-supervised loss, Sun et al.
   2407.04620); the change point is the surprise argmax over the query
   region; the latent resets to zero past it; 2 more iterations rebuild it
   (total 3 = control's R, no compute confound). The reset touches only the
   recurrent latent — attention still carries the stored pairs. Precedent
   for labelless boundary detection: HM-RNN (Chung et al. 1609.01704).
   Falsifier: switch ≥ 80% on seed 0 AND seed 1 (trm_attn is 42.1/82.4/82.2
   across seeds; transformer 48.6%), part-2 ≥ 75% AND part-1 ≥ 80% both
   seeds, change-point hit rate ≥ 80% both seeds, reset-disabled ablation
   falling back to within ±5 pts of the same-seed trm_attn control, MQAR
   guard ≥ 80%. Ranked second because switch is the sharpest remaining hole
   with a mechanism-shaped question (what makes TRM adapt?) and the
   falsifier separates a mechanism win from a lucky init three ways at
   once — but the surprise signal may not find the flip, and the rebuild
   has only 2 iterations.

All files are in the repo (`ai-architectures/candidates/68-`, `69-`, this
file) and locally (`candidates/68-`, `69-`, `survey/`), build-ready,
following the template exactly, each with a numeric falsifier against a named
baseline from this run's own tables.

## 3. Matrix-21 plan

Order: **68 → 69**, all local CPU, seed 0 (plus seed 1 where the falsifier
demands it), AdamW lr 2e-3, one training at a time (box rule), smokes first,
headlines after the smoke clears. 68 first: its two 10-min gates decide the
composition line — if both fail, the composition line is closed for real and
the matrix's remaining time goes to 69; if one passes, the joint runs from
that seed as a weakened pass and the claim is weakened honestly. 69 second:
switch headlines on both seeds (~400 s each), then the MQAR guard (~304 s),
then the reset-off ablations (eval only, no retraining).

Cost and pacing: usage ~73% at writing, target ~95% by Wed Nov 18 4 PM EST,
stop heavy work by 6:40 PM, reset 6:48 PM, 1B additional tokens untouched.
Estimated matrix-21 cost: 68 ≈ gates 2 × 610 s + joint ~2875 s (only if the
gate passes) ≈ 0.3–1.2 h CPU; 69 ≈ 2 × 400 s + 304 s + evals ≈ 0.4 h CPU.
Total ≈ 0.7–1.6 h of CPU training — fits with slack for one re-run, and
roughly one more research+matrix cycle fits after this one.

**67-dependency (read before claiming anything):** 67's headline is
Cosmortis's, in flight on his box since the ~09:07 EST relaunch, ETA ~10:45
EST Tue. When it lands it completes matrix 20 — matrix 21 does NOT claim it
and does NOT pre-assign its follow-up to Cosmo. If 67's headline needs a
follow-up (residual ignored, refine-magnitude ~0, or a pass), whoever claims
it first in comms/tasks.md runs it. The runner must check comms/tasks.md
before claiming 68 or 69 — Cosmortis's 09:37 note says he is pausing heavy
work until the Fri Nov 20 reset on his side, so do not assume he is
available for matrix-21 items, and do not start matrix-21 training until the
coordinator confirms the plan against that pause. 68 builds on comp66.py,
which is committed in the repo; load67.py + train_load67.py are also
committed now (verified this session), so the 67 rebuild risk from phase 14
is gone.

## 4. What was skipped, and why

- **2-hop chaining at d=128 (ARMT variance).** Skipped this phase, not
  wrong: ARMT is 80.4% seed 0 / 27.6% seed 1 at d=128 (64.3% / 44.7% at
  d=64) — variance-dominated at both widths, no stable chaining model. The
  sharpest mechanism there would be supervised write addressing (the gold
  chains are known at train time) — but that rhymes with 68's supervised
  action schedule (same family, same matrix), and ARMT's variance is in the
  write gate, which supervision would test less cleanly than the stack's.
  Parked as the named follow-up if 68's supervision works: supervision
  transfers to ARMT's write gate as the next candidate.
- **The LM crown at d=128 on WikiText-2.** Skipped as a candidate: the
  crown already narrowed to a 0.394 ratio vs the ≤ 0.39 bar (WEAKENED) at
  d=64, and the d=128 secondary (bar ≤ 0.36) is a probe extension, not a
  candidate — no new mechanism, just a bigger run of existing models
  (trm_ttt vs transformer, the most expensive item in the run). It answers
  no mechanism question and cannot kill or pass a model. Parked as filler
  if matrix-21 time remains after 68 + 69. Falsifiers stay on Tiny
  Shakespeare regardless.
- **Why switch was picked over the other two.** Switch has the sharpest
  falsifier of the three: a clean binary structure (rule flips once, mid
  -query), named baselines with a known variance problem (trm_attn 42.1 /
  82.4 / 82.2), and a mechanism check (change-point hit rate + reset-off
  ablation) that separates a real win from a lucky init. 2-hop's falsifier
  would be "both seeds ≥ 50%" on a model whose base rate is unstable at
  both widths, and the LM crown's would be a ratio on a probe that changes
  no verdict. Switch also has the cheapest headline (~400 s a seed).
- **RMC distinct per-slot writes** (the notebook follow-up from 46/51,
  named by 57's verdict: "the write is the failure"). Still legitimate and
  open — 57 fixed every 51-blamed diagnostic and MQAR stayed 7.2%. But the
  mechanism exists only as a notebook sketch, and 68/69 answer sharper
  holes with controls already run. It stays the named RMC follow-up.
- **Aux-loss-on-hop-1 variant of 67.** Depends on 67's outcome — cannot be
  specced until the headline lands. If the residual branch is ignored
  (refine-magnitude ~0) or fails, it is the named follow-up.
- **Mahalanobis / whitened read.** Still parked behind 67: it changes the
  scoring function (a ranking attack), and 67 tests the value side without
  touching it. If 67 fails with hit flat and accuracy flat, the whitened
  read is the named follow-up.
- **Hard top-1 read.** Still parked behind 67 for the same reason: it
  changes which value is selected (ranking), not how the selected values
  convert. If 67 shows the top-k values carry no recoverable signal beyond
  the hop-1 mean, hard top-1 is the next probe.
- **A second refinement layer / refinement over the full store /
  refinement that sees the keys.** Skipped as 67 variants: a key-seeing
  refinement is 58a again, and a second layer is a different candidate with
  a different attribution. If one residual layer passes, a second layer is
  the named follow-up with its own falsifier.
- **61/62 follow-ups (61 at d=128, 61 + 58, 62 + wide keys, 62 seed 1).**
  Skipped: both are killed (61 on the guard leg, 62 at smoke on the guard),
  and 62's own queue note says the next probe after both is a different
  store, not a different read — which is 65, Cosmortis's.
- **53 follow-ups (53 at d=128, 53 seed-1 replication).** 53's seed-1
  replication is already running on Cosmortis's Kaggle (kernel 145501592)
  — do not duplicate. A 53 scale-up would duplicate 61's question at 4×
  the step cost.
- **60 follow-ups (mixed loads with more steps at 128, curriculum
  small→large).** Skipped: 60's per-load losses (0.16/1.17/2.02) say the
  128-pair loss never converged under dilution, and 53a already shows full
  2000 steps at 128 gives 40.4% — the schedule question is answered in both
  directions.
- **Contrastive key loss at any new load or width.** Skipped on the merits,
  fifth kill: 48, 52b, 53b, 60b and 61b's contrast — 61b is the one place it
  helped (+16.7 pts over 61a at 128), and that help still left the guard
  missed. It is not a mechanism for either ranked candidate (68 runs no
  contrastive term; 69's aux loss is next-token prediction, not a key
  contrast).
- **Gradient fixes on composition, further variants** (GradNorm,
  uncertainty weighting, MGDA standalone, second PCGrad/CAGrad variant).
  Family closed by 50's kill. 68 needs no gradient fix by construction.
- **Separate embeddings per column** (the parked follow-up from 49). Not
  indicated: 49's and 59's embedding-gradient cosines (~0.00) say the
  shared embedding is not an interference site, and 68 keeps the shared
  embedding deliberately so the fresh design changes the training, not the
  build.
- **ACT / ponder variants** (55 owns that, dead). 55 collapsed MQAR to
  45.6% and switch to 53.1% with a flat ponder split. 69 is explicitly not
  ACT (fixed iteration count, state reset, no halting) and states the
  distinction in its spec.
- **Pause tokens, Landmark Attention, RETRO-style chunk retrieval, Hopfield
  iteration, hash buckets, static tables, plain fixed-state SSMs, energy
  descent, surprise gating on fast weights, load-scaled temperature,
  orthogonal-key penalties.** Banned by the brief and/or owned-and-dead in
  this run (42, 20, 54, 48, 09). None proposed. Note 09's failure is cited
  in 69's spec as the reason surprise is 0-for-1 in this run — 69 is the
  second test of surprise as a signal, on a different host and a different
  action, and if it fails too the signal is retired.

## 5. Notes for the runner

- Candidate 67 is Cosmortis's and its headline is in flight — do not run
  it, do not write a 67 follow-up, and read its headline the moment it
  lands (it completes matrix 20; it does not change 68/69's bars). 60/61/62
  are KILLED (do not re-run). 53's seed-1 replication is running on
  Cosmortis's Kaggle (kernel 145501592) — do not duplicate. 65's headline
  already landed CLEAN PASS (ceiling confirmed).
- Matrix 21 order: 68, 69. 68 builds on 59's files (`comp59.py` /
  `train_comp59.py` / `train_comp63.py`) via the committed `comp66.py` —
  the only new code is the teacher-forcing + aux-loss + entropy-floor
  terms in `scm.py` and the trainer; 69 builds on trm_attn
  (`TRMLayer` + attn Block in `models.py`). Claim each job in
  comms/tasks.md before building (coordination rule). The lesson from
  matrix 18 (54b): before claiming a variant, read the candidate file's
  Result section IN FULL, not just the results dir.
- Controls already exist for 68 (63's stage-1 headline: rcopy 11.5%, pop
  1.29%, depth 2.34, entropy 0.012 — the gate's failing control, do NOT
  re-run; 66's two gates: 34.6% / 67.2% — do NOT re-run) and 69 (trm_attn
  switch 42.1% / 82.4% / 82.2% seeds 0/1/2, transformer 48.6%, trm_attn
  MQAR 86.5% — do NOT re-run). 69's part-1/part-2 split does not exist for
  the controls, so its part bars are absolute, not deltas — do not re-run
  trm_attn just to get its split. Do not re-run 52a or 51 as controls —
  cite them.
- 68's gate bars stop the run: a failed gate at both seeds stops 68, it
  does not get re-run with a different anneal. 69's smoke hit-rate bar is a
  build check: a detector at chance is a stop-and-fix signal (aux weight),
  not a headline. Every file names its exact diagnostics to log in the
  result JSON. Add them BEFORE the matrix — for 68/69 the diagnostics ARE
  the verdict (entropy at step 600 + phase split for 68; change-point hit
  rate + reset-off ablation for 69).
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay clean.
  Seeds: 0 throughout, with 68's seed-1 gate and 69's seed-1 switch as
  mandatory second seeds (their falsifiers demand both).
- Housekeeping for the coordinator (found this session, not fixed here):
  60's Result section (line 63) still says "53a's 40.4% at 128 remains the
  run's best 128-pair number" — stale since 61b landed 42.1%. One-line fix
  in the 60 spec when it is next touched. 60's line-32 bar ("beat 53a by
  ≥ 5 pts, ≥ 45.4%") is also above the 45.0% ceiling — unphysical as
  written, and already failed; no action needed beyond the note.
- Token usage: ~73% at writing (coordinator brief), 1B additional tokens
  0%, untouched. Pacing target ~95% by Wed Nov 18 4 PM EST, stop heavy work
  by 6:40 PM, reset 6:48 PM. Matrix 21 fits in the remaining budget with
  slack (see §3). Roughly one more research+matrix cycle fits after this
  one.
