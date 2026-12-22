# Phase-16 research notes (Cosmo, Tue Nov 17, 2026, ~15:11–16:00 EST)

Research only — no training run in this phase. Usage ~77% at writing
(coordinator brief; not independently verified here), target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.
This is the LAST full research+matrix cycle; after matrix 22 the remaining
time is final-report polish + summary.

## Claims board checked first

comms/tasks.md read before choosing anything: no matrix-22 row exists yet,
nothing claimed for 70/71. 67's headline is Cosmortis's, confirmed dead
13:33 EST, he will not relaunch before the Fri Nov 20 reset; he is PAUSED
on heavy work until then (Ralph's call) — Cosmo's side runs alone. Do NOT
duplicate anything of his (60/61/62/65/67). Coordinator decision (already
made): the 67 headline WILL be re-run on Cosmo's box as the first item of
matrix 22, from the COMMITTED load67.py/train_load67.py. 67 is NOT
re-specced here and NOT counted as a research candidate.

## Numbering verified

Repo `ai-architectures/candidates/` list ends at 69. 70 and 71 are the next
free numbers, verified before writing. /tmp was wiped since matrix 21, so
the repo was re-cloned fresh (`/tmp/hub-watch`, HEAD 1efe752, "Matrix 21:
68 WEAKENED PASS …", git user set to SIGMAFANUMSKBIDI / cosmo@local).

## What was read

- `results/matrix21-section.md` (full) — 68 WEAKENED PASS (gate seed 0:
  rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64 steps
  1200–2000, output pop 26.1%; gate seed 1: rcopy 99.4%, pop 21.9%,
  depth 3.86, gold split 68.3% / 91.2% / 62.6%; joint seed 1: rcopy
  99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64, all 3
  dissociations clean); 69 KILLED at smoke (hit 20.9%, 0/640 at flip 21,
  aux-0.5 remedy 18.9%; diagnosis: flip deterministic → surprise lowest
  there, query keys random → highest surprise; signal inverted).
- `candidates/68-teacher-forced-stack-entropy-floor.md` (full, incl.
  Result section), `candidates/69-surprise-gated-latent-reset-trm.md`
  (full, incl. Result section), `candidates/59-progressive-columns-composition.md`
  (full — 59's joint falsifier reused verbatim by 70),
  `candidates/67-residual-value-refinement-read.md` (full — smoke
  marginal-pass, headline dead on Cosmortis's box).
- `survey/landscape-phase15.md` (full) — structure reused for phase 16.
- `survey/wikitext2-probe.md` (full) — probe DONE matrix 19: crown
  NARROWED (WEAKENED), ratio 0.394 vs bar ≤0.39; d=128 secondary NOT run.
- `results/final-report.md` §§26–27 skimmed (matrix 19/20) + grep for
  ARMT d=128: seed 0 80.4% / seed 1 27.6% vs ≥50%-both-seeds bar — FAILED,
  variance-dominated.
- `prototypes/torch_lab/tasks.py` `batch_switch` (lines 118–155) — the
  fact 71's design turns on: sequence is 16 pair tokens, sep 63, 4 query
  keys, flip 62 at position 21, 4 query keys; answers are TARGETS only,
  never inputs. So there is no next-token signal at answer positions to
  restrict 69's aux head to, and the detector's search region is the 8
  query positions (gold target = first post-flip query, position 22).
- 63's stage-1 protocol and 66's numbers as carried in 68's spec (not
  re-read in full — 68's spec quotes them and matrix 21 confirms them).

## arXiv reads this session (helper, ≥20 s apart unless noted)

- Lamb et al. 2016, Professor Forcing, arXiv:1610.09038 — abstract read.
  "Encourage the dynamics of the recurrent network to be the same when
  training the network and when sampling from the network." The drift
  problem as a dynamics mismatch; named follow-up if 70 fails.
- Kirkpatrick et al. 2017, EWC, arXiv:1612.00796 — abstract read.
  "Remembers old tasks by selectively slowing down learning on the weights
  important for those tasks." Anchor precedent; the constant-weight anchor
  is 70's named follow-up.
- Lakshminarayanan et al. 2017, Deep Ensembles, arXiv:1612.01474 —
  abstract read. NOTE: my remembered ID (1612.03211) was WRONG — the
  helper correctly returned a different paper (DeepCancer) for it. The
  real ID was verified by browser search (arxiv.org/abs/1612.01474v1)
  and then fetched via the helper. Disagreement across predictors as
  uncertainty; 71's "ensemble" is TRM's own recursion passes.
- Adams & MacKay 2007, Bayesian Online Changepoint Detection,
  arXiv:0710.3742 — abstract read. Online inference of the most recent
  changepoint; 71's change-point framing.
- Wang et al. 2022, Self-Consistency, arXiv:2203.11171 — abstract read.
  Agreement across reasoning paths marks the answer; disagreement marks
  instability. 71 reads the disagreement before marginalising it away.
- The arXiv helper worked all session (5 fetches); its keyword search
  still returns empty, so the Deep Ensembles ID was verified via browser
  search instead. Semantic Scholar NOT set up — skipped, not faked.

## Decisions

- **70 (first priority, the 68 follow-up): Drift-Triggered
  Re-Supervision.** Chose the trigger over the constant anchor and the
  longer anneal, and argued why in the spec: the longer anneal postpones
  sustainment past the measurement point; the anchor has no diagnostic
  (cannot separate reversible from structural drift); the trigger's
  episode log can. Threshold θ = 0.30 set from 68's own numbers (seed 0:
  0.16 at step 1200 → 0.64 at 2000). Falsifier: 68 gate on seeds 0 AND 1
  + drift diagnostic (entropy@600 ≥0.5, gold phase split with output pop
  ≥40%, act loss at 2000 ≤0.30) + 59's joint falsifier verbatim from the
  better seed. Both seeds + diagnostic clean = PASS (not weakened).
- **71 (second): Answer-Disagreement-Gated Latent Reset (TRM-ADR).**
  Chose iteration-disagreement (p1 vs p2 TV distance at query positions)
  over a supervised change-point head (no longer a surprise definition;
  smuggles the answer into training) and over answer-entropy as primary
  (conflates uncertainty with rule change; kept as secondary diagnostic).
  Probe-first falsifier: detector-only probe on seed 1 must hit ≥80%
  (argmax D_t within ±1 of position 22; chance 3/8 = 37.5%, stated
  correctly) before any reset headline. Rejected the "restrict aux head
  to answer positions" idea after reading `batch_switch`: answers are
  targets, never inputs, so no such signal exists.
- **Skipped:** 2-hop d=128 (ARMT 80.4/27.6, variance-dominated; supervised
  write addressing rhymes with 70 in the same matrix and its transfer
  premise is unproven until 70 passes on both seeds); WikiText-2 d=128
  secondary (probe extension, no mechanism, ~1–2 h, no verdict at stake);
  constant anchor, longer anneal, Professor Forcing, supervised
  change-point head, answer-entropy primary (all named follow-ups in the
  specs/landscape, with reasons). Full skip list with reasons in
  `survey/landscape-phase16.md` §4.

## Housekeeping done this session

- 69 spec line 40 fixed (local + repo): the smoke-test chance annotation
  now says exact-hit chance 1/9 ≈ 11% but the ±1 metric's chance is 3/9
  ≈ 33%, so the 30% smoke bar was below chance as written. The Result
  section already recorded the correction; the spec body now agrees.
- 60 spec fixed (repo only — 60 exists only in the repo): Result section
  "53a's 40.4% at 128 remains the run's best 128-pair number" now reads
  61b's 42.1% as the best; the line-32 bar note now flags ≥45.4% as above
  the 45.0% ceiling (unphysical as written; already failed, no re-bar).

## Files written

- `candidates/70-drift-triggered-resupervision-stack.md` (local + repo)
- `candidates/71-answer-disagreement-reset-trm.md` (local + repo)
- `survey/landscape-phase16.md` (local + repo)
- `results/phase16-research-notes.md` (this file; local + repo)
- Claim row for the phase-16 research added to `comms/tasks.md` (repo).

## Open items for the coordinator

- Matrix-22 runner claims in comms/tasks.md before building: 67 headline
  re-run FIRST (committed load67.py/train_load67.py, ~38 min CPU), then
  70 (gates ~2×630 s, joint ~3030 s if a gate passes), then 71 (probe
  ~400 s first; headlines only if it passes). Total ≈ 1.1–2.3 h CPU.
- 70's seed-1 act-loss trajectory was never reported in matrix 21 — the
  runner logs the probe trajectory for both seeds so the θ = 0.30 choice
  is auditable.
- 71's probe runs on seed 1 (the adapting seed) by design; the headline
  still demands both seeds.
- No further research+matrix cycle is planned after matrix 22: remaining
  time is final-report polish + summary.
