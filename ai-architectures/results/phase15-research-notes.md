# Phase-15 research notes (Tue Nov 17, 2026, ~10:35–11:00 EST)

Research only — no training run. Specs written: candidates 68
(Teacher-Forced Stack with Entropy Floor) and 69 (Surprise-Gated Latent
Reset TRM); plan in survey/landscape-phase15.md. All files local
(`candidates/68-`, `69-`, `survey/`) and in the repo
(`ai-architectures/candidates/68-`, `69-`, `survey/`).

## What was read before writing

- comms/tasks.md FIRST (claims board): matrix 20 claimed by Cosmortis;
  66 KILLED as a port (gate seed 0 34.6% / seed 1 67.2%); 67 smoke done
  (control 79.55% / hit8 90.0%, residual-on 79.53% / hit8 90.1% /
  refine_mag 0.099 — marginal, headline decides); 67 headline relaunched
  ~09:07 EST as a runtime-managed session, ETA ~10:45 EST. 65 headline
  landed CLEAN PASS (ceiling confirmed). 60/61/62 Cosmortis's and killed.
- results/matrix20-section.md (full), survey/landscape-phase14.md (full),
  candidates 66 (full, incl. Result), 67, 59 (falsifier), 63; final-report
  §§25–26 (matrix 18/19) and §18.2 (switch settled), §12.4/§14.6 (switch
  probe), WikiText-2 probe spec + result (ratio 0.394, crown WEAKENED).
- Repo list verified: candidates end at 67 → 68 and 69 free. Repo pulled
  this session: load67.py + train_load67.py ARE committed now (the phase-14
  rebuild risk is gone). No 67 headline JSONs in the repo yet at write time.
- Cosmortis inbox 09:37 EST: pausing heavy work on his side until the
  weekly reset (Fri Nov 20, 6:49 PM EST) — 67 headline in flight lands
  first. Flagged in landscape-phase15 §3 for the coordinator: matrix-21
  training is Cosmo-side, confirm before the runner starts.

## Sources actually read this session (arXiv helper + browser)

- Bengio et al. 2015, Scheduled Sampling, arXiv:1506.03099 — abstract via
  arXiv helper. Used for 68's teacher-forced anneal.
- Mnih et al. 2016, A3C, arXiv:1602.01783 — abstract via arXiv helper;
  entropy-bonus mechanism confirmed via secondary summaries (entropy term
  discourages premature convergence to a deterministic policy). Used for
  68's entropy floor.
- Grefenstette et al. 2015, Learning to Transduce with Unbounded Memory,
  arXiv:1506.02516 — abstract via arXiv helper. Used for 68 (stack device
  family).
- Chung et al. 2016, HM-RNN, arXiv:1609.01704 — abstract via arXiv helper.
  Used for 69 (labelless boundary detection).
- Sun et al. 2024, Learning to (Learn at Test Time), arXiv:2407.04620 —
  abstract via browser search (the arXiv helper's keyword search returns
  empty lists; a direct paper fetch with a wrong remembered ID
  2409.02249 returned an unrelated logic paper — not cited). Used for 69's
  surprise signal. Joulin & Mikolov 1503.01007 cited from phase 14
  (read then, not re-read).
- Numbers checked against committed JSONs where it mattered: trm_attn MQAR
  303.6 s / 86.5% (`torch-trm_attn-mqar.json`) — 69's cost line uses the
  real number, not an estimate.

## Decisions and why

- 68's mechanisms: supervised action warm-up + entropy floor, timed to the
  trap (fires steps 400–600; teacher forcing 0–600, floor while tau > 0.5).
  Floor arithmetic stated in the spec: at H = 0.028 the penalty is ~0.24
  (β = 0.5, H_floor = 0.5); a 90/5/5 split pays ~0.06. Deleting no-op was
  considered and rejected (filler window needs an idle action; max_depth
  32 overflows otherwise).
- 68's falsifier: BOTH seeds must pass (no init-luck clause — retired 66's
  seed clause deliberately); one seed = WEAKENED PASS at best. The
  step-600 entropy + gold phase-split diagnostic can fail the mechanism
  claim even if the numbers pass.
- 69 picked over 2-hop d=128 and the LM crown: sharpest falsifier
  (binary switch structure, known variance, three-way mechanism check),
  cheapest headline (~400 s/seed). 2-hop skipped because its sharpest
  mechanism (supervised write addressing) rhymes with 68's supervision in
  the same matrix, and ARMT is variance-dominated at both widths. LM crown
  skipped as a candidate because the d=128 WT2 run is a probe extension
  with no mechanism and changes no verdict.
- 69's design: r_pre = 1, reset, r_post = 2 (total 3 = control's R, no
  compute confound); reset touches z only, attention keeps the pairs;
  change point searched over the query region only (excludes the separator
  singleton). Distinguished from ACT (55) explicitly in the spec.
- 60's stale line found, NOT fixed here (out of scope — noted for the
  coordinator): Result section line 63 says "53a's 40.4% at 128 remains
  the run's best 128-pair number" — stale since 61b landed 42.1%. Its
  line-32 bar (≥ 45.4%) is also above the 45.0% ceiling.

## Open items for the coordinator

- Confirm matrix-21 training against Cosmortis's 09:37 pause note (his
  side paused until Fri Nov 20 reset; matrix 21 is Cosmo-side).
- 67 headline ETA ~10:45 EST — when it lands it completes matrix 20; any
  follow-up is whoever-claims-first in tasks.md, not pre-assigned.
- Usage ~73% (brief figure, not independently verified here); target ~95%
  by Wed Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B
  untouched. Matrix 21 est. 0.7–1.6 h CPU; roughly one more full cycle
  fits after this one.
