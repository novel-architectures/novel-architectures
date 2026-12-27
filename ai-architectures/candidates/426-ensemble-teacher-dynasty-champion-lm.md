# 426 ENSEMBLE-TEACHER DYNASTY (driver-assigned Dec 26, 2026 ~16:45 EST, Thomas Kaggle refill)
QUEUED charlesblob/arch-426-ensemble pushed 16:51 EST Dec 26,
QUEUED verified 16:52 EST. Numbering: next candidate after this:
427. Champion dynastyghost384 tail64 2.9455 (414, 48000 steps,
ship-raw 2.9081) is NOT the control — recipe-pricing pair at 6000
steps, labeled as such; it cannot crown. PC 419 DYNASTY GEN3 +
queue [415,416,417], Andrew 425 WD-HORIZON, 420 CPU untouched.

## Plain verdict / prediction
424 DAMASCUS FOLD killed same day: fold384 (KD teacher alternating
frozen 414 champion / 393 ancestor in 1000-step blocks) tail64
3.1433 vs single384 (champion only) 3.1495, gap0 +0.00627, KILL
band triggered, no seed1. That +0.006 is a hint (~0.53x noise SD
0.01177), not a win. Revolutionary hunt synthesis ranks
ensemble-teacher dynasty #2 (PASS odds ~35% at horizon,
+0.015..+0.04); 424 priced the strata version. 426 is the natural
falsifier: ancestor signal EVERY step via logit-average ensemble
instead of half the steps in blocks — if dose-response is real,
every-step should clear what strata could not; if it was noise,
this closes the ancestor-signal lane cheap. Predicted gap +0.008,
P(PASS) ~20% (424 hint discounted). Novelty honest:
multi-teacher/ensemble distillation is published; ensemble of
dynasty generations (champion + its direct parent) inside the
pure ternary DeltaNet ghost at matched bytes is the novel slice.
Scaling-potential noted, not focus: a PASS earns a horizon-scale
(48000) ensemble-teacher dynasty as a NEW number.

## Arms (per seed, identical student/init/batches/bytes)
- Treatment ens384: exact champion shape/ledger (d384, 10blk,
  h528, params 12,486,000, est-coded 3,443,486B, state 122,880),
  6000 steps WSD warmup200 stable to 5400 cooldown to 0 at 6000,
  loss 0.5CE + 0.5*T^2*KL T=2, KD teacher = equal-weight
  LOGIT-AVERAGE ensemble of frozen 414 champion + 393 ancestor
  checkpoints every step, p = softmax(((logits414+logits393)/2)/T),
  same temperature/alpha as control. Teacher compute
  charged/disclosed: 2 teacher forwards/step (12,000/seed) vs
  control 6,000/seed; teachers discarded at ship, not stored.
- Control single384: identical everything, KD teacher frozen 414
  champion checkpoint only all 6000 steps (same in-leg control as
  424's A arm). Only the KD teacher differs.
- Checkpoints: Kaggle dataset charlesblob/arch-424-ckpts reused
  (414+393 seed0/seed1 .pt), hash-gated sha256 fail-closed in
  runner exactly as 424 (414 s0 ecf5a7d5... s1 b0517f32..., 393 s0
  e1c3082e... s1 6c68553d...); hash failure = VOID, no substitute.
- LR probe: NONE either arm. lr2.5e-3 locked both (422 closed
  lr>2.5e-3, gap0 -0.00296), alpha0.5 locked both (423 closed
  alpha, gap0 +0.00427); a probe would confound the teacher
  question. Fair-test rule satisfied by matched locked recipe,
  disclosed here. Stability: warmup200, grad clip / fail-fast
  guards inherited from 424 runner unchanged, tail64 snaps
  4800..6000 step200, ship-raw final val64 recorded both arms;
  tail64 carries bands. Ensemble target is a convex logit mix of
  two same-shape frozen teachers, no blow-up path; leak,
  packed-match and coded gates both arms/seeds catch a degenerate
  winner. In-runner verify asserts ensemble logit-average exact
  (equal weights, identity when teachers agree, differs from
  prob-average) and smoke asserts ens384 teacher choice =
  ensemble414+393 every step.

## Bands (pre-registered, do not move; recipe-pricing at 6000)
Gap = single384 tail64 - ens384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 pair in-leg (elapsed-time
  quota guard SEED1_TIME_BUDGET_S=28800 fixed pre-push,
  elapsed-only; guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 + gates both
  seeds. Otherwise (seed1 ran, mean <= +0.0235) KILLED-BY-BAND.
- KILL gap0 <= +0.01: 424's hint was +0.006 in strata form — if
  ensemble-every-step cannot clear +0.01, the ancestor-signal
  lane closes. No weight/block/temperature rescue.
- Crown: none possible at 6000 steps. A PASS earns a
  horizon-scale ensemble dynasty as a NEW number.
- Note vs 424 bands: PROMOTE threshold is +0.01 here (seed1
  trigger), not +0.0235; PASS always needs seed1 + mean band.

## Gates
Leak 0 both arms (in-runner future-swap, teachers leak-checked at
load); packed/materialized match; coded saving >=8% (cap
entropy-noise disclosed-not-gated, 414 precedent); ledger
identity both arms; batch/init identity; ensemble engagement:
ENS_WEIGHTS (0.5,0.5) asserted in verify, ens_teacher_counts
recorded per arm (ens384 must be 6000 ensemble414+393).

## Runner / launch
Clone of kaggle/kernel-424-kaggle (md5 78df1bd1) ->
kaggle/kernel-426-kaggle/run_426_kaggle.py md5 b4f5c726.
Minimal diff audited line-by-line: fold schedule -> per-step
ensemble logit average in KD path, arm fold384 -> ens384,
candidate/summary/ckpt names 424 -> 426
(results/proof-426-summary.json), bands/verdict logic per above,
spec strings; hash gate, leak/packed/coded machinery untouched.
CPU-verify py_compile + AST (87 funcs both, fold fn ->
ensemble_teacher_logits) + header exec (constants, ensemble math,
band simulation) + diff-audit (VM has no torch, disclosed; same
verification 424/425 used). Quota guard before push: arch-tick
spend --est 0 --kaggle-hours 4 --kaggle-account thomas exit 0
Dec 26 ~16:48 EST (ledger stale, quota 30h refresh
2027-01-02T00Z, same path 424/425 took; AWS $151.71/$200
untouched, Kaggle-free leg). Thomas slot verified free first
(424 COMPLETE, nothing QUEUED/RUNNING on charlesblob). Push via
kaggle/push-kernel.sh --push --no-dataset (dataset dry-run sync
showed no changes; arch-lab + arch-424-ckpts already mounted by
424 today) 16:51 EST, QUEUED verified 16:52 EST, logged in
logs/kaggle-queue-timing.md (Started blank, driver fills).
ETA: seed0 pair ~1.2h from start (ens384 pays extra teacher
forward/step vs 424 pair), full ~2.4h if PROMOTE seed1, plus
Kaggle queue wait — 424 waited ~2.7-3.7h QUEUED, so seed0 result
plausibly ~18:15-21:45 EST Dec 26, full-if-seed1 ~19:30-23:00
EST. Summary extra fields: promoted = PROMOTE trigger (gap0
>+0.01+gates), passed = verdict PASS.


## Verdict

- 426 ENSEMBLE-TEACHER DYNASTY KILL Dec 26, 2026 ~20:11 EST (Thomas Kaggle seed0 only, 6195.5s): ens384 (logit-average ensemble of frozen 414 champion + 393 ancestor teachers every step, alpha0.5/lr2.5e-3 locked) tail64 3.1465 vs single384 (414 champion only, same locks) in-leg 3.1538, gap0 +0.00731 vs PROMOTE >+0.01 FAIL / KILL <=+0.01 triggered, leak0 both, no seed1/rescue, ancestor-signal lane closed (424 fold hint +0.00627 did not clear in ensemble form either), champion 419 dynastyghost384 2.9416 stands; Thomas slot refilled 428 FRESH-DYNASTY pushed 20:12 EST QUEUED verified.
