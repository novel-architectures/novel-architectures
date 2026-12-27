# 430 KD-TEMP1 DYNASTY (price KD temperature T=1 vs locked T=2)
DESIGNED Dec 26, 2026 ~17:50 EST, design batch 428-430 refilling
shallow queue (PC [427 Dynasty Gen4, 417 Long-Teacher] behind
416 Horizon-32X running; Andrew 425 WD ETA ~20:00, Thomas 426
Ensemble ETA ~21:45 Dec 26). Spec only: runner NOT built, nothing
launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 (419, 48000 steps, ship-raw
2.8964) is NOT the control — 6000-step recipe-pricing falsifier
pair, labeled as such; it cannot crown. Spend $151.71/$200,
Kaggle-free leg. Slot recommendation: next free Kaggle slot
after 429 (Andrew ~20:00) and 428 (Thomas ~21:45) — or Thomas
tonight if 428 corpus prep is not frozen in time (430 is a
one-constant clone, buildable in minutes).

## Plain verdict / prediction
Alpha is closed (421 hint +0.01326 confounded, 423 matched
+0.00427 — halving KD weight at T=2 is worth ~nothing) and lr
is closed (422, 2.5e-3 ceiling), but KD temperature has never
been priced in this recipe: T=2 inherited since 345. The
421/423 pattern — slightly less KD pressure helps a hair —
points at the KD term being over-smoothed for a same-shape
dynasty teacher: at T=2 the student chases a flattened version
of a teacher with identical capacity, and born-again gains may
live in the sharper dark knowledge. Treatment T=1 (loss 0.5CE +
0.5*1^2*KL, alpha0.5 locked) vs control T=2, everything else
identical, dynasty teacher frozen 414. Direction is a judgment
call, stated plainly: T=4 (more smoothing) is the other
untested side and is NOT bundled here — one direction per
number, no T-sweep rescue either way. Predicted gap +0.008
(range -0.01..+0.03), P(PROMOTE gap0>+0.01) ~40%, P(PASS
2-seed mean>+0.0235) ~18% vs recipe-lane base rate (421/422/423
all sub-band, dynasty itself the exception). Cheap decisive
close of the last unpriced KD knob; a PASS stacks free on every
future dynasty generation. Novelty honest: KD temperature is a
published knob; ours is pricing it inside the exact ternary
DeltaNet ghost dynasty recipe. Independent of 425 WD / 426
ensemble outcomes: wd0.01 and single-teacher locked either
way; if 426 ensemble PASSes, T pricing transfers to the
ensemble teacher under a later number, not by editing this spec.

## Arms (per seed, identical student init/batches/bytes)
- Treatment temp1dyn384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), 6000 steps WSD warmup200 stable to 5400 linear
  cooldown to 0 at 6000, batch32 seq256, loss 0.5CE +
  0.5*T^2*KL with T=1, alpha0.5 locked (423), lr2.5e-3 locked
  (422), wd0.01 locked. KD teacher frozen 414 champion
  checkpoint seed-matched hash-gated (charlesblob/arch-424-ckpts,
  414 s0 ecf5a7d5... s1 b0517f32...; failure = VOID, no
  substitute).
- Control temp2dyn384: identical everything except T=2 (same
  in-leg control recipe as 424's single384, abs ref tail64
  3.1495 at 6000). Only KD temperature differs; teacher
  forwards matched exactly.
- LR probe: NONE either arm (champion locks; probe would
  confound the temperature question, 421 lesson). Stability:
  warmup200, grad clip / fail-fast guards inherited from
  424/426 runner, tail64 snaps 4800..6000 step200, ship-raw
  final val64 recorded both arms; tail64 carries bands. T=1
  sharpens targets toward CE, no blow-up path; KL term logged
  both arms (engagement: mean KL first 1000 steps must differ
  between arms in the expected direction or ENGAGEMENT-FAIL
  recorded alongside verdict).

## Bands (pre-registered, do not move; recipe-pricing at 6000)
Gap = temp2dyn384 tail64 - temp1dyn384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 pair in-leg
  (elapsed-time quota guard fixed pre-push, elapsed-only;
  guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment tail64 <= 3.1730 (424 single384 3.1495 + 0.0235)
  + gates both seeds. Else KILLED-BY-BAND.
- KILL gap0 <= +0.01: T=2 stays locked, temperature axis
  closes at this scale; no T=0.5/T=4/alpha-compensation rescue
  under this number.
- Crown: none possible at 6000 steps. PASS earns T=1 as the
  dynasty default from the next generation (new number as
  usual).

## Gates
Leak 0 both arms (teacher leak-checked at load); packed/
materialized match; coded saving >=8% (cap entropy-noise
disclosed-not-gated, 414 precedent); ledger/init/batch identity
both arms; temperature engagement: T_BY_ARM asserted
{temp1dyn384:1.0, temp2dyn384:2.0} in runner verify incl. loss
coefficient 0.5*T^2 per arm, fail-closed, T logged per arm.

## Runner / cost / ETA
Clone kaggle/kernel-426-kaggle (424 lineage, 414 ckpts mounted)
-> kaggle/kernel-430-kaggle/run_430_kaggle.py; changes only:
arm names, per-arm T in KD loss, bands/spec strings. CPU-verify
py_compile + AST + diff-audit (VM has no torch, disclosed).
Quota guard before push: arch-tick spend --est 0
--kaggle-hours 4 --kaggle-account <slot> must exit 0; log push
in logs/kaggle-queue-timing.md. Cost $0 AWS. ETA: seed0 pair
2x6000 student + teacher forwards ~1.2h from start, full ~2.4h
if PROMOTE seed1, plus Kaggle queue wait.

## Result — PASS Dec 27, 2026 ~00:47 EST (Thomas Kaggle, 2 seeds in-leg, 10086.8s)
temp1dyn384 tail64 3.1190 (seeds 3.1207/3.1173) vs temp2dyn384
in-leg 3.1510 (3.1495/3.1524), gaps +0.02886/+0.03514 mean
+0.03200 vs PASS >+0.0235, abs 3.1190<=3.1730. Engagement pass
both seeds, leak0, packed-match pass, coded saving 15.28%;
shuffled-scale collapse False both arms/seeds recorded-not-gated.
Beat the +0.008 prediction 4x. T=1 earns the dynasty default from
the next generation (new number). Recipe-pricing only, no crown;
champion 419 dynastyghost384 2.9416 stands. Recorded
LESSONS/METRICS by instant hook; STATE/QUEUE owed driver.
