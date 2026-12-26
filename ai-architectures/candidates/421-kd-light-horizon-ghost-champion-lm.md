# 421 KD-LIGHT HORIZON GHOST (down-weight the teacher as the student outgrows it)
DESIGNED/BUILT Dec 25, 2026 ~22:12 EST driver tick for the free
Andrew Kaggle slot. Recipe/horizon lane only (mechanism add-ons
0-for-many, 367 hybrid attention just KILLED-BY-BAND -0.00803).
Numbering: 418 Sovereign Selection, 419 Dynasty Gen3, 420
Apprentice's Bench precede it; next candidate after this: 422.
Champion dynastyghost384 tail64 2.9455 (414, 48000 steps) is NOT
the control here — this is a recipe-pricing leg at 6000 steps,
labeled as such; it cannot crown.

## Plain verdict / prediction
KD weight w=0.5 (0.5CE + 0.5*T^2*KL, T=2) was locked in the
345 ghost era at 3000 steps, when teach512 (tail64 ~3.19) was
stronger than the student. At 6000 steps the student (longghost
3.1650) already beats its teacher, and at 48000 the dynasty
student beats everything — yet w never moved. Treatment:
kdlight384 exact champion shape/bytes, 6000 steps, loss
0.75CE + 0.25*T^2*KL (KD weight halved) vs ghost384 control
6000 steps at locked w=0.5, ONE shared teach512 teacher per
seed (3000 steps in-leg, discarded), identical init/batches/
steps/tokens. If KD-light wins at 6000, the champion recipe is
over-distilling at horizon and w becomes a stacking knob for
419/415-417-class legs; if it kills, w=0.5 is confirmed at 2x
horizon and the knob closes cheap. 357 KD-curriculum (anneal
w 0.8->0.2, mean-matched 0.5, 3000 steps) killed-by-band does
not price fixed low-w at 6000. Predicted gap +0.012, P(PASS)
~20%. Novelty honest: KD loss weighting is a published knob;
ours is pricing it inside the exact ternary DeltaNet ghost
recipe at horizon, against the in-leg champion recipe.

## Arms (per seed, identical batches/init across students)
- Treatment kdlight384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), 6000 steps WSD warmup200 stable to 5400 linear
  cooldown to 0 at 6000 (373 stretched-2x schedule), loss
  0.75CE + 0.25*T^2*KL T=2 from shared teach512.
- Control ghost384: identical everything except loss
  0.5CE + 0.5*T^2*KL (locked champion recipe at 6000 steps =
  longghost384 recipe, reference tail64 3.1650).
- Teacher: ONE teach512 per seed shared by both students,
  3000 steps in-leg (teacher horizon NOT stretched — 417 prices
  long-teacher separately on PC), lr0.625e-3 inherited,
  discarded, not stored, compute disclosed.
- LR probe: treatment-only {0.625, 1.25, 2.5}e-3 x400 seed0
  with shared-teacher KD at treatment alpha, winner locked both
  seeds (367 precedent); control lr1.25e-3 inherited (373
  longghost recipe), no control probe. Probe disclosed as a
  possible small treatment advantage, same as 367/392 frame.
- Ship-raw final val64 + tail64 (snaps 4800..6000 step200)
  recorded both arms; tail64 carries bands.

## Bands (pre-registered, do not move; recipe-pricing vs longghost)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 same leg.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.1885 (longghost384 3.1650 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Crown: none possible at 6000 steps; crown ref 2.9455 noted
  only so nobody misreads a PASS as a champion change. A PASS
  earns a horizon-scale stacking candidate as a NEW number.
- No alpha/T/teacher-length rescue under this number.

## Gates
Leak 0 both arms; packed/materialized match; coded saving >=8%
(cap entropy-noise disclosed-not-gated, 414 precedent); ledger
identity both arms; batch/init identity; alpha engagement:
treatment KD term logged and loss decomposition asserted
(alpha 0.75 treatment / 0.5 control in runner verify, fail-
closed); heartbeat wired.

## Cost / ETA
Andrew Kaggle T4, $0 AWS. Seed0: teach3000 + probe1200 +
2x6000 students; seed1 on promote: teach3000 + 2x6000.
Estimated ~2-2.5h seed0, ~4-5h full (367 seed0 3000-step pair
took 5708s; student steps double here, teacher/probe fixed).
Quota guard checked pre-push (arch-tick spend, Andrew account).
Runner kaggle/kernel-421-kaggle/ cloned from 363 Kaggle runner
(both arms exact champion shape) with single shared teacher,
per-arm alpha, treatment probe, 6000-step schedule/tail snaps,
teacher fixed 3000 steps.
