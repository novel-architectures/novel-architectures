# 423 KD-MATCHED HORIZON GHOST (deconfound 421: KD-light at matched champion lr)
DESIGNED/BUILT Dec 26, 2026 ~08:50 EST driver tick for the free
Andrew Kaggle slot (422 COMPLETE, KILLED-BY-BAND). Recipe/horizon
lane only (mechanism add-ons repeatedly killed). Numbering: next
candidate after this: 424. Champion dynastyghost384 tail64 2.9455
(414, 48000 steps) is NOT the control here — recipe-pricing leg at
6000 steps, labeled as such; it cannot crown.

## Plain verdict / prediction
421 KD-LIGHT was positive both seeds (mean gap +0.01326) but
confounded: treatment ran alpha0.75 (0.75CE+0.25T2KL) at probe-
winner lr2.5e-3 against control alpha0.5 at inherited lr1.25e-3,
so the gain could be KD weight, lr, or both. 422 then closed the
lr axis above the champion value (lr3.5e-3 vs 2.5e-3, gap0
-0.00296, KILLED-BY-BAND): lr2.5e-3 is the recipe ceiling. What
nobody has priced is alpha alone at that ceiling. Treatment:
kdmatched384 exact champion shape/bytes, 6000 steps, loss
0.75CE+0.25T2KL, lr2.5e-3 locked, vs ghost384 control identical
everything at alpha0.5, lr2.5e-3 locked, ONE shared teach512
teacher per seed (3000 steps in-leg, discarded). Only alpha
differs — no probe either arm, so no probe advantage to disclose.
If alpha0.75 pays at matched lr, KD-light is a real stacking knob
for horizon/dynasty legs (419/415-417 frames all inherit
alpha0.5); if it kills, 421's +0.013 was the lr step 1.25->2.5e-3
and alpha0.5 stays locked with the knob closed cheap. This is a
new-number deconfound, not a 421 rescue: alpha values, bands and
scale are 421's own, only the confound is removed. Predicted gap
+0.007 (421's +0.013 split between alpha and lr), P(PROMOTE
gap0>+0.01) ~35%, P(PASS mean>+0.0235) ~10% vs recipe-lane base
rate (421 +0.0133 sub-band, 422 -0.003, 414 dynasty +0.0446
PASS). Novelty honest: KD loss weighting is a published knob;
ours is pricing it deconfounded inside the exact ternary
DeltaNet ghost recipe at horizon. Scaling-potential noted, not
focus (a 6000-step PASS earns a horizon-scale alpha re-price as a
NEW number, not an automatic champion change).

## Arms (per seed, identical batches/init across students)
- Treatment kdmatched384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), 6000 steps WSD warmup200 stable to 5400 linear
  cooldown to 0 at 6000, loss 0.75CE + 0.25*T^2*KL T=2 from
  shared teach512, AdamW lr2.5e-3 locked (414 both-arm probe
  winner = champion lr), wd0.01.
- Control ghost384: identical everything except loss
  0.5CE + 0.5*T^2*KL, lr2.5e-3 locked. Only alpha differs.
- Teacher: ONE teach512 per seed shared by both students,
  3000 steps in-leg, lr0.625e-3 inherited, discarded, not
  stored, compute disclosed (417 prices long-teacher on PC).
- LR probe: NONE either arm. Both lrs are the champion's own
  2.5e-3 (414 winner; 422 closed lr>2.5e-3, gap0 -0.00296), so
  a probe would only reintroduce the 421 confound. Fair-test
  rule satisfied by matched locked lr, disclosed here.
- Stability review: warmup200 (3.3% of horizon) unchanged,
  grad clip / fail-fast guards inherited from 422 runner
  unchanged, tail64 snaps 4800..6000 step200, ship-raw final
  val64 recorded both arms; tail64 carries bands. Alpha0.75
  already ran stable both seeds in 421; leak, packed-match and
  coded gates both arms/seeds catch a degenerate winner.
- Matched: bytes, params, state, steps, tokens, batches, init,
  teacher, schedule shape, lr. Only student alpha differs.

## Bands (pre-registered, do not move; recipe-pricing at 6000)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 same leg
  (SEED1_IN_LEG elapsed-time quota guard fixed pre-push,
  elapsed-only, never gap-based; else PROMOTE-SEED1-OWED).
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.1885 (longghost384 3.1650 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Close call: seed1 already in-leg on PROMOTE, so the 2-seed
  rule is satisfied inside the leg; no extra seed, no rescue.
- Crown: none possible at 6000 steps. A PASS earns a
  horizon-scale (48000) alpha re-price candidate as a NEW number.
- No alpha/T/teacher-length/lr rescue. Bands honored at
  tested scale.

## Gates
Leak 0 both arms; packed/materialized match; coded saving >=8%
(cap entropy-noise disclosed-not-gated, 414 precedent); ledger
identity both arms; batch/init identity; alpha engagement:
ALPHA_BY_ARM asserted {kdmatched384:0.75, ghost384:0.5} in
runner verify, fail-closed, KD weight logged per arm.

## Runner / launch
Clone of kaggle/kernel-422-kaggle (proven Andrew T4, FLA fp16
compile bench-gated eager fallback disclosed, eval/packed/leak
eager raw) -> kaggle/kernel-423-kaggle/run_423_kaggle.py.
Changes only: arm lredge384->kdmatched384, alpha treatment
0.5->0.75 (control 0.5), treatment lr probe removed (both arms
locked lr2.5e-3, TREATMENT_LR preset, probe_info records
no-probe), candidate/summary/ckpt names 422->423, spec strings.
CPU-verify py_compile + diff-audit (VM has no torch, disclosed).
Quota guard before push: arch-tick spend --kaggle-hours <est>
--kaggle-account andrew must exit 0. Push
andyrew09/arch-423-kdmatched, log in logs/kaggle-queue-timing.md.
ETA: seed0 teach3000+2x6000 ~2.2h from start (422 seed0 incl
probe1200 took 8633s), full ~4.3h if promote, plus Kaggle queue.

## Result Dec 26, 2026 ~14:09 EST — KILLED-BY-BAND (instant hook)
Andrew Kaggle seed0 only, 8012.1s. kdmatched384 (alpha0.75, lr2.5e-3 locked) tail64 3.1599 vs ghost384 (alpha0.5, lr2.5e-3 locked) in-leg 3.1642, gap0 +0.00427 vs PROMOTE >+0.01 FAIL / KILL <-0.01 not triggered, abs 3.1599<=3.1885 ok, no seed1 owed, no rescue. Alpha alone at matched lr is a small positive hint (~0.36x noise SD 0.01177), far under the band: most of 421's +0.01326 was the lr step, alpha0.5 stays locked. Leak 0.0 both, packed match pass both, coded kdmatched 3,443,826B / ghost 3,443,830B (identical ledger, entropy noise over cap disclosed-not-gated), shuffled-scale collapse False both arms recorded. Champion dynastyghost384 2.9455 stands (recipe-pricing leg, could not crown). Recorded LESSONS/METRICS; STATE/QUEUE owed driver (two-writer). PC 419 training verified live 14:10 EST GPU92% hb_step5882 hb_age0.18m queue [415,416,417]; Andrew slot freed for driver refill.

Driver bookkeeping Dec 26 ~14:40 EST: summary acked (total_acked 173, not re-acked), QUEUE Q-proof-423 marked done-KILLED-BY-BAND, STATE head updated, Andrew slot refilled with candidate 425 WD-HORIZON (andyrew09/arch-425-wd QUEUED 14:36 EST).
