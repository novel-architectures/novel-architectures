# 425 WD-HORIZON GHOST (price weight decay 0.1 in the champion recipe)
DESIGNED/BUILT Dec 26, 2026 ~14:35 EST driver tick for the free
Andrew Kaggle slot (423 KD-MATCHED COMPLETE, KILLED-BY-BAND gap0
+0.00427, acked 173). Recipe/horizon lane only (mechanism add-ons
repeatedly killed). Numbering: next candidate after this: 426.
Champion dynastyghost384 tail64 2.9455 (414, 48000 steps) is NOT
the control here — recipe-pricing leg at 6000 steps, labeled as
such; it cannot crown.

## Plain verdict / prediction
Every ghost/horizon/dynasty leg since 345 has inherited AdamW
wd0.01 on trunk+head without ever pricing it inside this recipe.
The one clean in-house price says wd is a horizon lever: at
d512/8000 steps wd0.1 beat wd0.01 by +0.0294 (Q-scale-263fix,
val 3.2198 vs 3.2492, wd0.01 arm already rising 6k->8k from
overfit while wd0.1 still fell). Against that: 319 recipe stage A
wd levers were negative at 3000 steps plain, and the Dec 18
lesson says do not re-propose WD variants for the 3000-step leg —
this is not that leg. The champion recipe now trains 48000 steps
over WT2 (many epochs, overfit is the binding pressure horizon
scaling fights), and 6000-step ghost is the cheapest frame where
the 8k signal could show. Treatment: wd384 exact champion
shape/bytes, 6000 steps, AdamW wd0.1 trunk+head (nodecay holders
still 0.0), alpha0.5 locked (423 closed alpha), lr2.5e-3 locked
(422 closed lr above), vs ghost384 control identical everything
at wd0.01, ONE shared teach512 teacher per seed (3000 steps
in-leg, wd0.01, discarded). Only student weight decay differs —
no probe either arm, so no probe advantage to disclose; the
question is whether wd0.1 stacks onto the champion recipe as-is.
If it pays, it is a free stacking knob for every horizon/dynasty
leg (419/415-417 frames all inherit wd0.01); if it kills, wd0.01
stays locked and the axis closes cheap. Predicted gap +0.015
(8k d512 +0.029 haircut for KD regularization already present and
shorter 6k frame), P(PROMOTE gap0>+0.01) ~45%, P(PASS
mean>+0.0235) ~25% vs recipe-lane base rate (421 +0.0133
sub-band, 422 -0.003, 423 +0.004, 414 dynasty +0.0446 PASS).
Novelty honest: weight decay is a published knob; ours is pricing
it inside the exact ternary DeltaNet ghost recipe at horizon.
Scaling-potential noted, not focus (a 6000-step PASS earns a
horizon-scale wd re-price as a NEW number, not an automatic
champion change).

## Arms (per seed, identical batches/init across students)
- Treatment wd384: exact champion shape/ledger (d384, 10blk,
  h528, params 12,486,000, est-coded 3,443,486B, state 122,880),
  6000 steps WSD warmup200 stable to 5400 linear cooldown to 0 at
  6000, loss 0.5CE + 0.5*T^2*KL T=2 from shared teach512, AdamW
  lr2.5e-3 locked, wd0.1 trunk+head, nodecay holders 0.0.
- Control ghost384: identical everything except wd0.01. Only
  student weight decay differs.
- Teacher: ONE teach512 per seed shared by both students,
  3000 steps in-leg, lr0.625e-3 inherited, wd0.01, discarded,
  not stored, compute disclosed (417 prices long-teacher on PC).
- LR probe: NONE either arm. Both lrs are the champion's own
  2.5e-3 (414 winner; 422 closed lr>2.5e-3, gap0 -0.00296), and
  the treatment question is wd stacking at champion lr; a probe
  would confound wd with lr (421 lesson). Fair-test rule satisfied
  by matched locked lr, disclosed here.
- Stability review: warmup200 (3.3% of horizon) unchanged, grad
  clip / fail-fast guards inherited from 423 runner unchanged,
  tail64 snaps 4800..6000 step200, ship-raw final val64 recorded
  both arms; tail64 carries bands. wd0.1 ran stable at d512/8k
  and 12k in-house; stronger decay is a contraction, no blow-up
  path; leak, packed-match and coded gates both arms/seeds catch
  a degenerate winner.
- Matched: bytes, params, state, steps, tokens, batches, init,
  teacher, schedule shape, lr, alpha. Only student wd differs.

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
  horizon-scale (48000) wd re-price candidate as a NEW number.
- No wd/lr/alpha/T/teacher-length rescue. Bands honored at
  tested scale.

## Gates
Leak 0 both arms; packed/materialized match; coded saving >=8%
(cap entropy-noise disclosed-not-gated, 414 precedent); ledger
identity both arms; batch/init identity; wd engagement:
WD_BY_ARM asserted {wd384:0.1, ghost384:0.01} in runner verify
incl. optimizer param-group weight_decay per arm (teacher stays
0.01), fail-closed, wd logged per arm.

## Runner / launch
Clone of kaggle/kernel-423-kaggle (proven Andrew T4, FLA fp16
compile bench-gated eager fallback disclosed, eval/packed/leak
eager raw) -> kaggle/kernel-425-kaggle/run_425_kaggle.py.
Changes only: arm kdmatched384->wd384, alpha treatment 0.75->0.5
(both arms alpha0.5 locked, 423 verdict), WD_BY_ARM per-arm
weight decay in make_opt (wd384 0.1, ghost384/teacher 0.01),
candidate/summary/ckpt names 423->425, spec strings.
CPU-verify py_compile + AST + diff-audit (VM has no torch,
disclosed). Quota guard before push: arch-tick spend
--kaggle-hours 5 --kaggle-account andrew exit 0 Dec 26 ~14:33
EST (ledger stale, refresh 2027-01-02T00Z). Push
andyrew09/arch-425-wd, log in logs/kaggle-queue-timing.md.
ETA: seed0 teach3000+2x6000 ~2.2h from start (423 seed0 took
8012.1s), full ~4.4h if promote, plus Kaggle queue wait.

## Result Dec 26, 2026 ~19:10 EST — KILL (instant hook)

- 425 WD-HORIZON GHOST KILL Dec 26, 2026 ~19:10 EST (instant hook, Andrew Kaggle seed0 only, 7816.4s): wd384 (AdamW wd0.1 trunk+head, alpha0.5/lr2.5e-3 locked) tail64 3.1777 vs ghost384 (wd0.01, same locks, ONE shared teach512) in-leg 3.1622, gap0 -0.01551 vs PROMOTE >+0.01 FAIL / KILL <-0.01 triggered, abs 3.1777<=3.1885 ok, no seed1/rescue. Tenfold weight decay hurts ~0.0155 (1.32x noise SD 0.01177) at 6000 steps: the d512/8k wd0.1 win (+0.0294) does not transfer to the ghost recipe, wd0.01 stays locked, last unpriced recipe knob priced. Leak 0.0 both, packed-match pass both, coded 3,443,798/3,443,851B identical ledger disclosed-not-gated saving 15.28%; shuffled-scale collapse gate failed both arms equally (delta 0.091/0.095 <0.2, not in PASS gate list, verdict already KILL by gap). Champion 419 dynastyghost384 2.9416 tail64 / ship-raw 2.8964 stands. PC 427 DYNASTY GEN4 verified live 19:11 EST GPU92% hb_step4883 hb_age0.13m queue [416,417], ETA seed0 ~21:10 / full ~23:20 EST if PROMOTE; Andrew Kaggle slot freed for 429 RAW-TEACHER refill, STATE/QUEUE owed driver (two-writer).
