# 422 LR-EDGE HORIZON GHOST (price learning rate past the probe-grid edge)
DESIGNED/BUILT Dec 26, 2026 ~03:55 EST driver tick for the free
Andrew Kaggle slot (421 COMPLETE, KILLED-BY-BAND). Recipe/horizon
lane only (mechanism add-ons repeatedly killed, Scrap mechanism
0-for-30+). Numbering: next candidate after this: 423.
Champion dynastyghost384 tail64 2.9455 (414, 48000 steps) is NOT
the control here — recipe-pricing leg at 6000 steps, cannot crown.

## Plain verdict / prediction
The student lr probe winner has landed on the TOP EDGE of its grid
three legs straight: 393 probe picked 2.5e-3 over control 1.25e-3,
414 both-arm probe picked 2.5e-3 for BOTH arms (champion recipe
lr), and 421 treatment probe again picked 2.5e-3 (edge), with
kdlight384 beating ghost384 by +0.01326 mean over 2 seeds
(KILLED-BY-BAND vs PASS >+0.0235; alpha0.75+lr2.5e-3 confounded,
w=0.5 stays locked, no alpha rescue). Nobody has ever priced lr
ABOVE 2.5e-3 in the ghost recipe. An edge winner three times is
the grid telling us it is too narrow. Treatment: lredge384 exact
champion shape/bytes, 6000 steps, alpha0.5 locked both arms
(0.5CE+0.5T2KL, T=2, ONE shared teach512/seed 3000 steps
discarded), lr = winner of treatment probe {3.5,5,7}e-3 x400
seed0, vs ghost384 control identical everything at champion
lr2.5e-3 (414 winner, not the old 1.25e-3 strawman). If lr past
the edge pays at 6000, it stacks onto every queued horizon leg
(419/415/416/417 frames all inherit lr<=2.5e-3 probes); if it
kills, lr2.5e-3 is confirmed as the recipe ceiling and the knob
closes cheap. Predicted gap +0.008, P(PASS >+0.0235) ~15% vs
recipe-lane base rate (421 +0.0133 sub-band, 414 dynasty +0.0446
PASS, mechanism lane ~0). Novelty honest: lr tuning is a
published knob; ours is pricing past-edge lr inside the exact
ternary DeltaNet ghost recipe at horizon. Scaling-potential
noted, not focus (optimal lr usually falls with width/steps, so
a 6000-step win earns a horizon-scale re-price as a NEW number,
not an automatic champion change).

## Arms (per seed, identical batches/init across students)
- Treatment lredge384: exact champion shape/ledger (d384, 10blk,
  h528, params 12,486,000, est-coded 3,443,486B, state 122,880),
  6000 steps WSD warmup200 stable to 5400 linear cooldown to 0
  at 6000, loss 0.5CE + 0.5*T^2*KL T=2 from shared teach512,
  AdamW lr = probe winner {3.5,5,7}e-3, wd0.01.
- Control ghost384: identical everything except lr2.5e-3 fixed
  (414 both-arm probe winner = current champion lr), no probe.
- Teacher: ONE teach512 per seed shared by both students,
  3000 steps in-leg, lr0.625e-3 inherited, discarded, not
  stored, compute disclosed (417 prices long-teacher on PC).
- LR probe (fairness, recipe change): treatment-only
  {3.5,5,7}e-3 x400 seed0 with shared-teacher KD at alpha0.5,
  winner locked both seeds, no extension/re-probe. Disclosed
  as a possible small treatment advantage (367/393/421
  precedent); control lr is the champion's own, so the bar is
  honest. Diverged probe arms are recorded and excluded from
  ranking (421 runner behavior); all-diverged = leg error,
  no lr rescue.
- Stability review: warmup200 (3.3% of horizon) unchanged,
  grad clip / fail-fast guards inherited from 421 runner
  unchanged, tail64 snaps 4800..6000 step200, ship-raw final
  val64 recorded both arms; tail64 carries bands. Higher lr
  risk is state blow-up / STE oscillation — leak, packed-match
  and coded gates both arms/seeds catch a degenerate winner.
- Matched: bytes, params, state, steps, tokens (49.152M chars/
  leg arm), batches, init, teacher, schedule shape. Only
  student lr differs.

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
  horizon-scale (48000) lr re-price candidate as a NEW number.
- No lr-grid/alpha/T/teacher-length/warmup rescue. Bands
  honored at tested scale.

## Runner / launch
Clone of kaggle/kernel-421-kaggle (proven Andrew T4, FLA fp16
compile bench-gated eager fallback disclosed, eval/packed/leak
eager raw) -> kaggle/kernel-422-kaggle/run_422_kaggle.py.
Changes only: arm kdlight384->lredge384, alpha 0.75->0.5 both
arms locked, probe grid {0.625,1.25,2.5}e-3 -> {3.5,5,7}e-3,
control lr1.25e-3 -> 2.5e-3, candidate/summary/ckpt names
421->422, spec strings. CPU-verify py_compile + static audit
(VM may lack torch, disclosed). Quota guard before push:
arch-tick spend --est 0 --kaggle-hours <est> --kaggle-account
andrew must exit 0. Push andyrew09/arch-422-lredge, log in
logs/kaggle-queue-timing.md.
