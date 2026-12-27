# 437 COMPRESSION-FAILURE CURRICULUM
ASSIGNED Dec 26, 2026 ~23:00 EST per Thomas: move all most potentially good ideas up. Impact-gate audit upside x odds. Champion dynastyghost384 2.9416/2.8964 stands; falsifier-first, cannot crown unless spec amended pre-launch.

## Impact gate statement
- Predicted gap: +0.03 (range 0..+0.06)
- P(pass): ~15-20%
- Cost/time: Kaggle 6000-step pair ~1.5h, $0
- Lane: dynasty/recipe
- Why it matters: see design below; clears gate by predicted gap / major-lane closure, not queue filler.

## Design
Mask/downweight loss on tokens frozen champion predicts confidently, spend budget where champion is surprised; threshold frozen pre-run, matched steps/data/bytes vs standard dynasty loss. PROMOTE>+0.01 PASS>+0.0235 KILL<=+0.01. Selective loss published; champion-surprise masking in iterated dynasty is ours. Vessel-trip Dec26 evening top1.

Recipe lock (Thomas Dec27, 430 PASS +0.032): KD T=1, alpha0.5, loss 0.5CE+0.5KL, all KD arms incl. control; no T rescue.
Runner build + VERIFY_ONLY owed before launch; bands locked as above, no rescue variants under this number.
