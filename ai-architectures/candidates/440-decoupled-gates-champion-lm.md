# 440 DECOUPLED ERASE/WRITE GATES (Gated DeltaNet-2 steal)
ASSIGNED Dec 26, 2026 ~23:00 EST per Thomas: move all most potentially good ideas up. Impact-gate audit upside x odds. Champion dynastyghost384 2.9416/2.8964 stands; falsifier-first, cannot crown unless spec amended pre-launch.

## Impact gate statement
- Predicted gap: +0.035 (range 0..+0.05)
- P(pass): ~35%
- Cost/time: Kaggle/PC 6000-step pair ~1.5h, $0
- Lane: mechanism/architecture
- Why it matters: see design below; clears gate by predicted gap / major-lane closure, not queue filler.

## Design
Decouple erase and write gates in delta rule vs champion ghost control, exact bytes/state, ablation+shuffled gate controls. PROMOTE>+0.01 PASS>+0.0235 KILL<=-0.01. Published core (GDN-2); pure ternary ghost integration ours. Revolutionary hunt top3. Note 294 prior spec - driver must check not duplicate/killed axis before build.

Recipe lock (Thomas Dec27, 430 PASS +0.032): KD T=1, alpha0.5, loss 0.5CE+0.5KL, all KD arms incl. control; no T rescue.
Runner build + VERIFY_ONLY owed before launch; bands locked as above, no rescue variants under this number.
