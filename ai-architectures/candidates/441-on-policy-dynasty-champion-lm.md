# 441 ON-POLICY DYNASTY
ASSIGNED Dec 26, 2026 ~23:00 EST per Thomas: move all most potentially good ideas up. Impact-gate audit upside x odds. Champion dynastyghost384 2.9416/2.8964 stands; falsifier-first, cannot crown unless spec amended pre-launch.
WHY 441 not 440: 440 decoupled erase/write gates duplicates candidate 294 (candidates/294-gdn2-decoupled-erase-write-lm.md), KILLED Dec 17 gap -0.2615, axis closed. 441 is the refill.
SPEC FLESHED OUT PRE-LAUNCH Dec 27, 2026 ~01:55 EST (below, bands locked as assigned; runner kaggle/kernel-441-kaggle/run_441_kaggle.py, Andrew slot freed by 429).

## Impact gate statement
- Predicted gap: +0.03 (range -0.01..+0.05)
- P(pass): ~30%
- Cost/time: Kaggle 6000-step pair, seed0 ~1.6-1.9h from start, full ~3.2-3.8h if PROMOTE, $0
- Lane: dynasty/data
- Why it matters: see design below; clears gate by predicted gap / major-lane closure, not queue filler.

## Design
Student trains on own distribution, frozen champion grades every token, vs standard dynasty control matched steps/bytes. PROMOTE>+0.01 PASS>+0.0235 KILL<=+0.01. Widest variance; attacks exposure bias dynasty cannot see. Revolutionary hunt top5.

Recipe lock (Thomas Dec27, 430 PASS +0.032): KD T=1, alpha0.5, loss 0.5CE+0.5KL, all KD arms incl. control; no T rescue.
Runner build + VERIFY_ONLY owed before launch; bands locked as above, no rescue variants under this number.

## Arms (per seed, identical student init/batches/steps/bytes/state)
- Treatment onpolicy384: exact champion shape/ledger (d384 H6 dk32 dv64 10blk ternary SwiGLU h528, params 12,486,000, stored ledger 3,443,486B, state 122,880), 6000 steps WSD warmup200 stable5400 cooldown6000, batch32 seq256, AdamW lr2.5e-3 wd0.01 locked, NO probe (recipe axes closed 421/422/423/430). DAgger-style on-policy, cheap + exact: each step (1) no-grad student forward (eager raw, disclosed) on the real batch; (2) sample tokens from the student distribution at temperature 1.0, seeded Gumbel-max RNG (sample seed = 442000+seed*100000+step); (3) build corrupted input replacing an exact-count 25% of eligible input positions t>=1 (2040/8160 per batch; seeded mask, mask seed = 441000+step, SAME mask schedule both training seeds; sampled token at position t drawn from student logits at t-1, i.e. the student's own prediction for that position; pos0 never replaced, realized rate 2040/8192=0.24902 of all positions) with the student's own sampled tokens; (4) train on the corrupted context, loss 0.5CE(real next token)+0.5KL(T=1 vs frozen teacher evaluated on the SAME corrupted context). Teacher grades student's own-distribution contexts every token.
- Control dyn384: identical everything, standard dynasty on real WT2 batches, loss 0.5CE+0.5KL(T=1 vs frozen teacher on real context). Only the training-context distribution differs.
- KD teacher both arms: frozen 414 checkpoint, seed-matched, hash-gated sha256 fail-closed (andyrew09/arch-424-ckpts; 419 ckpt not in Andrew dataset; 414 is the dynasty teacher used by 424/426/429/430 — disclosed; failure = VOID, no substitute).
- Ship-raw val64 + tail64 (snaps 4800..6000 step200) recorded both arms/seeds; tail64 primary. Checkpoints + raw latents both arms/seeds.

## Engagement (recorded; ENGAGEMENT-FAIL recorded alongside verdict, bands unchanged)
- Realized replacement rate (exact-count by construction, recorded per step, mean in headline/summary).
- Mean student-teacher KL on corrupted vs clean contexts, first 1000 treatment steps: corrupted must exceed clean or ENGAGEMENT-FAIL. Clean KL uses the no-grad clean student logits + one extra teacher forward on the clean batch, steps <1000 only (charged in timing).
- Sampled-token match rate vs real token: masked positions and all eligible positions, recorded.

## Bands (pre-registered, do not move; falsifier at 6000)
Gap = dyn384 tail64 - onpolicy384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 pair in-leg (elapsed guard SEED1_TIME_BUDGET_S=18000, 5h quota guard — wider than 430's 14400/4h because treatment pays an extra no-grad student forward + teacher on corrupted context, plus clean-teacher forward first 1000 steps; guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs treatment tail64 mean <= 3.1730 (same abs cap as 430; 430 temp1 mean was 3.1190) + gates both seeds. Else KILLED-BY-BAND.
- KILL gap0 <= +0.01.
- Crown: none possible at 6000 steps; cannot crown champion 419 dynastyghost384 2.9416.

## Gates
Leak 0 both arms (teacher leak-checked at load); packed/materialized match; coded saving >=8% (cap entropy-noise disclosed-not-gated, 430 precedent); ledger/init/batch identity both arms; T=1/alpha0.5/lr/wd asserted fail-closed in runner verify; on-policy mask exact-count/deterministic/pos0-clean and sampled-token alignment asserted in verify; smoke exercises the exact corrupted path (replacement rate, match rate, clean vs corrupted KL recorded) before headline. Shuffled-scale recorded-not-gated (mirrors 430). Summary JSON proof-441-summary.json (results/proof-441-summary.json on collection) with verdict_spec mirroring 430 structure (candidate_arm onpolicy384, control dyn384 band 0.0235, metric tail_val_ppl, absolute 3.1730, kill_gap_le 0.01, promote/pass fields, second_seed_owed logic).

## Runner / cost / ETA
Clone kaggle/kernel-430-kaggle -> kaggle/kernel-441-kaggle/run_441_kaggle.py (md5 39d8fe8c at build); scaffolding reused, arms/loss/engagement adapted. Kernel andyrew09/arch-441-onpolicy, datasets andyrew09/arch-lab + andyrew09/arch-424-ckpts, GPU+internet, private. CPU verify: VM has no torch (430 precedent), so py_compile + AST + pure-logic exec of the pre-torch head (verdict/engagement/kd_coeff/verdict_spec/arm recipes) + diff audit vs 430; VERIFY_ONLY/smoke run in-kernel before headline (bench_compile has no teacher resident, 430 lineage, so it prices plain-CE compile sanity; on-policy path is smoke-exercised exact-path). Timing: 430 ~0.37s/step with teacher; treatment est ~0.55-0.70s/step (extra no-grad student fwd), control ~0.37; seed0 pair est ~1.6-1.9h from start incl verify/finalize, full ~3.2-3.8h if PROMOTE, plus Kaggle queue wait. Quota guard before push: arch-tick spend --est 0 --kaggle-hours 5 --kaggle-account andrew must exit 0; log push in logs/kaggle-queue-timing.md + logs/kaggle-active.txt. Cost $0 AWS, no PC.
Novelty honest: on-policy/DAgger-style correction is published; ours is pricing it inside the exact ternary DeltaNet ghost dynasty recipe. Born-again distillation published; iterated dynasty compounding is ours.
