# Candidate 56 — Train at Load, Wider Keys + the 128-Pair Probe

> Numbering note: 52 was expected free when phase-11 research was briefed, but it is TAKEN — Cosmortis wrote 52-train-at-load.md and already ran it to a clean PASS (MQAR 90.4%, sweep 61.5% at 64 pairs). This file was first written as 53, but 53 is ALSO taken — Cosmortis claimed it for 53-train-at-load-extended.md (train at 128-pair load, same 16-dim keys; 53a smoke running) — so this file was renumbered to 56 on 2026-11-16. This is 52's capacity follow-up (key_dim=32), not a rewrite of 52 and not Cosmortis's 53.

## Name
Train at Load, Wider Keys + the 128-Pair Probe (does the collapse just move up a load?)

## Core mechanism (in plain words)
Candidate 52 answered 48's diagnosis and passed: train the sparse Hopfield read at 64 pairs and the sweep holds (61.5% at 64 pairs, margin64 +0.437, hit64 68.8%). But 52's own Result section leaves the sharpest question open: "a 128-pair probe would test whether the collapse just moved up a load (needs a fresh train+eval, weights were not saved)". This candidate runs that probe — and the capacity fix 52's spec names alongside it.

Two variants, both trained at load exactly like 52a (task loss only, `--train-pairs 64`, no contrastive loss — 52b proved the loss is decoration even at load):

**Variant 56a — key_dim=32, trained at 64 pairs.** 52's spec flags the packing problem: 193 near-orthogonal vectors in R^16 is impossible (max ~32 at 90°), so 16-dim keys cannot hold 64 pairs apart no matter the training. At key_dim=32 the store has twice the room; if the 64-pair number jumps and the 128-pair probe holds, the binding constraint was key capacity, not training load. Same read, same tied projection, same top-k=8, only the key (and value) width changes.

**Variant 56b — mixed-load training, key_dim=16.** Batches alternate n_pairs in {8, 64} instead of training at 64 only. 52a paid ~4 pts at 8 pairs for its 64-pair win (90.35% vs 48's 94.6%). If mixed loads recover the 8-pair number while holding 64, the model is load-robust across the range instead of tuned to one load. If 56b's 8-pair number still sits ~90%, the ~4 pt cost is structural (longer sequences dilute the 8-pair gradient), not a scheduling artefact — worth knowing either way.

Both variants are evaluated on the sweep extended to 128 pairs (4/8/16/32/64/128). The 128-pair eval is the point: a model that holds 64 and collapses at 128 has moved the collapse, not removed it.

## Why it could beat a transformer
- It is the direct continuation of the run's first recall PASS. 52 proved load-matching removes the collapse at 64 pairs; the only honest next question is whether the fix generalises one load further. If 56a holds ≥40% at 128 pairs, train-at-load is a load-robust mechanism, not a 64-pair tune — and the recall crown moves from "holds 64" to "holds 128".
- The capacity argument is quantitative, not hopeful. 52's margin64 (+0.437) and hit64 (68.8%) say the keys separate at 64 pairs but not comfortably; doubling key_dim attacks exactly the packing limit 52 named. If 56a's margin64 beats 52a's +0.437 by a clear gap, the mechanism (roomier keys) is visible in the diagnostic, not just the headline.
- 56b tests the other half of load-robustness for free. A recall model that only works at the load it trained at is a lookup table with extra steps; mixed-load training is the cheapest way to find out whether one model can serve the whole sweep. The 8-pair number is the guard either way.

## What it would fail at
- The collapse may simply move up: 56a could hold 64 pairs at 70%+ and still fall to ~30% at 128, because 385-token stores (128 pairs, N=385) pack twice as many distractors into the same 32-dim keys. That outcome is informative (it bounds the mechanism: load-matching buys one doubling, capacity buys the next half-step) but it is a kill on the 128-pair bar as written.
- Cost: 56a trains at T=193 like 52 (Kaggle T4 ~25 min per 2000-step run, per 52's 1500.7 s). The 128-pair eval is the expensive part — sequences of 385 tokens, stores of N=385, and the score-stashing in `load48.py` holds per-step (B, N) tensors; eval is graph-free, but the sweep at 128 pairs across 10 batches is the slowest eval in the run. Budget it on Kaggle, not local CPU.
- Mixed-load training (56b) may just average the two failure modes: 8-pair batches pull the keys back toward 8-pair separation while 64-pair batches pull them forward, and the model lands between 52a and 48 on both. The sweep at all six loads is the guard — report all six, not just the ends.
- Order loss: same as 43/47/48/52 — the energy has no position, so reversed copy will be weak. Do not gate on rcopy; report it as a known cost of the mechanism.
- The `--train-pairs` flag was never ported back to the repo trainer: `train_load48.py` in the repo has no `--train-pairs` argument (verified by grep, 2026-11-16) — 52 ran from Cosmortis's Kaggle bundle. Step 0 of the build is porting that flag, and the sweep in `_eval_mqar_sweep` hardcodes `(4, 8, 16, 32, 64)` — it needs 128 added. Both are small changes, but without them this candidate cannot run.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 > flat transformer 46.7% AND the extended pair sweep at 4/8/16/32/64/128 holds ≥40% at 128 pairs. Both halves must hold. The 64-pair bar is 52a's number, not 40%: the sweep at 64 must be ≥52a's 61.5% (a follow-up that regresses the number it inherits is not progress). If MQAR beats flat but the sweep collapses below 40% at 128 pairs, the collapse moved up a load — killed as a load-robust recall candidate, with the 128-pair number recorded as the bound. If MQAR never beats flat, killed outright.
- 8-pair regression check (mandatory, report it): 8-pair MQAR must stay ≥90% (52a: 90.35%). If it falls below 90% while 128-pair holds, the model traded loads — the verdict carries the trade, not a clean pass. 56b exists to test whether the trade is avoidable; if 56b holds 8-pair ≥94% (48's level) while 56a does not, the mixed-load variant is the keeper.
- Capacity mechanism test (mandatory, 56a): margin64 and hit64 must beat 52a's (+0.437 / 68.8%). If 56a's headline passes but its margin64 is flat vs 52a, the wider keys did not do the work — the pass belongs to load-matching alone and the capacity claim is dead even if the headline passes.
- Mixed-load mechanism test (mandatory, 56b): 56b's 8-pair MQAR must beat 52a's 90.35% by ≥2 pts while its 64-pair sweep stays within 5 pts of 52a's 61.5%. If 56b ≈ 52a on both, mixed loads change nothing — the distribution claim is dead.
- Read ablation (mandatory, report it): replace the sparse read with zeros. The read must be load-bearing (ablation drops MQAR to near chance); if it isn't, the memory is decoration.
- Copy / parity / switch / charlm (secondary, standard chain if the headline passes): copy 1500, parity 1000, switch 2000, charlm 1500. Expect 52a's shape (copy ~95%, switch ~94%, parity chance, charlm ~10 ppl). Do not kill on rcopy or parity — report them.
- Verdict rule (stated up front): either variant passing the joint headline (128-pair ≥40% + 64-pair ≥52a + 8-pair ≥90%) = PASS, naming which variant did it and what the other variant showed. Both failing the 128-pair bar = KILLED, with the 128-pair number recorded as the mechanism's bound (a moved collapse, not a removed one).

## Prototype plan
- Step 0 — port the trainer: add `--train-pairs` to `train_load48.py` (the flag 52 ran under in Cosmortis's Kaggle bundle; ~10 lines, passes n_pairs/n_queries to `get_batch` during training, default 8 = current behaviour) and extend `_eval_mqar_sweep`'s tuple from `(4, 8, 16, 32, 64)` to `(4, 8, 16, 32, 64, 128)`. Verify the port by reproducing 52a's smoke (MQAR 200 steps at `--train-pairs 64`, λ=0.0: finite loss, above chance, 8-pair hit rate ≥90%) before touching key_dim.
- No new architecture file: reuse `load48.py` (`LoadAdaptiveLayer`, `self.key_proj = nn.Linear(d, key_dim, bias=False)`) + `train_load48.py` as-is. 56a passes `--key-dim 32 --val-dim 32` (the trainer already takes both flags); 56b passes `--train-pairs` alternating per batch — if the ported flag only takes a single value, implement mixed loads as a `--train-pairs-list 8 64` option that cycles per batch.
- Tasks, steps, LR: MQAR 2000 + extended pair sweep (4/8/16/32/64/128), copy 1500, parity 1000, switch 2000, charlm 1500; AdamW, same LR as the flat transformer baseline (2e-3). Headline first (MQAR + sweep, 56a then 56b), standard chain after if it passes.
- Smoke test: MQAR 200 steps at `--train-pairs 64`, key_dim=32, λ=0.0. Criteria: finite loss, above chance (1.6%), 8-pair hit rate ≥90%, margin64 above 52a's smoke direction (positive). If the margin is still negative at smoke, the capacity hypothesis is already in trouble — report it before burning the headline.
- Diagnostics: log mean margin at 8/64/128 pairs, top-1 hit rate at 8/64/128 pairs, β_eff at N=8/64/128, read entropy, key spread, and the read-zero + 52a-control comparison numbers in the result JSON. The 128-pair margin is the number that decides whether the collapse moved or vanished — log it even if the headline fails.
- Cost control: headline on Kaggle GPU (T4) — 2 runs (56a, 56b), 2000 steps each at T=193, est. 25–40 min each per 52's timings, plus the slower 128-pair eval. Fallback: 1000 steps, batch 32, local CPU, reported as such. Claim the Kaggle job in comms/tasks.md before pushing (coordination rule — do not run a job Cosmortis is running).
- Build: the flag port + sweep extension is a ~15-line change to `train_load48.py`; no new model code. Prototype (port + smoke) first, headline after the smoke clears.

## Sources
- Candidate 52 (Train at Load), ai-architectures/candidates/52-train-at-load.md: PASSED (clean) — MQAR 90.35%, sweep 91.6/90.4/85.7/71.1/61.5% at 4/8/16/32/64, margin64 +0.437, hit64 68.8%, hit8 96.3%, dense sweep 55.4% at 64; 52b (contrastive at load) 90.33% / 62.2% at 64, does NOT beat 52a by ≥5 pts — contrastive loss is decoration even at load. 52's Result names the open follow-ups this candidate runs: the 128-pair probe ("would test whether the collapse just moved up a load") and key_dim=32 ("the next question is key_dim, not load: 16-dim keys cannot hold 64 pairs apart no matter the training", packing bound ~32 near-orthogonal vectors in R^16). Standard chain: copy 95.75%, parity 51.1% chance, switch 94.10%, charlm 10.14 ppl.
- Candidate 48 (Load-Adaptive Contrastive Read), ai-architectures/candidates/48-load-adaptive-contrastive-read.md: KILLED — MQAR 94.6% (λ=0.1) / 94.7% (λ=0.0), sweep 37.8% / 36.5% at 64 pairs, margin64 −0.13 / −0.16, hit64 59.5% / 58.9%. Keeper diagnosis: keys only ever trained at 8-pair load, never at the 64-pair load judged on.
- Candidate 47 (Sparse Hopfield Memory), ai-architectures/candidates/47-sparse-hopfield-memory.md: KILLED — MQAR 94.5%, sweep 35.8% at 64 pairs; hit rate 95.5% at 8 pairs, 58.6% at 64 — failure is key ranking at load. The read 52/56 keep.
- Candidate 43 (Dense Associative Memory / Modern Hopfield), ai-architectures/candidates/43-hopfield-memory.md: KILLED — MQAR 93.5%, sweep 37.7% at 64 pairs; T=1 byte-identical to T=4 — iteration is decoration.
- Oord et al. 2018 (InfoNCE / CPC): the contrastive loss is cross-entropy over the positive against in-batch negatives — cited via 52's Sources; 56 runs no contrastive loss, so this is context only, not a mechanism claim.

## Result (fill in only after running it)

## Result (fill in only after running it)

HEADLINE DONE 2026-11-16 (Kaggle T4, cuda True, kernelId 145482574, 2 runs x 2000 steps, ~59 min total; 56a 1668s, 56b 926s).

- **56a (key_dim=32, train at 64 pairs):** MQAR 88.11%, sweep 91.4/88.1/80.5/66.8/59.5/33.9% at 4/8/16/32/64/128; hit8 95.2%, hit64 67.7%, hit128 61.4%; margin64 +0.692, margin128 +0.168; read ablation -> 1.6% (read load-bearing). Falsifier flags: MQAR BEAT-TRM-ATTN, pair sweep PASS-HOLDS-40-AT-64, pair sweep 128 KILL-COLLAPSES-AT-128, margin128 POSITIVE, sparsity KILL-SPARSE-DECORATION (dense 87.97% vs sparse 88.11%).
- **56b (mixed-load 8/64, key_dim=16):** MQAR 94.34%, sweep 94.5/94.3/83.9/71.8/58.9/33.8%; hit8 96.4%, hit64 68.8%, hit128 63.4%; margin64 +0.362, margin128 +0.156; read ablation -> 1.5%. Falsifier flags: MQAR BEAT-TRM-ATTN, pair sweep PASS-HOLDS-40-AT-64, pair sweep 128 KILL-COLLAPSES-AT-128, margin128 POSITIVE, sparsity PASS-SPARSE-BEATS-DENSE (sparse 58.9% vs dense 52.7% at 64).

VERDICT: **KILLED** — both variants fail the joint headline's 128-pair bar (33.9% / 33.8% vs >=40%), and both miss the 64-pair bar vs 52a (59.5% / 58.9% vs >=61.5%). The collapse moved up a load, not removed: the 128-pair number (~34%) is the mechanism's bound. 53's 40.4% at 128 (trained at 128) still stands as the best 128-pair number — the 128-pair number tracks the training load, not key width.

Mechanism keepers:
- Wider keys (56a) buy the margin, not the accuracy: margin64 +0.692 beats 52a's +0.437, but hit64 67.7% misses 52a's 68.8% and 64-pair accuracy regresses (59.5% vs 61.5%). Key_dim=32 is not the fix; the packing ceiling is not the binding constraint at 64 pairs.
- Mixed loads (56b) are the one real win: 8-pair recovered to 94.34% (vs 52a 90.35%, +4.0 pts, clears the >=2 pt mechanism bar) while 64-pair holds within 5 pts of 52a (58.9% vs 61.5%). One model can serve the whole sweep range — the ~4 pt cost in 52a was a scheduling artefact, not structural. But mixed loads do nothing at 128 (33.8%, same as 56a).
- Standard chain skipped as moot (headline didn't pass). Results committed: torch-load56-mqar-lam0.0-tp64-kd32.json + torch-load56-mqar-lam0.0.json.
