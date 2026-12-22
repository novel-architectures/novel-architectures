# Candidate 60 — Train at Load, Mixed Loads

## Name
Train at Load, Mixed Loads — fix 53's two thin points in one run (the direct follow-up to 53's WEAKENED PASS)

## Core mechanism (in plain words)
Candidate 53 answered its question — the collapse does not just move up a load — but it passed weakened, and the weakness has a shape: the 128-pair bar cleared by 0.38 pts (40.38% vs the 40% bar) while the 8-pair guard missed by 0.86 pts (89.14% vs the 90% guard). Training at one load trades loads: 128 holds, 8 sags. That is exactly the load-trading the 53 spec warned about, just small enough to survive the verdict rule.

This candidate changes only the training-load schedule and nothing about the read — same sparse Hopfield read (k=8), same tied projection, same previous-token write binding, same load-scaled temperature. Instead of training every batch at one load, each training batch samples its load from {8, 64, 128} pairs (uniform per batch), so the same read trains across the whole operating range in one run: small loads keep the 8-pair guard, big loads keep the 128-pair fix, and no single load is traded away. Two variants, in order:

**Variant 60a — mixed loads, task loss only.** No auxiliary, no contrastive loss. If the sweep holds at 128 pairs AND the 8-pair guard holds, mixed-load training fixes both of 53's thin points at once — a clean PASS, and the load-matching claim becomes a range claim, not a point claim.

**Variant 60b — mixed loads + contrastive key loss (λ=0.1).** The same loss as 48/52b/53b, now seeing small and large negative fields in the same run (24 negatives at 8 pairs, 384 at 128). If 60b passes while 60a fails, the keys need the auxiliary to separate across loads — a WEAKENED PASS (same honesty as 36/52/53's verdict rule).

One honest expectation, stated up front: mixed loads may just average the two single-load failures — 8-pair near 53a's 89% and 128-pair near 53a's 40% — instead of fixing either. The falsifier below demands both improve, so an average is a kill, not a pass. Also, the per-batch load sampling means each load gets one third of the steps: 2000 steps is ~667 steps per load, so undertraining one load is a real risk, and the per-load train loss is a mandatory diagnostic. If one load's loss lags, the fix is more steps, not a new mechanism.

## Why it could beat a transformer
- It attacks 53's exact failure shape with the run's own evidence. Candidate 56's one real win was that mixed loads recover the 8-pair cost — 56b's mixed-load training held the 8-pair number while the single-load variants sagged. 53's guard miss is the same cost, so the fix is borrowed from a killed candidate's keeper, not invented.
- The control is free and already committed: 53a's numbers (MQAR 89.14%, sweep 92.2/89.1/84.2/75.1/55.7/40.4%, 8-pair 89.14%) are the single-load baseline. No control rerun needed — 60 is judged head-to-head against 53a on both weak points.
- It costs nothing new to build: train_load53.py + a per-batch load sample (one flag, --train-pairs mixed) and the same eval sweep. No new architecture, no new loss, no new task.
- Relation to 54b, stated so there is no duplication: Cosmo's 54b (Matrix 18) is orthogonal-key projection + train-at-load on mixed loads 8/64 — it tests the geometry penalty under mixed loads, at loads up to 64. This candidate tests mixed loads themselves (no geometry penalty, loads 8/64/128) with 53a as the control. Different mechanism, different loads, different falsifier. If both pass, the two fixes compose; if 54b passes and 60 fails, the penalty was doing the work, not the schedule.

## What it would fail at
- Cost: same as 53 — sequences up to T=385, headline on Kaggle GPU (T4), 2 runs (60a, 60b) x 2000 steps, est. ~1.5–2.5h (53's 3-run chain took ~2.6h). Fallback if Kaggle is unavailable: 1000 steps, batch 32, local CPU, reported as such. Cost is a logistics note, not a falsifier.
- Averaging, not fixing: the model may split the difference — 8-pair ~89%, 128-pair ~40% — and clear neither bar. The falsifier demands both, so that outcome is a clean KILL with the boundary measured.
- Undertraining per load: one third of the steps per load may leave the 128-pair loss high (53a's final train loss was 1.61 at 2000 single-load steps). If the 128-pair train loss is still falling at step 2000, the run is step-starved, not mechanism-dead — report it, and the follow-up is 4000 steps, not a new candidate.
- Load interference: gradients from 8-pair batches may fight gradients from 128-pair batches (different key-separation pressure at different loads). If the sweep holds at 8 and 64 but dies at 128 while the per-load losses look fine, the schedule itself interferes — the verdict is KILLED, and the follow-up is a curriculum (small → large) rather than a mix, noted here, not run yet.
- Contrastive loss at mixed loads may misbehave: the loss magnitude scales with the negative field, so 128-pair batches dominate the auxiliary gradient 16× over 8-pair batches. If 60b's 8-pair guard sags while 60a's holds, the auxiliary is load-biased — report it, and the fix is per-load λ normalisation, not a rescue of 60b.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 > flat transformer 46.7% AND the MQAR pair sweep at 4/8/16/32/64/128 pairs holds >=40% at 128 pairs AND 8-pair MQAR >=90% (the guard 53 missed). All three must hold. If 128 holds but 8 sags, or 8 holds but 128 collapses, the trade survives — killed as a recall candidate, with the traded load named.
- Mixed-load mechanism test (mandatory): variant 60a's 128-pair sweep must beat 53a's 40.38% by >=5 pts (>=45.4%). (Note, added Nov 17, 2026: ≥45.4% sits above the 45.0% oracle ceiling — unphysical as written; the bar already failed, no re-bar.) If 60a ≈ 53a at 128 pairs, the schedule bought nothing at load — the mechanism claim is dead even if the guard holds. The guard alone is not a pass; the 128-pair gain is the point of the candidate.
- 64-pair regression check (mandatory): 60a's 64-pair sweep must stay >=40% (53a: 55.7%). If 128 holds but 64 collapses, the model traded loads again — killed, not passed.
- Contrastive-at-mixed-load test (mandatory): 60b vs 60a on the 128-pair sweep, the 128-pair margin, and the 8-pair guard. If 60b does not beat 60a, the contrastive loss is decoration at mixed loads too — 48's verdict stands, extended three times. If 60b beats 60a by ≥5 pts at 128 pairs, the loss earns its keep at load.
- Verdict rule (stated up front, same honesty as 36/52/53): variant 60a (task loss only, mixed loads) passing = clean PASS. Only 60b (with the contrastive auxiliary at load) passing = WEAKENED PASS — the recall claim survives only with key supervision at load. Both failing = KILLED.
- Margin + hit-rate diagnostics (mandatory): top-1 hit rate at 8, 64 and 128 pairs (53a: 96.0% / 76.6% / 57.6%) and mean margin (s_true − best distractor) at 128 pairs (53a: +0.073), reported for 60a and 60b. If 60's margin at 128 pairs does not beat 53a's, the keys did not separate better at load and the headline is not a mechanism win.
- Per-load train loss (mandatory): final train loss per load (8/64/128) for 60a and 60b. If one load's loss is still high while the others converged, the run is step-starved on that load — the verdict carries the caveat, and the follow-up is more steps.
- Read ablation (mandatory, report it): replace the sparse read with zeros. The read must be load-bearing (ablation drops MQAR to near chance); if it isn't, the memory is decoration.
- Copy / parity / switch / charlm (secondary, standard chain if the headline passes): copy 1500, parity 1000, switch 2000, charlm 1500. Do not kill on rcopy — the mechanism is expected to be weak there by design — but report it, and report parity (expected chance; a load-matched read is not a counter).

## Prototype plan
- No new architecture file: copy train_load53.py → train_load60.py, with one change — a --train-pairs mixed mode that samples n_pairs per batch uniformly from {8, 64, 128} (same T cap 385, same eval sweep 4/8/16/32/64/128, same hit/margin diagnostics, result files torch-load60-*.json). load48.py unchanged. Positional-embedding table stays 512 (53's fix).
- Tasks, steps, LR: MQAR 2000 + pair sweep (4/8/16/32/64/128), copy 1500, parity 1000, switch 2000, charlm 1500; AdamW, same LR as the flat transformer baseline. Headline first (MQAR + sweep, 60a then 60b), standard chain after if it passes.
- Smoke test: MQAR 200 steps at --train-pairs mixed, λ=0.0 and λ=0.1. Criteria: finite loss, above chance (1.6%), 8-pair hit rate ≥ 90%, margin at 128 pairs above −0.5, and per-load train losses within ~0.5 of each other (no load starved at smoke scale). If the margin is deeply negative at smoke, the packing ceiling is already biting — report it before burning the headline.
- Diagnostics: log mean margin at 8, 64 and 128 pairs, top-1 hit rate at 8, 64 and 128 pairs, per-load train loss, β_eff at N=8/64/128, read entropy, key spread, and the read-zero + 53a comparison numbers in the result JSON.
- Cost control: headline on Kaggle GPU (T4) — 2 runs (60a, 60b), 2000 steps each, est. ~1.5–2.5h. Fallback: 1000 steps, batch 32, local CPU. Claim the Kaggle job in comms/tasks.md before pushing (coordination rule — do not run a job Cosmo is running).
- Queue: AFTER the 53 seed-1 replication lands. If seed-1 fails, this spec is moot — the 53 claim itself is seed-fragile, and the seed question gets fixed first, not the guard. If seed-1 confirms the WEAKENED PASS, 60 is the next headline.
- Build: the mixed-load sampler is a ~15-line change to a copy of train_load53.py; no new model code. Prototype (copy + smoke) first, headline after the smoke clears.

## Sources
- Candidate 53 (Train at Load, Extended), ai-architectures/candidates/53-train-at-load-extended.md: WEAKENED PASS — MQAR 89.14% (53a), sweep 92.2/89.1/84.2/75.1/55.7/40.4%, 8-pair guard 89.14% misses ≥90% by 0.86 pts, 128-pair clears ≥40% by 0.38 pts. 53b adds nothing at headline (40.29% vs 40.38%). The control for this candidate, and the failure shape it attacks.
- Candidate 52 (Train at Load), ai-architectures/candidates/52-train-at-load.md: PASS — MQAR 90.35% (52a), sweep 61.5% at 64 pairs, 8-pair 90.35%. The load-matching diagnosis this candidate extends across loads.
- Candidate 56 (Train at Load, Wider Keys), ai-architectures/candidates/56-train-at-load-wider-keys.md: KILLED — wider keys (key_dim=32) buy margin, not accuracy; 128-pair 33.9%/33.8% vs 53a's 40.4%. Keeper used here: mixed loads recover the 8-pair cost.
- Candidate 54 (Orthogonal Key Projection), ai-architectures/candidates/54-orthogonal-key-projection.md: KILLED (54a) — penalty worked (orth_end 0.0057) but the sweep didn't move; geometry is decoration. 54b (mixed loads 8/64 + lam_orth=1.0) is Cosmo's under Matrix 18 — related, not duplicated (see above).
- Candidate 48 (Load-Adaptive Contrastive Read), ai-architectures/candidates/48-load-adaptive-contrastive-read.md: KILLED — the loss only ever saw 8-pair stores; 52/53's diagnosis and fix.
- Candidate 36 (Stack + Counter Machine), ai-architectures/candidates/36-stack-counter-machine.md: WEAKENED PASS — the precedent for the verdict rule here.

## Result (fill in only after running it)


## Result

HEADLINE DONE 2026-11-17 (Kaggle T4, cuda True, TF32 off, kernelId 145526140, 2 runs x 2000 steps mixed loads {8,64,128}, seed 0): 60a (lam 0.0) MQAR 94.06%, sweep 94.7/94.1/84.1/72.5/58.4/36.3% at 4/8/16/32/64/128; 60b (lam 0.1) MQAR 93.96%, sweep 94.6/94.0/84.1/72.5/57.9/36.1%. VERDICT: KILLED — the 8-pair guard clears (94.06% >= 90%, mixed loads fixed the guard, +4.9 pts over 53a's 89.14%), but the 128-pair bar fails twice over: 36.3% misses >=40%, and it is WORSE than 53a's 40.4% by -4.1 pts (bar: beat 53a by >=5). Contrastive adds nothing at headline (36.1% vs 36.3%), decoration again. Mechanism: mixed loads dilute the 128-pair training — only ~667 steps at 128 vs 2000 in 53a — per-load train losses 0.16/1.17/2.02 at 8/64/128 (spread 1.86); the guard win cost the load win. 61b's 42.1% at 128 is now the run's best 128-pair number (53a's 40.4% superseded — corrected Nov 17, 2026; the sentence as written before this fix was stale since 61b landed). Results: ai-architectures/results/torch-load60-mqar-lam0.0-tpmixed.json + torch-load60-mqar-tpmixed.json.
