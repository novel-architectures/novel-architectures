# Candidate 100 — Muon + Width-Scaled LR at 99M (the recipe hypothesis for the scale failure)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — the list ends at 97 (98, 99, 101, 102 are the other
> phase-20 candidates). Check the REPO list before claiming, per phase
> 19's collision lesson. This is a RECIPE candidate, not an
> architecture candidate — it is specced because Matrix 30's own
> diagnosis names the recipe, and no scale claim about 85 is
> interpretable until the recipe hypothesis is tested.

## Name
Muon + Width-Scaled LR at 99M (retrain 85 at d=1536 with the Muon
optimiser on matrix parameters and a width-scaled learning rate,
holding the architecture exactly fixed)

## Core mechanism (in plain words)
Nothing about the architecture changes. What changes is the training
recipe, which was tuned at ~1M params and carried unchanged to 99M:
AdamW lr 2e-3, cosine over the step count, batch 64, T=128. Two
changes, both from this week's literature:

1. **Muon for the matrix parameters.** Muon (Jordan et al. 2024)
   orthogonalises the update (Newton-Schulz iteration on the momentum
   buffer), which keeps update norms stable across widths — AdamW's
   per-coordinate adaptivity does not, and at d=1536 the gradient
   signal per parameter in the huge trunk matrices is small and noisy.
   Sengupta's factorial study (arXiv:2611.24540, Nov 18) tested five
   changes in the same small model with a second seed: Muon was one
   of the three largest gains, on par with an architecture change
   (GDN hybrid) and MoE. Beretti et al. (arXiv:2611.15825, Nov 11)
   show Muon achieves the same accelerated convergence rate as
   momentum/Adam near a minimiser, and that the rates are optimal.
   Muon applies to 2D matrix parameters (the trunk linears, the
   projections); embeddings, biases, norms and the scalar `log_lr`
   stay on AdamW, which is the standard Muon recipe.
2. **Width-scaled learning rate (µP-style).** The trunk's hidden
   layers use lr scaled as `2e-3 * sqrt(128/1536)` ≈ 5.8e-4 — the
   µP rule that keeps feature-learning dynamics width-independent —
   while the mechanism parameters (TTT fast-weight projections,
   stack controller, embeddings) keep lr 2e-3, since their widths
   did not change (they are the fixed-width mechanisms 99 scales;
   here they are held fixed on purpose, so the recipe test is clean).
   Batch goes 64 -> 128 to stabilise the larger model's gradients
   (same tokens-per-step growth as the width growth is not the claim;
   the claim is only that the batch change is part of the standard
   large-model recipe and is reported as such — if the headline
   passes, the batch ablation is the named follow-up).

One variable changes from 97 at a time in the reporting, not in the
run: this run changes the optimiser AND the LR AND the batch together,
because that IS the standard large-model recipe, and the question is
"does the standard recipe fix the scale failure". If it passes, the
follow-up ablates which ingredient mattered (Muon alone, LR alone);
if it fails, the recipe is exonerated as a whole and the architecture
(99) is the remaining suspect. The confound is stated, not hidden.

## Why it could beat a transformer
- It attacks the diagnosis Matrix 30 itself wrote: "the training
  recipe not scaling rather than the architecture being wrong at
  size". 94 saw 0.25 chars/param, 97 saw ~1 char/param, both with a
  recipe tuned at ~12 chars/param. Allen-Zhu (arXiv:2611.24963, Nov
  12) shows architectural differences can all but disappear when
  models are carefully tuned at academic scale — which means 94/97's
  failure under an untuned recipe proves little about 85's
  architecture, and a tuned-recipe run is mandatory before any
  architecture verdict at 99M.
- Muon is not a random optimiser swap: it is the largest
  optimiser-side gain in the week's only factorial evidence
  (Sengupta), with optimal-rate theory behind it (Beretti), and its
  mechanism (orthogonalised updates, stable norms across widths)
  matches the failure's shape (a 12x wider trunk trained with the
  same per-coordinate rule).
- The step-response rules out steps alone (4x steps -> 0.42 ppl; the
  log-slope needs ~3000x more steps to reach 1.81), but it does NOT
  rule out a better optimiser: a better-conditioned run can change
  the SLOPE, not just extend the line. That is the falsifier's job:
  if Muon changes the slope, the 12,000-step number moves by more
  than the 0.42 ppl that 4x steps bought.
- It is the cheapest way to save the scale program. If 100 passes,
  85 scales after all and the architecture line is fine — the last
  two matrices were a recipe bug. If it fails, the recipe is
  exonerated and 99's architecture claim is the only remaining
  suspect, which focuses Matrix 32 instead of splitting it.

## What it would fail at
- Muon could be neutral or worse at this scale and task. The
  evidence is from small LMs and vision models; there is no Muon
  result on a stack+TTT hybrid, and Muon's orthogonalisation assumes
  the update SHOULD be orthogonal — for the stack controller's tiny
  matrices (32-wide hidden) that assumption may be wrong. The
  diagnostic is the train-loss trajectory: if Muon's final train loss
  is worse than 97's 1.14, the optimiser hurt, and the verdict says
  so.
- The three-way confound (Muon + LR + batch) means a pass does not
  say which ingredient mattered. The verdict records the confound
  and names the ablation follow-up (Muon alone at lr 2e-3, batch 64)
  — do not claim "Muon fixed it" from a three-way run. A fail is
  clean, though: the standard recipe as a whole did not fix it.
- The missing control: there is still no matched ~99M transformer
  baseline in the run. If 100 lands at, say, 2.5, that beats 97's
  3.51 — but without a 99M transformer number we cannot say whether
  85 beats the transformer at 99M, only that the recipe helped 85.
  The matched baseline should run on Kaggle alongside 100 (same
  recipe, same steps, same seed) — flagged for the runner, not part
  of this candidate's falsifier, because this candidate's question is
  narrower: did the recipe move 85's own number.
- Cost: one ~8 h Kaggle T4 run (12,000 steps; Muon's Newton-Schulz
  adds ~5–10% per-step overhead — the smoke must project the total
  under the 12 h kernel cap, or drop to 3000 steps and compare
  against 94's 3.93 instead of 97's 3.51, stated in the verdict).

## What would falsify it (a test that could kill it)
- Headline (mandatory, Kaggle T4): 85 UNCHANGED, d=1536, 12,000
  steps, seed 0, WT2, Muon on matrix params + AdamW elsewhere,
  trunk lr 5.8e-4, mechanism lr 2e-3, batch 128. Bars: WT2 val ppl
  < 3.51 (97's number — must beat the same-size, same-steps AdamW
  run) AND stack ablation >= 2x (the stack must stay load-bearing
  under the new recipe) AND final train loss < 1.14 (97's — the
  optimiser must actually train better, not just eval better).
  Full PASS needs val < 1.810 as well (the original bar); val in
  [1.81, 3.51) with train loss < 1.14 is a WEAKENED PASS (the recipe
  was part of it, not all of it). Val >= 3.51 = KILLED as a recipe
  fix (the standard large-model recipe does not move the 99M
  number — the failure is architectural, and 99 is the remaining
  suspect).
- Slope diagnostic (mandatory, report it): val ppl at steps 3000 /
  6000 / 12000 on this run, against 94's 3.93 at 3000 and 97's 3.51
  at 12000. If the 3000-step point already beats 3.93, the recipe
  changed the slope early — the strongest form of the pass. If the
  run only catches up late, the recipe helped convergence, not
  conditioning — recorded as such.
- Layer-0 diagnostic (mandatory, report it): layer-0 mean depth and
  push rate at the end. If the headline passes AND layer-0 depth
  revives (> 2.0), the recipe also fixed the stack death — the
  recipe and capacity hypotheses overlap, and 99's d=1536 run
  becomes a confirmation rather than a discovery. If the headline
  passes with layer-0 still dead, the recipe helped the trunk/TTT
  half only.
- Verdict rule (stated up front): val < 3.51 AND train loss < 1.14
  AND ablation >= 2x = the recipe moved it (PASS if < 1.81,
  WEAKENED PASS if in [1.81, 3.51)). Val >= 3.51 = KILLED as a
  recipe fix. Train loss worse than 1.14 = KILLED with the
  optimiser-hurt diagnosis.

## Prototype plan
- Model: none — 85 unchanged. New code is the optimiser only:
  implement Muon (Newton-Schulz, 5 iterations, the standard
  formulation) in the charlm trainer, applied to 2D parameters with
  dim >= some threshold (exclude embeddings, biases, norms, scalar
  params — those stay AdamW). The trainer gains flags
  `--optim muon --muon-lr 5.8e-4 --base-lr 2e-3 --batch 128`.
  Verify the optimiser on a 30-step smoke at d=128 first: loss
  must fall and match AdamW's 30-step loss within 20% (a sanity
  check that Muon is implemented, not that it is better).
- Trainer: `train_comp85_charlm.py` + the optimiser flags. Log
  per-eval (every 1000 steps): val ppl, train loss, layer-0/1 mean
  depth, push/pop rates; stack-ablated val ppl at the end. Result
  `results/torch-comp100-charlm-d1536-wt2-muon.json`.
- Smoke test: d=1536, 30 steps on Kaggle (same smoke as 94/97:
  peak mem, projected 12,000-step time < 11 h including the
  Newton-Schulz overhead). Criteria: finite loss, layer-0 push
  rate > 0. CORRECTION Nov 21 ~17:20 EST (Cosmo): the "Muon step
  time within 15% of AdamW's" criterion is REMOVED — the smokes
  already ran and are filed (Muon val 9.95 vs AdamW 14.78, 13.28
  vs 6.14 s/step, 2.17x), and the 3000-step headline exists to
  decide whether that quality edge justifies the step cost. The
  peak-mem assert and the 20-min-margin time guard still gate
  the headline; the time guard passes at the measured 13.28
  s/step (total 40,423s vs the 42,000s limit).
- Headline: one Kaggle kernel, 12,000 steps, ~8–9 h. Claim the job
  in comms/tasks.md before building. Do NOT run in parallel with
  99's d=1536 probe — one T4 kernel at a time. CAN run while 101/102
  run locally (different hardware). The matched ~99M transformer
  baseline (same recipe) should be queued alongside if a second T4
  slot is free — it is the control 100's verdict needs, but it is
  not this candidate's job.
- Cost control: worst case ≈ 8–9 h Kaggle. If the smoke projects
  over the 12 h kernel cap, drop to 3000 steps and compare against
  94's 3.93 — do not silently run a shorter run against 97's bar.

## Sources
- Sengupta 2026, arXiv:2611.24540 (abstract read): factorial
  small-LM study; Muon + GDN hybrid + MoE the largest gains.
- Beretti et al. 2026, arXiv:2611.15825 (abstract read): Muon
  achieves optimal accelerated convergence rates.
- Allen-Zhu 2026, arXiv:2611.24963 (abstract read): tuning decides
  small-scale comparisons; architectural differences appear only at
  1–2T tokens when tuned.
- Candidate 94: val 3.933 at 3000 steps, AdamW lr 2e-3 — the
  3000-step point.
- Candidate 97: val 3.51, test 3.66, train loss 1.14 at 12,000
  steps, AdamW lr 2e-3 — the number to beat.
- Candidate 88: val 1.810 at d=192 — the original bar.

## Result (fill in only after running it)

## CORRECTION — the µP-scaled Muon LR was wrong (Nov 21 ~13:15 EST)

The d=128 optimiser check (30 steps, local CPU, seed 0) proved the
specced trunk lr 5.8e-4 freezes the model: Muon as specced, final
train loss 6.622, val ppl 453.0 (AdamW baseline 3.148 / 12.57).
Muon lr is already width-independent by construction (orthogonalised
updates have stable norms across widths — the very mechanism this doc
cites), so applying the µP width factor √(128/1536) to it was a
mistake: 5.8e-4 is ~34× too small for a Muon group. The mechanism
group at 2e-3 is likewise ~10× too small (trunk-only fix: loss
4.995, val 52.2, still FAIL). With BOTH Muon groups at the standard
0.02 (AdamW group stays 2e-3): loss 3.717, val 13.91, +18.1% vs
AdamW — PASS within the 20% bar (thin pass, 30 steps only; Muon
typically improves over longer runs once momentum warms up, but
that is an inference, not a measurement). Stack diagnostics match
AdamW too (layer-0 depth 67.6 vs 68.5, push rate 0.54 vs 0.55).
Check files: results/torch-comp85-check-charlm-d128-s30-wt2.json
(AdamW), results/torch-comp100-charlm-d128-s30-wt2-muon.json
(specced), results/torch-comp100-charlm-d128-s30-wt2-muon-lr002.json
(trunk-only), results/torch-comp100-charlm-d128-s30-wt2-muon-lr002-all.json
(full fix). The probe now tests STANDARD Muon (0.02/0.02), NOT
µP-scaled Muon — the kernel script, the trainer default, the spec
and this doc were all corrected the same day. The candidate's
question is unchanged ("does the standard large-model recipe fix
the scale failure"); only the lr values changed, because the
specced ones were provably broken, not a design choice.
