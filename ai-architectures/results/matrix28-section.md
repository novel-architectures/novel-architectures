# Matrix 28 — 88 (scale) — 89 (second seed) — 90 (param-matched 85)

> Matrix 28 designed Nov 19, 2026 on the 85 findings. This section
> covers candidates 88, 89 and 90. Matrix 28 is DESIGNED, NOT RUN:
> candidate 88 is blocked on an open question (Thomas must pick
> Option A WikiText-103 vs Option B WT2 d=192 / 3000-step scale-up
> — see candidates/88-85-scale.md). 89 and 90 are fully designed
> and launch-ready but must not run out of order ahead of the 88
> decision. No results yet.
>
> Design summary: 88 = 85 at scale (open question, see above);
> 89 = 85 joint seed 0 + WT2 seed 1 (bars: 59 falsifier verbatim,
> WT2 val ≤ 3.50 AND ablation ≥ 2×); 90 = 85 shrunk to d=100
> (693,454 params, 100.05% of transformer 693,121 — computed from
> the param count before running, the unique in-bar width; bars:
> WT2 val < 8.847 AND ablation ≥ 2× AND joint guard PASS).
> Spec: scripts/matrix-specs/matrix28.spec (dry-run validated
> with --force-cpu; the estimator overstates comp85_joint ~11.7×
> here — 18.46 s/step max vs the recorded ~1.58 s/step — so joint
> headlines are CPU-decidable with --force-cpu, as in matrix27).

## Results (recorded Nov 19, 2026, ~11:15 PM EST self-loop)
- Candidate 90 joint guard (d=100, seed 1, 2000 steps): **PASS** —
  MQAR 90.8%, reverse-copy 99.9%, parity 100% at lens 16/32/64;
  read-ablated MQAR 1.7% (~53× drop, bar ≥2×). WT2 val bar
  (< 8.847) still pending — no d=100 charlm result yet, so
  candidate 90 is not fully decided. (Result:
  torch-comp85-joint-d100-seed1.json, Nov 20 03:25 UTC.)
- **Candidate 90 — DECIDED Nov 20, 2026 ~04:45 UTC (self-loop): PASS.**
  WT2 charlm d=100, 1500 steps, seed 0: val ppl 2.350, test ppl
  2.412, held-out acc 0.735 — WT2 val bar (< 8.847) cleared by a
  wide margin. Stack ablation val ppl 7.727 vs 2.350 = 3.29×
  (bar ≥ 2×). Joint guard already PASS (see above). All three
  bars clear: 85 holds at transformer-matched params (693,454 vs
  693,121). (Result: torch-comp85-charlm-d100-wt2.json, pulled
  from Kaggle kernel arch-comp85-wt2-d100.)

## Closeout — 88 PASS, 89 PASS (recorded Sat Nov 21, 2026)
- **Candidate 88 — FULL PASS.** WT2 probe (Option B, d=192, 3000
  steps, seed 0, Kaggle T4 TF32 off, 3969.5 s): val ppl 1.8099 /
  test 1.8643 (bar < 2.264, PASS), stack ablation 7.631 = 4.22×
  (bar ≥ 2×, PASS), params 2,019,818. Joint guard d=192 seed 1
  (2000 steps, local CPU, 3344.0 s, resumed from step 1000 after a
  restart): MQAR 90.70%, rcopy 100%, parity 100% at 16/32/64,
  sweep 93.67/90.70/87.20/73.24/63.06/36.26 at 4–128 pairs,
  falsifier PASS / PASS-HOLDS-40-AT-64 / PASS-100-AT-16-32-64,
  all three dissociations clean. All three bars pass. Results:
  torch-comp85-charlm-d192-wt2.json,
  torch-comp85-joint-d192-seed1.json. The 1.8099 became the bar
  94/97 were judged against in Matrix 30 — and both missed it.
- **Candidate 89 — PASS (second seed).** Joint seed 0 (2000 steps,
  d=64, local CPU, 2999.8 s): MQAR 90.49%, rcopy 99.96%, parity
  100% at 16/32/64, falsifier PASS on all three bars. WT2 seed 1
  (1500 steps, d=128, Kaggle T4, 1869.7 s): val ppl 2.345 / test
  2.426 (bar ≤ 3.50, PASS), stack ablation 14.589 = 6.22×
  (bar ≥ 2×, PASS). 85's joint + LM win both hold on a second
  seed. Results: torch-comp85-joint.json (no -seed0 suffix — seed
  0 is falsy), torch-comp85-charlm-d128-seed1-wt2.json.
- Matrix 28 closes 3/3 PASS (88, 89, 90).
