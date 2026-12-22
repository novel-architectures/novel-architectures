# Matrix 30 — scale 85 to the max

Design: `scripts/matrix-specs/matrix30.spec`. Candidates:
`candidates/94-85-d1536-wt2.md`, `candidates/95-joint-guard-d512.md`,
`candidates/96-85-d1536-wt103.md`. Claimed in `comms/tasks.md`
Nov 20, 2026 ~10:50 EST (Cosmo). Thomas: "train the best model
as large as possible". Supersedes the old Matrix 30 plan (94 = d=256,
specced at the end of matrix29.spec) — the sizing work puts the
ceiling at d=1536 (~99M params) on the free T4s.

## Candidate 94 — 85 at d=1536 on WT2 (98,595,626 params)
**Verdict: FAIL.** Kernel `arch-comp85-wt2-d1536` COMPLETE Nov 20
~18:13 UTC, output pulled. 3000 steps, seed 0, Kaggle T4, 7378s.
Val ppl 3.933, test ppl 4.079, val acc 59.8%. Bar was val ppl <
1.810 (88) — missed by 2.17x. Also worse than comp85 d=128
(2.26, 1.74x) and TRM+TTT (2.86, 1.37x); far better than the
transformer (8.85, 0.44x). Stack ablation passes its bar:
21.74 vs 3.93 = 5.5x (>= 2x), so the stack is doing real work at
scale — the scale-up itself just does not hold the small model's
advantage. Result file:
`results/torch-comp85-charlm-d1536-s3000-wt2.json`. Recorded by
the self-loop tick Nov 20 13:13 EST; routine kill, Thomas not
notified per the loop rules.

**Diagnosis (honest, from the JSON).** Two things, both pointing
at the training recipe not scaling rather than the architecture
being wrong at size:
- *Undertrained per parameter.* 3000 steps x batch 64 x T=128 =
  ~24.6M chars seen for 98.6M params, ~0.25 chars/param. The
  d=128 runs saw ~12.3M chars for 1.0M params, ~12 chars/param
  — about 48x more data per parameter. The recipe (AdamW lr
  2e-3, cosine over 3000 steps, batch 64) was tuned at ~1M
  params and was carried over unchanged. Final train loss 1.33
  vs eval loss 1.37 — the model was still improving, not
  converged.
- *Stack layer0 is dead at this size.* stack_diag_val: layer0
  mean depth 0.014 (push 0.046, pop 0.367, noop 0.588) — it pops
  more than it pushes and never accumulates, vs layer0 depth
  38.8 on WT2 d=128 and 62.2 on WT-103 d=128. Layer1 is
  push-only as usual (depth 41.1, push 0.336, pop 0.015), so
  effectively one of the two stack layers is doing all the stack
  work. The 5.53x ablation says that surviving stack is still
  load-bearing, but the mechanism is halved.
- *What would test this:* a longer run (more steps, same d) and/or
  an LR/batch retune at scale — NOT in this matrix. And any
  "beats the transformer at 99M" claim needs the matched ~99M
  transformer baseline first (Matrix 31 follow-up).

## Candidate 95 — joint guard at d=512 (the scale guard)
**Verdict: NOT RUN — launches after 93's joint guard finishes.**
Local CPU, --force-cpu, d=512, 2000 steps, seed 1, 59 falsifier
verbatim. Guards at d=512, not the probe's d=1536: the joint
trainer is CPU-only and a d=1536 guard projects ~38h (d=512
~6-7h). The exact-tests-at-full-scale claim stays open; a GPU
joint guard (new train_comp85_joint_gpu.py) is the logged
follow-up if 94 passes.

## Candidate 96 — 85 at d=1536 on WT-103 (gated)
**Verdict: BLOCKED — gated on 94 PASS, and 94 FAILED.** Kaggle
T4, TF32 off, d=1536, 1500 steps, seed 0. Bars were: val ppl <
2.764 (TRM+TTT's WT-103 val, from 92) AND stack ablation >= 2x.
Does not run unless a later result re-opens the scale-up (e.g. a
longer/retuned 99M run passing its bar).

## Matrix 30 status
94 DONE — FAILED (val ppl 3.93 vs bar 1.81; diagnosis: undertrained
per parameter + stack layer0 dead at d=1536 — see 94 above). 95
queued behind 93's joint guard (Matrix 29's last leg, launched
Nov 20 ~10:50 EST on the free CPU). 96 BLOCKED — gated on 94
PASS, 94 failed. Follow-ups (NOT in this matrix): matched ~99M-param
transformer baseline on WT2 (Matrix 31); GPU joint guard at d=1536;
longer/retuned 99M run to test the undertraining diagnosis.
Seed-1 WT-103 re-runs (92, 93) are now unblocked — 94's kernel
completed Nov 20 ~18:13 UTC.

## Queued behind Matrix 30 (Thomas, Nov 20, 2026)
Seed-1 WikiText-103 re-runs (designed, not launched): 92 (TRM+TTT, seed 1) and 93 (85, seed 1), one Kaggle T4 kernel each, ~35 min each. Launch AFTER candidate 94's kernel completes — do not compete with it for T4s/quota. Purpose: WT-103 numbers are single-seed (seed 0) until these run; needed before the preprint is submitted.

**LAUNCHED Nov 20 ~14:15 EST** (queue condition met: 94's kernel completed ~18:13 UTC). Both kernels pushed with `--no-dataset` (prototypes unchanged since Matrix 29; no new dataset version, so the candidate-91 failure mode cannot occur) and both verified RUNNING:
- 92 seed 1: `arch-trm-ttt-wt103-d128-s1` (kernel dir `kaggle/kernel-trm-ttt-wt103-d128-s1`, `run_gpu("trm_ttt", steps=1500, d=128, seed=1, lm_data="wikitext103")`)
- 93 seed 1: `arch-comp85-wt103-d128-s1` (kernel dir `kaggle/kernel-comp85-wt103-d128-s1`, `run_charlm85(steps=1500, d=128, seed=1, lm_data="wikitext103")`)
Both slugs recorded in `logs/kaggle-active.txt` for the self-loop to pull on COMPLETE. Expected result files: `results/torch-trm_ttt-charlm-d128-seed1-wt103.json` and `results/torch-comp85-charlm-d128-seed1-wt103.json`.

## Candidate 97 — 85 at d=1536 on WT2, LONG run (12,000 steps)
**Verdict: NOT RUN — designed Nov 20, 2026, kernel built, QUEUED behind the seed-1 WT-103 re-runs.**
Thomas ordered it after 94 failed ("do a longer run then"). Same
model, same recipe, same seed 0 as 94 — only steps 3000 -> 12,000.
One variable changed, so it tests exactly one hypothesis: 94
failed because a 99M model is undertrained at 3000 steps, not
because the architecture stops scaling.
Step math (measured): 94 ran 2.459 s/step; 12,000 steps ≈ 8.2h,
inside the 12h kernel cap (3.8h margin; 10.0h even at 3.0 s/step).
lr 2e-3 AdamW unchanged — the cosine schedule stretches with the
step count. No warmup (trainer has no knob; editing shared
prototypes would touch code the re-run kernels use). ~9 epochs of
WT2. Bars: val ppl < 1.810 (88) AND stack ablation >= 2x.
Kernel `arch-comp85-wt2-d1536-long` (30-step smoke: peak mem <
12GB, projected 12,000-step time < 11h). Launch gated on the
seed-1 re-runs finishing — watcher scripts/wait-push-97.sh pushes
when both re-run result JSONs are filed in results/ (or after a
3h timeout, logged). Known gap, not hidden: the charlm trainer
has no checkpoint/resume support; a mid-run kernel death loses
the run and the watcher re-pushes. Result file when it lands:
results/torch-comp85-charlm-d1536-s12000-wt2.json. See
candidates/97-85-d1536-wt2-long.md.

**Verdict: FAILED — landed Nov 21 ~00:42 EST (kernel
arch-comp85-wt2-d1536-long COMPLETE, output pulled).** Val
perplexity 3.51 vs the 1.810 bar — did not beat it. Test
perplexity 3.66, final train loss 1.14, 12,000 steps in 29,743s
(~8.3h) on a Tesla T4, 98.6M params. Better than 94's 3.93 at
3,000 steps, so the undertraining hypothesis directionally
held, but 4x the steps only bought 3.93 -> 3.51 — nowhere near
1.81, so undertraining alone does not explain the gap. Stack
ablation leg PASSED (ablation val ppl 25.44 vs 3.51, ~7x).
Stack diag: layer 1 alive (mean depth 15.03), layer 0 flat
(mean depth 0.0, push rate 0.023). Thomas messaged with the
result per the one-time rule (spent). Next step is Thomas's
call — per the standing rule, fire the next matrix without
asking once he weighs in.
