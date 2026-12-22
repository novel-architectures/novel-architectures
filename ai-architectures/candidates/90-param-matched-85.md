# Candidate 90 — Param-Matched 85 (hybrid vs transformer at equal params on WikiText-2)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 87. This is the fairness
> follow-up to 85 (Nov 19, 2026): 85 beats the transformer on WT2
> (val ppl 2.26 vs 8.85) but carries ~48% more parameters
> (1,025,450 vs 693,121 at d=128), so the win is not
> param-matched and the transformer side can fairly object — the
> same objection 86 settled for 81.

## Name
Param-Matched 85 (shrink the hybrid to the transformer's exact
parameter count and re-run the WT2 probe — same steps, same
seeds, same eval)

## Core mechanism (in plain words)
There is no new mechanism here. That is the point: the 85 WT2
win has a confound (48% more params), and the only way to remove
a param confound is to re-run at equal params. Shrink 85 to
693,121 ± 1% — width only, d=128 → d_shrunk, everything else
verbatim: the same charlm adaptation as the 85 probe (recall +
stack columns in parallel, summed normalized states through the
model's own vocab head, plain LM loss only, tau cosine 1.0 →
0.1, eval tau 0.1), same 1500 steps, same seed 0, same eval
(10 val + 10 test batches, same seeds), same Kaggle T4 with
TF32 off. The joint legs are 85's already-proven territory, but
at the shrunk width they must be re-checked: a shrunk joint
that fails would mean the mechanism does not survive the
shrink, and the WT2 number would be uninterpretable.

Shrink 85 rather than growing the transformer: fewer params can
only hurt 85, so a win at equal params is a clean win, and a
loss is a clean loss. This answers whether the hybrid win is
the TTT layer or the size.

## Why it could beat a transformer
- The stack is load-bearing, not width — and now the TTT layer
  is in the same position. The 85 probe's ablation (kill the
  stack → val ppl 2.26 → 10.03) shows the win comes from the
  mechanism, not the parameter count — a 48% param edge does
  not buy a 4.4× ablation gap. If the mechanism is doing the
  work, shrinking the width should cost a little ppl, not the
  win. 86 is the precedent: shrinking 81 by 26% cost 0.17 ppl
  (4.69 → 4.86) and the win survived with room to spare.
- The failure is informative at the cheapest possible price. One
  WT2 probe (~40 min Kaggle wall) settles whether the headline
  "85 beats the transformer on real text" survives its fairest
  objection. If it does, the claim hardens and every later
  comparison is made at matched params by default. If it does
  not, the 85 WT2 win is re-graded as a width-assisted
  mechanism win and the run stops citing it as a pure
  mechanism win.

## What it would fail at
- Width could be doing more work than the ablation suggests.
  The ablation kills the stack but keeps the width; the rematch
  kills the width but keeps the stack + TTT. If val ppl
  degrades past the transformer (8.85), the two cuts together
  say the win needed BOTH the mechanisms AND the width — and
  the honest verdict is that 85's WT2 edge is a width-assisted
  mechanism win, not a pure one.
- The shrink could break the joint legs. A narrower stack
  column (smaller push_dim/d) and a narrower TTT block might
  not hold the exact tasks. The joint guard catches this: if
  the shrunk joint fails any leg, the rematch is reported with
  the joint failure attached, not as a clean LM comparison.
- The shrink could hit the TTT block hardest: the TTT layer's
  fast weights scale with d, and at d=100 the per-chunk
  adaptation has less room. If the shrunk WT2 lands near 81's
  shrunk number (4.86) rather than near 85's (2.26), the TTT
  contribution — not the stack — was the width-sensitive half.
  That split is reported, not hidden.

## What would falsify it (a test that could kill it)
- WT2 probe (mandatory, headline): shrunk 85 at 693,121 ± 1%
  params, d=128 → d_shrunk, 1500 steps, seed 0, same eval as
  the 85 probe. Bars: val ppl < 8.847 (beats the transformer at
  equal params) AND stack-ablated val ppl ≥ 2× intact val ppl
  (the stack is still doing the work at the shrunk width). Val
  ppl ≥ 8.847 = KILLED as a mechanism win (the 85 WT2 edge
  needed the width). Ablated ppl < 1.2× intact = KILLED as a
  stack win at this width (the stack is decoration once shrunk).
- Joint guard (mandatory): 59's falsifier verbatim at the
  shrunk width, seed 1, 2000 joint steps — rcopy ≥ 90% AND MQAR
  > 46.7% AND parity 100% at 16/32/64; sweep ≥ 40% at 64 pairs;
  ablations clean. Any leg below its 85-joint number = the
  mechanism does not survive the shrink; the WT2 number is
  reported with that caveat attached.
- Param record (mandatory, before running): exact param count
  of the shrunk model and of the transformer baseline (693,121),
  in the result JSON. If the shrink misses ±1%, the probe is a
  build check, not a test — fix d and re-run.
- Smoke: 200-step joint smoke (finite loss, rcopy > 6.25%) + a
  5-step WT2 dry run (finite loss). If either fails, stop and
  fix the build — do not burn the probe.
- Verdict rule (stated up front): WT2 val ppl < 8.847 AND
  ablation ≥ 2× AND joint guard holds = PASS (85 beats the
  transformer on real text at equal params — the claim hardens;
  the win is the TTT layer + stack, not the size). WT2 val ppl
  ≥ 8.847 = KILLED as a mechanism win (width-assisted only).
  Joint guard fails = WEAKENED PASS at best (the LM number
  stands but the mechanism does not survive the shrink).

## Prototype plan
- Model: Comp85Model at d_shrunk (set from the param count;
  see below), same construction as the 85 probe (k=6, key/val
  16, max_depth 32, push_dim 16 — push_dim stays 16, only d
  shrinks). NO new trainer files: `train_comp85_joint.py` and
  `train_comp85_charlm.py` already take `--d` (verified Nov 19).
  Wire checkpoint.py from the first build (already wired in
  both trainers).
- d_shrunk = **100**, set from the param count BEFORE running:
  the WT2 model (vocab 1153) at d=100 has **693,454** params,
  100.05% of the transformer's 693,121 — inside the ±1% bar
  (686,190–700,052). Computed Nov 19, 2026 by instantiating
  `Comp85Model` in the venv python at d=96/100/104/108/110/
  112/128/160/192 (d=96: 651,146, −6.1%; d=104: 737,042, +6.3%
  — d=100 is the UNIQUE in-bar width, no probe iteration
  needed). Joint model at d=100 (vocab 64) has ~475k params.
  This is the 86 lesson applied up front: compute, don't
  estimate (86's spec estimate d=112 would have landed
  +2.8%, outside the bar).
- Smoke: joint smoke 200 steps seed 0, d=100, local CPU +
  WT2 dry run 5 steps d=100 CPU. Criteria: finite loss, rcopy
  > 6.25%, params confirmed 693,454 in the dry-run output.
- Headline: joint guard 2000 steps seed 1, d=100, local CPU,
  `--resume --ckpt-interval 500`, then WT2 probe 1500 steps
  seed 0, d=100, Kaggle T4 (TF32 off), same eval as the 85
  probe. Kernel `kaggle/kernel-comp85-wt2-d100` (built from
  `train_comp85_charlm.py`; push via kaggle/push-kernel.sh
  `-r zip`). Claim the job in comms/tasks.md before running
  (coordination rule). One training at a time (box rule).
- Result files: `results/torch-comp85-joint-d100-seed1.json`
  (joint guard) and `results/torch-comp85-charlm-d100-wt2.json`
  (WT2 probe) — the trainers' naming puts `-d100` in both.
- Estimator warning: the estimator overstates comp85_joint
  ~9.5× (same pattern as comp81_joint in matrix27.spec). A
  joint guard estimated over ~90 min is CPU-decidable by
  recorded history — re-run with `--force-cpu` when reached,
  don't let the GPU-route stop block it. Close calls get
  decided on CPU.
- Cost control: worst case ≈ joint guard (~3000–3700 s CPU,
  85/86's numbers at nearby widths) + WT2 probe (~40 min
  Kaggle wall). If the joint guard fails, the WT2 probe still
  runs (the LM half is independently informative) — do not stop
  after the guard.

## Sources
- Candidate 85 WT2 probe (Nov 19, 2026): val ppl 2.264 / test
  2.337 at 1,025,450 params vs transformer 8.847 / 8.946 at
  693,121 params; stack-ablated val ppl 10.03 (4.43×).
- Candidate 85 joint (Nov 19, 2026): full 59 falsifier PASS,
  seed 1, d=64 — rcopy 100%, MQAR 89.77%, parity 100%, sweep
  61.94% at 64.
- Candidate 86 (Nov 19, 2026): the 81 rematch precedent —
  d_shrunk=110 (692,953, 99.98%), WT2 val 4.855 vs transformer
  8.847 at equal params; joint guard held (MQAR 91.29%).
  Lesson carried over: set d from the param count before
  running, never from an estimate.

## Result (fill in only after running it)

**Verdict: NOT RUN — designed Nov 19, 2026; blocked behind the
candidate 88 open question (Thomas must pick WT-103 vs WT2
scale-up before Matrix 28 launches). d_shrunk=100 already
computed from the param count (693,454, 100.05% of 693,121).**
