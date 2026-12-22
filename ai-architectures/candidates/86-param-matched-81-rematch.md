# Candidate 86 — Param-Matched 81 Rematch (81 vs transformer at equal params on WikiText-2)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 84. This is the fairness follow-up
> to the 81 WikiText-2 probe (Nov 19, 2026): 81 beat the transformer
> 4.69 vs 8.85, but carried ~26% more parameters (876,841 vs
> 693,121), so the win is not param-matched and the transformer side
> can fairly object.

## Name
Param-Matched 81 Rematch (shrink 81 to the transformer's exact
parameter count and re-run the WT2 probe — same steps, same seeds,
same eval)

## Core mechanism (in plain words)
There is no new mechanism here. That is the point: the 81 WT2 win
has a confound (26% more params), and the only way to remove a
param confound is to re-run at equal params. Shrink 81 to 693,121
± 1% — the cleanest shrink is width: d=128 → the d that lands on
the count (estimate d≈112; the exact d is set at build time from
the param count, recorded before running). Everything else stays
verbatim: the same charlm adaptation as the 81 probe (recall +
stack columns in parallel, summed normalized states through the
model's own vocab head, plain LM loss only, tau cosine 1.0 → 0.1,
eval tau 0.1), same 1500 steps, same seed 0, same eval (10 val +
10 test batches, same seeds), same Kaggle T4 with TF32 off.

Shrink 81 rather than growing the transformer: fewer params can
only hurt 81, so a win at equal params is a clean win, and a loss
is a clean loss — growing the transformer would hand the baseline
an advantage it never earned. The joint legs are 81's already-proven
territory, but at the shrunk width they must be re-checked: a
shrunk joint that fails would mean the mechanism does not survive
the shrink, and the WT2 number would be uninterpretable.

## Why it could beat a transformer
- The stack is load-bearing, not width. The 81 probe's ablation
  (kill the stack → val ppl 4.69 → 27.05) shows the win comes
  from the mechanism, not the parameter count — a 26% param edge
  does not buy a 5.8x ablation gap. If the mechanism is doing
  the work, shrinking the width should cost a little ppl, not
  the win.
- The failure is informative at the cheapest possible price. One
  WT2 probe (~40 min Kaggle wall) settles whether the headline
  "81 beats the transformer on real text" survives its fairest
  objection. If it does, the claim hardens and every later
  comparison is made at matched params by default. If it does
  not, the 81 WT2 win is re-graded as a width win and the run
  stops citing it as a mechanism win.

## What it would fail at
- Width could be doing more work than the ablation suggests. The
  ablation kills the stack but keeps the width; the rematch kills
  the width but keeps the stack. If val ppl degrades past the
  transformer (8.85), the two cuts together say the win needed
  BOTH the stack and the width — and the honest verdict is that
  81's WT2 edge is a width-assisted mechanism win, not a pure
  one.
- The shrink could break the joint legs. A narrower stack column
  (smaller push_dim/d) might not hold the exact tasks. The joint
  guard catches this: if the shrunk joint fails any leg, the
  rematch is reported with the joint failure attached, not as a
  clean LM comparison.
- The exact-d search could waste a probe. If the first shrink
  misses 693,121 by more than 1%, do not iterate the probe —
  adjust d once from the param count (params scale ~d² for the
  heads, ~d for the rest; one correction is enough) and run.

## What would falsify it (a test that could kill it)
- WT2 probe (mandatory, headline): shrunk 81 at 693,121 ± 1%
  params, d=128→d_shrunk, 1500 steps, seed 0, same eval as the
  81 probe. Bars: val ppl < 8.847 (beats the transformer at equal
  params) AND stack-ablated val ppl ≥ 2× intact val ppl (the stack
  is still doing the work at the shrunk width). Val ppl ≥ 8.847 =
  KILLED as a mechanism win (the 81 WT2 edge needed the width).
  Ablated ppl < 1.2× intact = KILLED as a stack win at this width
  (the stack is decoration once shrunk).
- Joint guard (mandatory): 59's falsifier verbatim at the shrunk
  width, seed 1, 2000 joint steps — rcopy ≥ 90% AND MQAR >
  46.7% AND parity 100% at 16/32/64; sweep ≥ 40% at 64 pairs;
  ablations clean. Any leg below its 81-joint number = the
  mechanism does not survive the shrink; the WT2 number is
  reported with that caveat attached.
- Param record (mandatory, before running): exact param count of
  the shrunk model and of the transformer baseline (693,121),
  in the result JSON. If the shrink misses ±1%, the probe is a
  build check, not a test — fix d and re-run.
- Smoke: 200-step joint smoke (finite loss, rcopy > 6.25%) + a
  5-step WT2 dry run (finite loss). If either fails, stop and fix
  the build — do not burn the probe.
- Verdict rule (stated up front): WT2 val ppl < 8.847 AND
  ablation ≥ 2× AND joint guard holds = PASS (81 beats the
  transformer on real text at equal params — the claim hardens).
  WT2 val ppl ≥ 8.847 = KILLED as a mechanism win (width-assisted
  only). Joint guard fails = WEAKENED PASS at best (the LM number
  stands but the mechanism does not survive the shrink).

## Prototype plan
- Model: Comp68Model at d_shrunk (set from the param count;
  estimate d≈112), same construction as the 81 probe (k=6,
  key/val 16, max_depth 32, push_dim 16 — push_dim stays 16,
  only d shrinks). New file: `train_comp86_charlm.py` (the 81
  charlm probe trainer, d parameterised) + reuse of
  `train_comp81_joint.py` at d_shrunk for the guard. Wire
  checkpoint.py from the first build.
- Smoke: joint smoke 200 steps seed 0 + WT2 dry run 5 steps.
- Headline: joint guard 2000 steps seed 1 (local CPU if under
  ~90 min, else Kaggle), then WT2 probe 1500 steps seed 0 on
  Kaggle T4 (TF32 off), same eval as the 81 probe. Claim the job
  in comms/tasks.md before building (coordination rule). One
  training at a time (box rule).
- Cost control: worst case ≈ joint guard (~3000 s CPU, 81's
  number) + WT2 probe (~40 min Kaggle wall). If the joint guard
  fails, the WT2 probe still runs (the LM half is independently
  informative) — do not stop after the guard.

## Sources
- Candidate 81 WT2 probe (Nov 19, 2026): val ppl 4.690 / test
  4.886 at 876,841 params vs transformer 8.847 / 8.946 at
  693,121 params; stack-ablated val ppl 27.05.
- Candidate 81 joint (Nov 18–19, 2026): full 59 falsifier PASS
  on both seeds at d=64 and d=128.

## Result (fill in only after running it)

**Verdict: PASS — 81 beats the transformer on real text at equal
params. The claim hardens.**

- WT2 probe (1500 steps, seed 0, d=110, Kaggle T4, TF32 off,
  2151.1 s): val ppl **4.855** / test **5.049** — beats the
  transformer (8.847 / 8.946) at equal params, 692,953 vs 693,121.
  Only 3.5% worse than 81 at d=128 (4.690) despite 26% fewer params.
  Stack-ablated val ppl 25.09, **5.17×** intact — the stack is still
  load-bearing at the shrunk width. Stack diag on val: mean depth
  70.6/62.1, push 55.8%/51.6%, pop 0.7%/3.1% (still a growing
  memory, barely pops — same shape as 81's). Kernel
  charlesblob/arch-comp86-wt2-d128 v1 (queued ~2 min, ran ~38 min).
  Result: `results/torch-comp86-charlm-d110-wt2.json`.
- Joint guard (2000 steps, seed 1, d=110, local CPU, 3713.9 s):
  full 59 falsifier PASS — rcopy 100%, MQAR 91.29%, parity 100% at
  16/32/64, sweep 62.55% at 64, all three dissociations clean. The
  mechanism survives the shrink (MQAR actually +2.05 pts vs 81's
  seed-1 d=128 joint). Result:
  `results/torch-comp81-joint-d110-seed1.json`.
- d_shrunk = 110 (692,953 params, 99.98% of 693,121). The matrix
  spec's d=112 estimate would have landed 712,361 (+2.8%), outside
  the ±1% bar — corrected from the param count before running, no
  probe iteration needed.
- Reading: the width was not doing the work. Shrinking 81 by 26%
  costs 0.17 ppl (4.69 → 4.86) and the win over the transformer
  survives with room to spare (4.86 vs 8.85). The 81 WT2 win is a
  mechanism win, not a width win — every later comparison is made
  at matched params by default. 85 (2.26) keeps the LM crown; 86
  is the fairness proof, not a new crown.
