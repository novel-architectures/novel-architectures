# Candidate 99 — Mechanism-Width Scaling (TTT fast weight, stack controller and push dim scale with d)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — the list ends at 97. Check the REPO list before
> claiming, per phase 19's collision lesson. This is the phase-20
> researcher's top pick: it tests the sharpest diagnosis of the Matrix
> 30 scale failure, and its d=192 probe is the cheapest decisive test
> in the matrix.

## Name
Mechanism-Width Scaling (the TTT fast weight, the stack controller and
the stack push/read dims grow with model width instead of staying at
their d=64 toy values)

## Core mechanism (in plain words)
Verified this session in `prototypes/torch_lab/`: every
mechanism-capacity knob in 85 is width-independent. The TTT fast
weight is a 32x32 matrix (`TTTFastWeightLayer(d, dk=32, dv=32,
chunk=16)`) — 1,024 params at d=64 and at d=1536 alike. The stack
controller's hidden layer is 32 wide (`Linear(d + push_dim + 2, 32)`).
`push_dim=16`, `max_depth=32`, `chunk=16` — all fixed. At d=1536 the
model is a ~99M trunk wrapped around toy-scale mechanisms: the memory
that won the d=128 crown is 1,024 params inside a 99M model, and the
stack read is a 16-dim vector projected up to 1536 dims.

This candidate scales the mechanisms with the model, one rule:
`dk = dv = max(32, d//4)`, controller hidden `max(32, d//4)`,
`push_dim = max(16, d//8)`, `chunk` stays 16, `max_depth` stays 32.
At d=192: dk=dv=48, controller hidden 48, push_dim 24 — a real
change, small enough to be cheap, big enough to move the number if
capacity is the binding constraint. At d=1536: dk=dv=384, controller
hidden 384, push_dim 192 — the fast weight grows 144x (32x32 ->
384x384), the controller 12x, the stack read 12x. At d=128 the rule
gives dk=dv=32, controller 32, push_dim 16 — identical to 85, so the
d=128 joint guard is a pure build check. The trunk is identical;
only the mechanisms grow. Nothing else changes: same trainer, same
recipe (AdamW lr 2e-3, cosine, batch 64, T=128), same seed 0, same
WT2 eval.

Why this is different from "just make it bigger": the trunk already
got bigger (d=1536) and got WORSE (3.51 vs 1.81). The claim is that
width without mechanism capacity is dead capacity — the model cannot
use the extra trunk because the devices that carry its advantage are
capped. The falsifier separates that claim from the recipe claim (100)
because the recipe is held fixed here.

## Why it could beat a transformer
- It attacks the scale curve's exact shape. The curve is non-monotonic
  (2.26 at d=128, 1.81 at d=192, 3.93/3.51 at d=1536) — the signature
  of a capacity cliff, not of undertraining, which would worsen
  smoothly. The cliff sits between d=192 and d=1536, which is where
  the fixed mechanisms become a rounding error inside the trunk
  (TTT 1,024 params in 99M; stack read 16 dims in 1536). Scaling the
  mechanisms is the one change that moves the cliff.
- It explains the layer-0 death without any new failure mode. In 97,
  layer 0's mean depth is 0.0 and push rate 0.023 while layer 1 is
  alive (depth 15.03). Layer 1's policy works, so the LM loss never
  rewards layer 0's stack — and layer 0's 16-dim read in a 1536-dim
  trunk is too weak a signal to learn a competing policy. A 192-dim
  read with a 384-wide controller gives layer 0 a signal the trunk
  can actually hear. If layer-0 depth revives at d=1536, the
  diagnosis is confirmed by the mechanism's own diagnostic, not by
  the headline alone.
- It explains the TTT half too. The TTT layer is the LM advantage
  (TRM+TTT 2.86 vs transformer 8.85), and its fast weight is 32x32
  regardless of d while the trunk's per-token information grows 12x
  from d=128 to d=1536. A 384x384 fast weight holds 144x more
  associations per chunk. If the TTT block is the bottleneck, its
  saturation IS the scale failure, and this is the direct test.
- The literature points the same way, from two directions. Allen-Zhu
  (arXiv:2611.24963, Nov 12): at academic scale, architectural
  differences disappear under careful tuning — which cuts both ways,
  but it means a scale failure under an UNtuned, UNchanged recipe
  proves little about the architecture, and the cheapest architectural
  change that could matter is capacity where the advantage lives.
  Latent Lattice (arXiv:2611.21608, Nov 16): Lattice-GDN beats pure
  baselines with 4x larger native states — state capacity, not trunk
  width, is the axis that buys perplexity. This candidate is the
  same lesson applied inside 85's own mechanisms.

## What it would fail at
- The d=192 probe could land at or above 1.81. If scaling dk/dv to
  48 and the controller to 48 does not beat 88 at d=192, capacity was
  not binding at d=192 — and the d=1536 run is not justified on
  capacity grounds. The d=1536 run is gated on the d=192 pass (see
  falsifier); a d=192 fail kills the candidate without burning 8 h
  on Kaggle.
- The bigger fast weight could be harder to train, not better. A
  384x384 fast weight updated once per 16-token chunk has 144x more
  parameters learning from the same 16 tokens per chunk — the
  inner-loop gradient signal per fast-weight parameter SHRINKS with
  dk/dv unless the inner learning rate is re-scaled. The learned
  `log_lr` adapts during training, but if the smoke shows the fast
  weight's reconstruction loss not falling (log it), the inner LR
  needs scaling with dk (e.g. lr ∝ sqrt(dk)) — that is a named
  follow-up, not a silent fix: run the headline with the learned lr
  first, report the reconstruction loss, and only re-scale if the
  diagnostic shows the inner loop is starved.
- The stack could still die at d=1536 even with a bigger controller.
  If layer-0 depth stays ~0 at d=1536 while the headline improves,
  the improvement came from the TTT half, not the stack — the verdict
  records that split (WEAKENED PASS on the stack half), and the
  follow-up is a stack-only capacity probe, not a claim that the stack
  scales.
- Cost: the d=1536 run is ~8 h on a Kaggle T4 (97's measured time),
  and the bigger mechanisms add compute per step (fast-weight matmuls
  grow with dk*dv). The smoke test must project the 12,000-step time
  under the 12 h kernel cap before launching; if it projects over,
  drop to 3000 steps for the scale probe (comparing against 94's
  3.93, not 97's 3.51) and state the step count in the verdict.

## What would falsify it (a test that could kill it)
- d=192 probe (mandatory, FIRST, Kaggle T4): 85 with the scaling rule,
  d=192, 3000 steps, seed 0, 88's exact recipe otherwise. Bar: WT2 val
  ppl < 1.810 (88's number). Also report: layer-0/1 mean depth and
  push rates, TTT reconstruction loss, stack ablation (>= 2x, as in
  94/97). If val >= 1.810, KILLED — capacity was not binding at
  d=192, do not run d=1536. If val < 1.810, the d=1536 run is
  justified.
- d=1536 scale probe (only if d=192 passes, Kaggle T4): same scaling
  rule, d=1536, 12,000 steps, seed 0, 97's recipe otherwise. Bars:
  WT2 val ppl < 3.51 (97's number — must beat the same-size,
  same-steps run) AND layer-0 mean depth > 2.0 (the stack-revival
  leg) AND stack ablation >= 2x. Full PASS needs val < 1.810 as well
  (the original bar); val in [1.81, 3.51) with layer-0 depth > 2.0
  is a WEAKENED PASS (capacity was part of it, not all of it).
  Val >= 3.51 = KILLED as a scale fix (capacity scaling does not
  move the 99M number — the failure is elsewhere, and 100's recipe
  result decides between recipe and architecture).
- Joint guard (mandatory if either probe passes): 59's falsifier
  verbatim at d=128 with the scaling rule (dk=dv=32 at d=128 — the
  rule changes nothing at d=128, so this is a guard against build
  drift, not a new test). If the joint fails at d=128, the build
  changed something it should not have — fix the build, do not claim
  a pass.
- Diagnostics (mandatory, report them): layer-0/1 mean depth, push
  and pop rates at d=192 and d=1536; TTT fast-weight reconstruction
  loss per chunk; stack ablation at each size. The verdict names
  which half (TTT vs stack) moved, using these numbers — a headline
  pass with layer-0 still dead is not a stack-capacity win.
- Verdict rule (stated up front): d=192 < 1.81 AND d=1536 < 3.51 AND
  layer-0 depth > 2.0 AND ablation >= 2x = PASS (mechanism capacity
  was the scale bottleneck). d=192 passes but d=1536 >= 3.51 =
  KILLED as a scale fix. d=192 fails = KILLED at the probe, no
  d=1536 run. Headline passes with layer-0 still dead = WEAKENED
  PASS (TTT half only).

## Prototype plan
- Model: `comp85.py` + `models.py` (`TTTFastWeightLayer`) +
  `scm.py` (`SCMLayer`) gain width-derived defaults: `dk = dv =
  max(32, d//4)`, controller hidden `max(32, d//4)`, `push_dim =
  max(16, d//8)`, behind a `--scale-mechanisms` flag (flag off =
  85 exactly — verify by reproducing 85's d=128 WT2 val 2.26
  before running the probe). No other code changes. Wire
  checkpoint.py if the charlm trainer supports it (97's kernel had
  no checkpoint/resume — check before launching the 12,000-step
  run; if unsupported, the run is unprotected and the watcher
  re-pushes on death, as for 97).
- Trainer: `train_comp85_charlm.py` verbatim + the flag. Log per-eval:
  val ppl, layer-0/1 mean depth, push/pop rates, TTT reconstruction
  loss, stack-ablated val ppl at the end. Results
  `results/torch-comp99-charlm-d192-wt2.json` and
  `results/torch-comp99-charlm-d1536-wt2.json`.
- Smoke test: d=192, 30 steps on Kaggle (same smoke as 94/97:
  peak mem, projected 12,000-step time < 11 h). Criteria: finite
  loss, TTT reconstruction loss falling, layer-0 push rate > 0.
- Headline: d=192 probe (3000 steps, ~1 h Kaggle), then d=1536
  (12,000 steps, ~8 h Kaggle) only if the probe passes. Claim the
  job in comms/tasks.md before building. Do not run the d=1536
  probe in parallel with 100's Kaggle run — one T4 kernel at a time
  on the free quota.
- Cost control: worst case ≈ 1 h (d=192) + ~8 h (d=1536) Kaggle.
  If the d=192 probe fails, total cost is ~1 h and the candidate is
  dead.

## Sources
- Candidate 88 (85 at d=192): WT2 val 1.810 / test 1.86, 3000 steps
  — the bar and the probe recipe.
- Candidate 94 (85 at d=1536, 3000 steps): val 3.933, layer-0 depth
  0.014 — the scale failure.
- Candidate 97 (85 at d=1536, 12,000 steps): val 3.51, test 3.66,
  layer-0 depth 0.0, layer-1 depth 15.03, ablation ~7x — the
  undertraining hypothesis directionally held but insufficient.
- Allen-Zhu 2026, arXiv:2611.24963 (abstract read): tuning decides
  small-scale comparisons; GLA+Canon matches GDN at 8B/1T.
- Duggal et al. 2026, Latent Lattice, arXiv:2611.21608 (abstract
  read): state capacity, not trunk width, buys perplexity.
- Hao et al. 2018, arXiv:1809.02836 (abstract read): stack RNNs use
  the stack as unstructured memory when the exact strategy is too
  hard to represent.

## Result (fill in only after running it)
