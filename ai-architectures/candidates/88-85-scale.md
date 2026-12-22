# Candidate 88 — 85 at Scale (harder data OR bigger model — OPEN QUESTION, needs Thomas)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 87. This is the scale follow-up
> to 85 (Nov 19, 2026): 85 beats TRM+TTT on WT2 (val ppl 2.26 vs
> 2.86) at d=128 / 1500 steps. A scale test asks whether that win
> holds when the task gets harder — but "harder" has two honest
> readings, and they are NOT interchangeable. Read the open
> question first: **do not run either option until Thomas picks one.**

## OPEN QUESTION — Thomas must pick (do not guess)

**Option A — harder data (WikiText-103):** 85 unchanged (d=128,
1500 steps, seed 0), corpus swapped WT2 → WT-103. Tests whether
the hybrid's win survives 50× more text.

**Option B — bigger model, longer training (WT2 scale-up):** 85 at
d=192, 3000 steps, seed 0, same WT2 corpus/eval. Tests whether
more capacity + more steps improves on 85's own 2.26.

Why this needs Thomas: Option A is a real build, not a data swap.
Verified Nov 19, 2026 — WT-103 is NOT available anywhere in the
run:
- `data/` holds only `tiny-shakespeare.txt` (1.1M) and
  `wikitext2-raw-v1/` (13M). No WT-103 files exist locally.
- The charlm pipeline only supports `--lm-data tiny|wikitext2`
  (`train_comp85_charlm.py` asserts vocab == 1153); a WT-103 path
  needs a new loader in `train.py:_make_lm`, a recomputed vocab
  assert, and a ~500MB raw corpus added to the Kaggle dataset
  (push-kernel.sh `-r zip`).
- **No baseline exists.** There is no transformer WT-103 number
  and no TRM+TTT WT-103 number in the run — the only WT-103
  numbers anywhere near the run are literature values (e.g.
  kNN-LM 15.79, a different model class). An 85 WT-103 number
  alone proves nothing about beating anyone: Option A needs TWO
  baseline probes first (transformer + TRM+TTT on WT-103, same
  steps/seed/eval) before 85's probe means anything — three
  Kaggle probes total, plus the loader build.
- Option B needs no new code at all: both 85 trainers already
  take `--d` / `--steps`.

Pick A if the question that matters is "does the hybrid survive
harder data"; pick B if the question is "does the hybrid improve
with scale". Both are real questions — they are different
questions, and running one does not answer the other.

## Name (whichever option is picked)
85 at Scale (the hybrid, unchanged mechanism, under a harder test)

## Core mechanism (in plain words)
Nothing new. That is the point: 85 is the run's best model on
both legs (joint PASS, WT2 crown 2.26), and the scale test asks
whether the win is robust or a small-data / small-model artifact.
One variable changes at a time: Option A changes only the corpus
(same d, steps, seed, eval shape); Option B changes only size +
steps (same corpus, eval, seed). The joint guard checks the exact
legs still hold at the probe size — 85's joint is proven only at
d=64, so the guard is a real test in both options, not a formality.

## Why it could beat the baselines
- Option A: if the stack + TTT composition is doing real work
  (not memorizing WT2's small quirks), the gap to the baselines
  should hold or widen on 50× more text — WT-103 punishes
  memorization and rewards the mechanisms that generalize.
- Option B: 85 at d=128 already beats TRM+TTT; doubling capacity
  and steps on the same corpus should buy ppl if the model is
  capacity-limited at d=128. If it does not, 85 is already at its
  WT2 ceiling and further scale is wasted compute — that is a
  result about the ceiling, not a null.

## What it would fail at
- Option A could fail on the build, not the model: a WT-103
  loader bug, a vocab mismatch, or a Kaggle dataset that drops
  the corpus would burn probes before any number lands. The
  5-step dry run + the two baseline probes are the guard: if the
  baselines do not reproduce sane numbers, stop and fix the
  pipeline — do not run 85 on a broken corpus.
- Option B could fail by standing still: d=192 / 3000 steps costs
  ~2× the params (2,019,818 at d=192 vs 1,025,450 at d=128) and
  ~2× the steps for a ppl gain that may be within seed noise.
  The bar is set against 85's own 2.26 for exactly this reason —
  repeating 2.26 at twice the cost is a fail, not a pass.
- Either option could break the joint legs at the new size: a
  wider model trains differently on the exact tasks. The joint
  guard catches this — a guard failure is reported with the WT2
  number attached, not hidden behind it.

## What would falsify it (a test that could kill it)
- Option A (if picked): baseline probes FIRST (transformer +
  TRM+TTT on WT-103, d=128, 1500 steps, seed 0, same eval
  shape), then 85 on WT-103 (d=128, 1500 steps, seed 0).
  Bars: 85 val ppl < TRM+TTT's WT-103 val ppl AND
  stack-ablated val ppl ≥ 2× intact val ppl AND joint guard
  (85 joint, d=128, seed 1, 2000 steps, 59 falsifier verbatim)
  PASS. Val ppl ≥ TRM+TTT's = KILLED as a harder-data win (the
  hybrid's edge does not survive WT-103). Ablated < 1.2× intact
  = KILLED as a stack model on WT-103.
- Option B (if picked): 85 at d=192, 3000 steps, seed 0, WT2,
  Kaggle T4 TF32 off. Bars: val ppl < 2.264 (beats 85's own
  d=128 number — scale must improve, not repeat) AND
  stack-ablated val ppl ≥ 2× intact val ppl AND joint guard
  (85 joint, d=192, seed 1, 2000 steps, 59 falsifier verbatim)
  PASS. Val ppl ≥ 2.264 = KILLED as a scale win (85 is at its
  WT2 ceiling; more capacity buys nothing). Ablated < 1.2×
  intact = KILLED as a stack model at this size.
- Joint falsifier (both options, verbatim from 59): rcopy ≥ 90%
  AND MQAR > flat transformer 46.7% AND parity 100% at 16/32/64;
  sweep ≥ 40% at 64 pairs; ablations clean. Any leg below its
  85-joint number = the mechanism does not survive the new size;
  the WT2/WT-103 number is reported with that caveat attached.
- Smoke (both options): 200-step joint smoke (finite loss,
  rcopy > 6.25%) + a 5-step charlm dry run (finite loss, stack
  diagnostics print). If either fails, stop and fix the build —
  do not burn the headline. Option A additionally needs the two
  baseline probes to land sane before 85 runs.
- Verdict rule (stated up front, per option): all bars pass =
  PASS (the hybrid's win survives scale). WT2/WT-103 bar misses
  but ablation + joint hold = KILLED as a scale win (the
  mechanism holds, the scale does not help). Joint guard fails =
  WEAKENED PASS at best (the LM number stands but the mechanism
  does not survive the new size).

## Prototype plan
- Option A build (only if picked): extend `train.py:_make_lm`
  with a `wikitext103` path (download WT-103 raw, ~500MB), add
  `--lm-data wikitext103` to `train_comp85_charlm.py` (recompute
  the vocab assert from the WT-103 union vocab — do NOT keep
  1153), re-sync the Kaggle dataset with the corpus included
  (push-kernel.sh `-r zip`). Baseline probes first, then the 85
  probe. Kernel `kaggle/kernel-comp85-wt103-d128`.
- Option B build (only if picked): no new code — the 85 trainers
  already take `--d` / `--steps`. Kernel
  `kaggle/kernel-comp85-wt2-d192` (3000 steps, d=192).
- Both options: claim the job in comms/tasks.md before building
  (coordination rule). One training at a time (box rule).
  Checkpoint with `--resume --ckpt-interval 500` on joint
  headlines. Estimator warning: the joint guard at d=128/d=192
  will likely be GPU-routed by the estimator (same ~9.5×
  overstatement pattern as comp81_joint in matrix27) — re-run
  with `--force-cpu` when reached; close calls get decided on
  CPU.
- Params recorded BEFORE running: d=192 WT2 model 2,019,818
  (computed Nov 19 from the param count via the venv python —
  `Comp85Model(d=192, vocab=1153)`); d=128 WT2 model 1,025,450
  (85's recorded number). Option A params: same as 85 d=128
  modulo the WT-103 vocab resize, recorded at build time.
- Cost control: Option A ≈ loader build + 3 Kaggle probes
  (~40 min wall each + queue). Option B ≈ joint guard (~1–2 h
  CPU at d=192, or Kaggle by the routing rule) + one WT2 probe
  (~60–80 min Kaggle wall at d=192 / 3000 steps). If the joint
  guard fails, the LM probe still runs (the LM half is
  independently informative) — do not stop after the guard.

## Sources
- Candidate 85 (Nov 19, 2026): joint PASS (rcopy 100%, MQAR
  89.77%, parity 100%, sweep 61.94% at 64); WT2 val ppl 2.264 /
  test 2.337 at d=128, 1500 steps, seed 0; stack-ablated val
  10.03 (4.43×); params 1,025,450 at d=128 / 218,281 at d=64.
- TRM+TTT WT2 val 2.862 / test 2.935; transformer WT2 val 8.847
  / test 8.946 (both Nov 17, 2026, same eval).
- notes.md (Nov 18, 2026): WikiText-103 (100M tokens) is the
  next step up from Tiny Shakespeare / WikiText-2; FineWeb-Edu /
  a FineWeb slice is the pick if we scale up a real test.

## Result (fill in only after running it)

**Verdict: NOT RUN — open question, awaiting Thomas's pick
(Option A WT-103 vs Option B WT2 d=192 / 3000 steps).**
