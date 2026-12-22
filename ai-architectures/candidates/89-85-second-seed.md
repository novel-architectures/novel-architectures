# Candidate 89 — 85 Second Seed (joint seed 0 + WT2 seed 1)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 87. This is the replication
> follow-up to 85 (Nov 19, 2026): 85 passed the joint on seed 1
> and the WT2 probe on seed 0, one seed each. 89 runs each leg on
> its second seed, so after 89 every leg of 85 has two seeds.

## Name
85 Second Seed (the hybrid, unchanged, each leg re-run once on
the seed the other leg already used)

## Core mechanism (in plain words)
There is no new mechanism here. That is the point: 85's PASS
rests on one joint seed (1) and one WT2 seed (0). A single-seed
pass can be luck — a good init, a good data order. 89 re-runs
the joint from seed 0 (2000 steps, d=64, local CPU — the exact
mirror of 85's seed-1 joint) and the WT2 probe from seed 1
(1500 steps, d=128, Kaggle T4, TF32 off — the exact mirror of
85's seed-0 probe). No trainer changes: both 85 trainers are
reused verbatim. If both legs pass their bars again, 85 is a
two-seed result on both legs and the Matrix 28 base is solid.
If a leg fails, that leg is seed-sensitive — and that IS the
result, reported as such, not averaged away with the passing
seed.

## Why it could pass
- 85's margins are wide, not marginal. The joint cleared every
  leg by a lot (rcopy 100%, MQAR 89.77% vs the 46.7% bar,
  parity 100%, sweep 61.94% vs the 40% bar) and the WT2 probe
  beat its bar by 35% (2.26 vs ≤ 3.50) and beat TRM+TTT
  outright. Wide margins survive a seed change; marginal ones
  do not.
- The precedent is good: 81 replicated from seed 0 on the joint
  (MQAR 91.07% seed 0 vs 89.24% seed 1 — seed 0 slightly
  stronger), and 86's joint guard passed at a shrunk width.
  The stack mechanism has replicated before.

## What it would fail at
- A seed could expose init-dependence. Candidate 68-joint
  passed recall/reverse-copy/parity at once from seed 1's init
  only (seed 0 failed) — the run has seen a real model that was
  init-dependent, and it was caught exactly this way, by a
  second seed. If 85's joint seed 0 collapses (or the WT2 seed-1
  probe lands far above 2.26), 85 is seed-sensitive and the
  Matrix 28 base needs a third seed or a different base.
- The two legs could disagree: joint seed 0 passes but WT2
  seed 1 fails (or vice versa). That is not a half-pass — each
  leg is judged on its own bar, and the verdict records the
  split leg by leg. Do not average the seeds into one number.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory, FIRST): 59's falsifier verbatim
  from seed-0 weights — rcopy ≥ 90% AND MQAR > flat
  transformer 46.7% AND parity 100% at 16/32/64; sweep ≥ 40%
  at 64 pairs; double-dissociation ablations clean. 2000 joint
  steps, d=64, seed 0, local CPU. Any leg below its 85 seed-1
  number by more than noise (MQAR −5 pts, sweep-64 −5 pts,
  parity < 100%) = the joint leg is seed-sensitive; reported as
  such, not as a pass.
- WT2 probe (mandatory): d=128, 1500 steps, seed 1, same eval
  as the 85 probe (10 val + 10 test batches, same seeds).
  Bars: val ppl ≤ 3.50 (same as 85's bar) AND stack-ablated val
  ppl ≥ 2× intact val ppl (the stack is still load-bearing on
  the second seed). Val ppl > 3.50 = the LM win does not
  replicate from seed 1. Ablated < 1.2× intact = the stack is
  decoration on this seed.
- Smoke: 200-step joint smoke, seed 0 (finite loss, rcopy >
  6.25%) + a 5-step WT2 dry run (finite loss). If either fails,
  stop and fix the build — do not burn the headline. Note the
  smoke and the headline share seed 0 here; the smoke is the
  early-kill check, not a separate result.
- Verdict rule (stated up front): joint seed 0 passes the full
  falsifier AND WT2 seed 1 val ppl ≤ 3.50 AND ablation ≥ 2× =
  PASS (85 is a two-seed result on both legs — the Matrix 28
  base is confirmed). One leg passes and the other fails =
  SPLIT (named leg by leg; the passing leg stands, the failing
  leg is seed-sensitive). Both fail = KILLED as a replicable
  result (85 was a one-seed artifact).

## Prototype plan
- Model/trainers: none new — reuse `train_comp85_joint.py`
  and `train_comp85_charlm.py` verbatim. Checkpoint prefix
  `comp85-joint` (seed-0 headline writes
  `results/torch-comp85-joint.json` — seed 0 is falsy, so no
  `-seed0` suffix, same naming quirk as 81's seed-0 joint;
  verified Nov 19 that this file does not exist yet, so no
  collision with 85's seed-1 result).
- Smoke: joint smoke 200 steps seed 0, local CPU, then WT2 dry
  run 5 steps. Criteria: finite loss, rcopy > 6.25%, stack
  diagnostics print.
- Headline: joint 2000 steps seed 0, d=64, local CPU,
  `--resume --ckpt-interval 500` (85's seed-1 joint took
  3166.7 s; expect ~3000 s), then WT2 probe 1500 steps seed 1,
  d=128, Kaggle T4 TF32 off. Kernel
  `kaggle/kernel-comp85-wt2-d128-seed1` (built from
  `train_comp85_charlm.py`; push via kaggle/push-kernel.sh
  `-r zip`). Claim the job in comms/tasks.md before running
  (coordination rule). One training at a time (box rule).
- Estimator warning: the estimator overstates comp85_joint
  ~9.5× (same pattern as comp81_joint in matrix27.spec). A
  joint headline estimated over ~90 min is CPU-decidable by
  recorded history — re-run with `--force-cpu` when reached,
  don't let the GPU-route stop block it. Close calls get
  decided on CPU.
- Cost control: worst case ≈ joint (~3000 s CPU, 85's number)
  + WT2 probe (~40 min Kaggle wall, 85's number). If the joint
  fails, the WT2 probe still runs (the LM half is independently
  informative) — do not stop after the joint.

## Sources
- Candidate 85 (Nov 19, 2026): joint seed 1 — rcopy 100%,
  MQAR 89.77%, parity 100% at 16/32/64, sweep 61.94% at 64,
  all dissociations clean, 3166.7 s local CPU. WT2 seed 0 —
  val ppl 2.264 / test 2.337, stack-ablated 10.03 (4.43×),
  1847.2 s Kaggle T4 TF32 off.
- Candidate 81 joint seed 0 (Nov 18, 2026): full falsifier
  PASS from seed 0 (MQAR 91.07% vs 89.24% seed 1) — the
  composition result replicates across seeds.
- Candidate 68-joint (Nov 16, 2026): passed all three tasks at
  once from seed 1's init only, seed 0 failed — the run's
  precedent for init-dependence caught by a second seed.

## Result (fill in only after running it)

**Verdict: NOT RUN — designed Nov 19, 2026; blocked behind the
candidate 88 open question (Thomas must pick WT-103 vs WT2
scale-up before Matrix 28 launches).**
