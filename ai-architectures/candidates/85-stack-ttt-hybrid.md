# Candidate 85 — 81 + TTT Hybrid (discrete stack + fast-weight LM, aimed at the WT2 gap)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 84. This is the direct follow-up
> to the 81 WikiText-2 probe (Nov 19, 2026): 81 beats the transformer
> on real text (val ppl 4.69 vs 8.85) but trails TRM+TTT (2.86), the
> run's LM crown holder.

## Name
81 + TTT Hybrid (81's discrete-stack column with the constant small
anchor, plus a TTT fast-weight layer in the recall column — the two
best mechanisms in the run, trained jointly)

## Core mechanism (in plain words)
81 and TRM+TTT are the run's two winners, and they win at different
things. 81's discrete stack is the best exact memory in the run
(MQAR ~91%, rcopy 100%, parity 100%, two seeds, two sizes) and its
stack is load-bearing on real text (kill it and WT2 val ppl goes
4.69 → 27.05). TRM+TTT is the best language modeler in the run
(WT2 val ppl 2.86 vs the transformer's 8.85) because its fast-weight
layer adapts per-chunk at test time. Neither has the other's strength:
81's stack learns its push/pop policy from the LM loss alone on text
and barely pops (pop ~0.1%); TRM+TTT has no exact structured memory
at all.

The hybrid stacks them in one model: the recall column gets a TTT
fast-weight layer (trm_ttt's exact layer, same chunk/hops), the
stack column is 81 verbatim (SCM layers + constant anchor w_act =
0.1 on rcopy steps), and the LM head reads the sum of both columns'
normalized states (the same sum the 81 WT2 probe used). Training is
multi-task: the joint legs (rcopy/MQAR/parity, 2000 steps, anchor
on) keep the stack honest, and the charlm leg (1500 steps, plain LM
loss, no anchor — no gold schedule exists for text) gets the TTT
strength. One variable changes from each parent at a time: the joint
falsifier isolates the stack half (same bars as the 81 joint), the
WT2 probe isolates the LM half (same eval as the 81 probe).

## Why it could beat a transformer
- It is the only candidate that combines the run's two proven wins
  instead of betting on a third new mechanism. The WT2 probe proved
  the stack helps real text (5.8x worse without it); TRM+TTT proved
  fast weights help real text (3.1x better than the transformer).
  If the two gains are even partly additive, the hybrid lands well
  under 4.69 — the bar is set to close half the gap to 2.86, not
  to beat TRM+TTT outright.
- The failure is informative in a way a new mechanism's is not. If
  the hybrid's WT2 lands between the parents (2.86 < ppl < 4.69),
  the gains are additive and the next step is tuning the mix. If it
  lands at or above 4.69, the stack and the fast weights interfere
  (the stack's growing memory fights the fast weights' per-chunk
  adaptation) and the combination line closes — that is a result
  about composition, not a null.
- The joint falsifier is already passed by one parent, so the
  hybrid's joint run is a guard, not a gamble: if the joint legs
  hold under the hybrid, the stack half survives contact with the
  TTT half.

## What it would fail at
- The two halves could interfere. The stack grows unbounded on text
  (mean depth 68) while TTT adapts per 16-token chunk; a stale,
  ever-growing stack read could drown the fast-weight signal, and
  the LM loss could then learn to ignore the stack (ablation gap
  collapses) or ignore the TTT layer. The stack-ablation diagnostic
  catches this: if ablated ppl is within 1.2x of intact ppl, the
  stack is decoration in the hybrid even though it was load-bearing
  in 81 alone.
- The joint legs could regress. The TTT layer shares the embedding
  and the LM head with the stack column; joint training could pull
  the shared parameters away from the exact tasks. The joint
  falsifier is the guard: any leg below its 81-joint number kills
  the hybrid as a joint model (it may still live as a pure LM
  probe, but the verdict records the split).
- It could be too slow or too big. Two columns + a TTT layer at
  d=128 is the heaviest model in the run; if the joint run exceeds
  ~2x 81's joint wall time (~2h CPU) it routes to Kaggle by the
  >90-min rule. The param ceiling (≤1.1M) is a hard bar, not a
  guideline — if the build comes in over it, shrink d before
  running, do not run over-ceiling.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory, FIRST): 59's falsifier verbatim from
  the hybrid weights — rcopy ≥ 90% AND MQAR > flat transformer
  46.7% AND parity len 32 > 80% in ONE model, 2000 joint steps;
  MQAR sweep ≥ 40% at 64 pairs; parity 100% at 16/32/64;
  double-dissociation ablations clean. Any leg below its 81-joint
  number = KILLED as a joint model.
- WT2 probe (mandatory): d=128, 1500 steps, seed 0, same eval as
  the 81 probe (10 val + 10 test batches, same seeds). Bars: val
  ppl ≤ 3.50 (beats 81's 4.69, closes at least half the gap to
  TRM+TTT's 2.86) AND stack-ablated val ppl ≥ 2× intact val ppl
  (the stack is still load-bearing in the hybrid). Val ppl > 4.69
  = KILLED as an LM improvement (no gain over 81 alone).
  Ablated ppl < 1.2× intact = KILLED as a stack model (the stack
  is decoration in the hybrid).
- Param ceiling (mandatory, recorded before running): params ≤
  1.1M. Over ceiling = do not run; shrink d and re-record.
- Smoke: 200-step joint smoke (finite loss, rcopy > 6.25%) + a
  5-step WT2 dry run (finite loss, stack diagnostics print). If
  either fails, stop and fix the build — do not burn the headline.
- Verdict rule (stated up front): joint passes all legs AND WT2
  val ppl ≤ 3.50 AND ablation ≥ 2× = PASS (the hybrid is the new
  all-rounder — it replaces 81 as the base for Matrix 28). Joint
  fails but WT2 passes = WEAKENED PASS (LM-only model; the stack
  half does not survive the hybrid). WT2 > 4.69 = KILLED (the
  halves interfere; the combination line closes).

## Prototype plan
- Model: Comp68Model + a TTT fast-weight layer in the recall
  column (trm_ttt's layer, same chunk=16, hops=1). The LM head
  reads ln_recall(h_r) + ln_stack(h_s), as in the 81 WT2 probe.
  New file: `comp85.py` (model) + `train_comp85_joint.py`
  (81 joint trainer + TTT layer) + `train_comp85_charlm.py`
  (81 charlm probe trainer + TTT layer). Wire checkpoint.py from
  the first build (`--resume` + `--ckpt-interval`, `resumed_from`
  in the result JSON).
- Smoke: joint smoke 200 steps seed 0 + WT2 dry run 5 steps.
  Criteria: finite loss, rcopy > 6.25%, stack diagnostics print.
- Headline: joint 2000 steps seed 1 (81's joint seed), then WT2
  probe 1500 steps seed 0 (same eval as the 81 probe). Local CPU
  for the joint if under ~90 min, else Kaggle by the routing rule;
  WT2 on Kaggle T4 (TF32 off), same as the 81 probe. Claim the job
  in comms/tasks.md before building (coordination rule). One
  training at a time (box rule).
- Cost control: worst case ≈ joint (~3000 s CPU, 81's number) +
  WT2 probe (~40 min Kaggle wall, 81's number). If the joint
  fails, the WT2 probe still runs (the LM half is independently
  informative) — do not stop after the joint.

## Sources
- Candidate 81 (Constant Small Anchor): the stack half — joint
  PASS on both seeds at d=64 and d=128; WT2 val ppl 4.69 /
  test 4.89 (Nov 19, 2026).
- TRM+TTT (candidate 18): the LM half — WT2 val ppl 2.862 /
  test 2.935 (Nov 17, 2026), the run's best language modeler.
- Candidate 81 WT2 probe findings: stack-ablated val ppl 27.05
  vs 4.69 (load-bearing); pop ~0.1% on text (growing memory).

## Result

**Verdict: PASS — Nov 19, 2026. Joint passes the full 59 falsifier
AND WT2 val ppl 2.26 (bar ≤ 3.50) AND stack ablation 4.43× (bar
≥ 2×). The hybrid is the new all-rounder — it replaces 81 as the
base for Matrix 28. It also beats TRM+TTT on WT2 (2.26 vs 2.86),
so it takes the run's LM crown too.**

- Build: `prototypes/torch_lab/comp85.py` (Comp68Model + trm_ttt's
  exact TTTFastWeightLayer, chunk=16, in a Block after the two
  TwoHop reads in the recall column — 81's recall column is a
  verbatim prefix; TTT ablation bypasses the block, reducing the
  recall column to 81's) + `train_comp85_joint.py` (81 joint +
  TTT params owned by mqar in the gradient assembly; read
  ablation also bypasses TTT) + `train_comp85_charlm.py` (81
  charlm + TTT; LM logits via `model.charlm_logits`). Checkpoint
  prefix `comp85-joint`, `--resume --ckpt-interval 500`.
- Params (recorded BEFORE running): joint d=64 218,281; WT2 d=128
  1,025,450 — both ≤ 1.1M ceiling. TTT block: 148,609 at d=128.
- Smoke: joint 200 steps seed 0, 318.3 s, smoke_pass TRUE
  (rcopy 49.9%, MQAR 79.2%, parity 100% at 16/32/64, all three
  dissociations clean). WT2 dry run 5 steps CPU: finite loss
  5.53, stack diagnostics print (depth 36.4/31.1).
- Joint headline: 2000 steps seed 1, d=64, local CPU, 3166.7 s,
  resumed_from null (clean run). rcopy 100%, MQAR 89.77%,
  parity 100% at 16/32/64, sweep 61.94% at 64 pairs (34.53% at
  128). Family PASS, sweep PASS-HOLDS-40-AT-64, parity
  PASS-100-AT-16-32-64, all three dissociations clean (read
  ablation MQAR 89.77 → 1.45%, stack ablation rcopy 100 →
  6.41%, register ablation parity 100 → 48.59%). vs 81's seed-1
  joint: MQAR +0.5 (89.77 vs 89.24), sweep-64 +0.3 — the TTT
  layer costs the joint nothing. Result:
  `results/torch-comp85-joint-seed1.json`.
- WT2 probe: 1500 steps seed 0, d=128, Kaggle T4, TF32 off,
  1847.2 s. Val ppl 2.264 / test 2.337 — beats 81 (4.690/4.886)
  by ~2× and beats TRM+TTT (2.862/2.935), the previous LM
  crown holder. Stack-ablated val ppl 10.03, 4.43× intact — the
  stack is still load-bearing in the hybrid. Stack diag on val:
  mean depth 38.8/29.8, push 36.1%/29.7%, pop 5.8%/6.5% (vs
  81's ~0.1% pops — the hybrid actually pops on text). Kernel
  `kaggle/kernel-comp85-wt2-d128` (charlesblob/arch-comp85-wt2-d128,
  v1; queued ~28 min, ran ~32 min). Result:
  `results/torch-comp85-charlm-d128-wt2.json`.
- Note: the gains are more than additive in the hoped direction —
  the hybrid beats BOTH parents on WT2, not just landing between
  them. The two halves do not interfere; they compose.
