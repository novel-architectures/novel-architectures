# MQAR-64 Screen Brief (2026-11-26)

**Status: batch launched and running. The distinct 32-pair control
scored 99.995% held-out (results/mqar-32d-c1-comp101.json) — even
distinct keys at 32 pairs is too easy for comp101. This batch
doubles the load to 64 pairs, distinct keys (ceiling 100%), to
actually separate the mechanisms. Results land as the batch
progresses (~2.5-3 hours per candidate at this load).**

## Why 64-pair

The recall task keeps saturating for comp101:

| task | comp101 held-out | ceiling |
|---|---|---|
| 8-pair, colliding | 94.94% | ~94.8% |
| 16-pair, colliding | 88.86% | ~89.5% |
| 32-pair, DISTINCT | **99.995%** | 100% |

The distinct 32-pair control (2000 steps, 55 min, final train
loss 0.0010, eval loss 0.0005) is essentially perfect — 99.995%
held-out accuracy. The 32-pair batch was killed after the control
landed (reset/xlstm/focus never ran, because they would all tie
at ~100%). Distinct keys removed the collision confound, but 32
pairs is still not enough load to stress comp101's memory.

The next step is **64-pair distinct** (same Candidate 65
construction, `tasks.batch_mqar2_distinct`): keys sampled WITHOUT
replacement, ceiling 100%, pure memory capacity for 64 pairs.
key_vocab=64 fits exactly 64 distinct keys (a permutation of the
full vocab), so the model vocab stays 64 and the architecture is
unchanged. If comp101 lands well below 100% here, the variants
can separate; if it is at ~100% again, the next step is 128-pair
distinct (key_vocab 256).

## The harness

No trainer changes needed — `train_comp85_mqar.py` already
accepts `--n-pairs`, `--n-queries`, `--distinct`, `--key-vocab`
(default 64). The 64-pair runner
(`scripts/cpu-screen/run_mqar64d_screen_batch.sh`) mirrors the
32-pair distinct runner but passes `--n-pairs 64 --n-queries 64
--distinct`. Batch file `scripts/cpu-screen/batch-mqar64d.txt`.

For the transformer baseline, added to `tasks.py`:
`batch_mqar64_distinct` (calls `batch_mqar2_distinct` with
n_pairs=64, n_queries=64) + `get_batch("mqar64d")` +
`VOCAB["mqar64d"] = 64`, and `DEFAULT_STEPS["mqar64d"] = 2000`
in `train.py`. So the baseline runs via `train.py --model
transformer --task mqar64d --steps 2000`, on the SAME distinct
64-pair task as the comp101 control (fair framing, unlike the
32-pair baseline which was on the colliding task).

Protocol v1 (MQAR screen, fixed): d=64, batch 64, steps 2000,
lr 2e-3, seed 0, CPU, AdamW wd 0.01, cosine, grad clip 1.0.
Train seed 1000+step; held-out eval 10 fresh batches seed
90000+i. Distinct 64-pair: n_pairs=64, n_queries=64, seq 193.

## Verification (before launch)

Task construction checked directly (get_batch "mqar64d"):
seq len 193 (= 2*64 + 1 + 64); mask sums to exactly 64 per row,
at positions 129..192 — all AFTER the pairs (0..127) and the
separator (128), so causal by construction; all 64 keys distinct
(a permutation of 0..63); separator token 63 at position 128.
Same construction as the 32-pair distinct task, just n_pairs=64.

Smoke test (30 steps, comp101, distinct 64-pair): runs clean,
task `"mqar_distinct"`, heldout accuracy 20.4% after 30 steps
(random is ~1.6%), eval loss 3.52, lattice gates engaging
(0.51/0.52/0.52). It is learning, not stuck and not trivial —
the task is hard enough at 30 steps. Runtime ~177s for 30
steps, so a full 2000-step run is ~2.5-3 hours per candidate
(longer sequences than 32-pair's ~55 min).

Leak-check PASS on the control config (`--lattice
--causal-ttt`, d=64): max logit diff 0.000e+00 at both cuts
(t=8, t=24). No new model code in this batch — same flags the
gate already passes — so the check is a re-confirmation, not a
new gate.

## Batch launched (distinct 64-pair, batch-mqar64d)

Runner: `scripts/cpu-screen/run_mqar64d_screen_batch.sh`
(batch-mqar64d.txt). Launched 2026-11-27T00:32Z (after a
VM restart killed the first launch at 00:30Z), background.
Log: `logs/mqar64d-screen-batch-mqar64d.log`.

| candidate | flags | status |
|---|---|---|
| 64d-c1-comp101 | --lattice --causal-ttt | running (control) |
| 64d-reset | + --lattice-reset | queued |
| 64d-xlstm | + --ttt-xlstm | queued |
| 64d-focus | + --ttt-focus | queued |

Transformer baseline (train.py, mqar64d, 2000 steps) also
running in parallel (PID 1796); result will be
`results/torch-transformer-mqar64d.json`. For context the
transformer was 46.7% on 8-pair (colliding) and 22.7% on
16-pair (colliding), so 64-pair distinct should be lower
still — the framing gap should be large.

ETA: ~2.5-3 hours per candidate, ~10-12 hours for the full
4-candidate batch (plus the transformer in parallel). The
control result should land ~03:00-03:30Z.

## What the numbers will decide

- If 64d-c1-comp101 lands well below 100% (e.g. 60-90%),
  the distinct task separates: a variant clearly above
  comp101 is a real recall win; clearly below is a recall loss.
- If it lands at ~99-100%, even distinct 64-pair is saturated
  and the next step is 128-pair distinct (key_vocab 256,
  vocab 256, seq 385) — the task construction already notes
  this path.
- The transformer baseline frames the gap: comp101 should be
  far above it, as on 8/16/32-pair.

## Note: VM restarts keep killing batches

The 32-pair batch was killed by a runtime restart on Nov 26
~20:26Z (16-pair variants lost), and the 64-pair batch's FIRST
launch was killed by another restart on Nov 27 ~00:31Z (VM
uptime reset to 1 min; the control had only printed its MODEL
DEVICE line). The batch was relaunched at 00:32Z and is
running. If the VM restarts again mid-batch, relaunch the
batch runner with the same command — it resumes from the
next un-run candidate (results are written per candidate,
so completed ones are not re-run). The 32-pair control
result (99.995%) is filed at
`results/mqar-32d-c1-comp101.json` and is NOT re-run.

## Files

- Runner: `scripts/cpu-screen/run_mqar64d_screen_batch.sh`
- Batch: `scripts/cpu-screen/batch-mqar64d.txt`
- Tasks (mqar64d + VOCAB): `prototypes/torch_lab/tasks.py`
- Train (DEFAULT_STEPS): `prototypes/torch_lab/train.py`
- Logs: `logs/mqar64d-screen-batch-mqar64d.log`,
  `logs/mqar64d-transformer.log`, `logs/mqar64d-launch2.log`
- Results (when they land): `results/mqar-64d-*.json`,
  `results/torch-transformer-mqar64d.json`
- Reference (do not re-run): `results/mqar-32d-c1-comp101.json`
  (99.995% held-out, distinct 32-pair control)
