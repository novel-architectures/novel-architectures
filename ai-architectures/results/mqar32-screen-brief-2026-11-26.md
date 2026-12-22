# MQAR-32 Screen Brief (2026-11-26)

**Status: batch launched and running. The 8-pair (94.9%) and 16-pair
(88.9%) MQAR tasks are saturated for comp101 — both at their
key-collision ceilings. This batch uses DISTINCT keys (ceiling
100%) at 32 pairs to actually separate the mechanisms. Results
land as the batch progresses (~70 min per candidate).**

## Why 32-pair, and why distinct keys

The 8-pair and 16-pair MQAR tasks cannot distinguish mechanisms
for comp101 because they are saturated at their key-collision
ceilings (~94.8% and ~89.5%). With keys drawn iid over a 64-token
vocab, a fraction of queries have colliding keys, and a colliding
query is a coin flip — so even a perfect model caps below 100%.
At 32 pairs the colliding ceiling is only ~79%, which compresses
scores and can saturate the variants again.

The clean fix is **distinct keys** (Candidate 65,
`tasks.batch_mqar2_distinct`): keys sampled WITHOUT replacement
per store, so every query key is unique and the ceiling is 100%
at every load. The task then measures pure memory capacity for
32 pairs, with no collision confound. The distinct variant was
already in `tasks.py` (with a note to use key_vocab 256 for a
128-pair probe) but was never wired into the MQAR trainer — this
batch wires it in.

## The harness

`prototypes/torch_lab/train_comp85_mqar.py` now accepts
`--distinct` (plus `--key-vocab` / `--val-vocab`, default 64).
When set, it calls `get_batch("mqar_distinct", ...)` instead of
`get_batch("mqar", ...)`; the model vocab is
`max(key_vocab, val_vocab)` so it covers the largest token.
For 32-pair and 64-pair, key_vocab=64 suffices (32/64 distinct
keys fit in 64), so the model vocab stays 64 and the
architecture is unchanged. The result dict records
`"task": "mqar_distinct"`, `"distinct": true`, and the vocabs,
so results are self-describing. No new model code — the flags
are the same ones the leak-check gate already passes — so no
new leak-check is needed; the distinct task is causal by the
same construction (keys/values in the pairs section, before
the separator, so legitimately in the past at every query).

Also added to `tasks.py`: `batch_mqar32` + `get_batch("mqar32")`
+ `VOCAB["mqar32"] = 64`, so the transformer baseline can run
via `train.py --model transformer --task mqar32 --steps 2000`.

Protocol v1 (MQAR screen, fixed): d=64, batch 64, steps 2000,
lr 2e-3, seed 0, CPU, AdamW wd 0.01, cosine, grad clip 1.0.
Train seed 1000+step; held-out eval 10 fresh batches seed
90000+i. Distinct 32-pair: n_pairs=32, n_queries=32, seq 97.

## Smoke test (validated)

Distinct 32-pair, 30 steps, comp101: runs clean, task
`"mqar_distinct"`, heldout accuracy 24.8% after 30 steps
(random is ~1.6%), eval loss 3.40, lattice gates engaging.
Runtime ~67.5s for 30 steps + eval, so a full 2000-step run
is ~70 min per candidate at this load (longer sequences than
16-pair's ~28 min).

## Batch launched (distinct 32-pair, batch-mqar32d)

Runner: `scripts/cpu-screen/run_mqar32d_screen_batch.sh`
(batch-mqar32d.txt). Launched 2026-11-26T20:34Z, background.
Log: `logs/mqar32d-screen-batch-mqar32d.log`.

| candidate | flags | status |
|---|---|---|
| 32d-c1-comp101 | --lattice --causal-ttt | running (control) |
| 32d-reset | + --lattice-reset | queued |
| 32d-xlstm | + --ttt-xlstm | queued |
| 32d-focus | + --ttt-focus | queued |

Transformer baseline (train.py, mqar32, 2000 steps) also
running in parallel; result will be
`results/torch-transformer-mqar32.json`. For context the
transformer was 46.7% on 8-pair and 22.7% on 16-pair, so
32-pair should be lower still.

A colliding 32-pair control (batch-mqar32.txt, runner
`run_mqar32_screen_batch.sh`) is also prepared but NOT
launched — the distinct batch is the primary test; run the
colliding control later only if the continuity number is
needed.

## What the numbers will decide

- If 32d-c1-comp101 lands well below 100% (e.g. 60-85%),
  the distinct task separates: a variant clearly above
  comp101 is a real recall win; clearly below is a recall loss.
- If it lands at ~99-100%, even distinct 32-pair is saturated
  and the next step is 64-pair distinct (key_vocab 64 still
  fits) or 128-pair (key_vocab 256).
- The transformer baseline frames the gap: comp101 should be
  far above it, as on 8/16-pair.

## Note: 16-pair batch killed by a runtime restart

The 16-pair batch (batch-mqar3: 16-reset, 16-xlstm, 16-focus)
was killed mid-run by a runtime restart on Nov 26 ~20:26Z.
16-reset reached step 1500/2000 but never wrote its result
JSON; 16-xlstm and 16-focus never started. No 16-pair variant
results exist. They are NOT relaunched — they were expected
to land at the same ~88-89% ceiling (low value), and the
distinct 32-pair batch is the better test. The 16-pair
comp101 control (88.86%) is filed.

## Files

- Trainer (distinct flag): `prototypes/torch_lab/train_comp85_mqar.py`
- Tasks (mqar32 + VOCAB): `prototypes/torch_lab/tasks.py`
- Runners: `scripts/cpu-screen/run_mqar32_screen_batch.sh`,
  `scripts/cpu-screen/run_mqar32d_screen_batch.sh`
- Batches: `scripts/cpu-screen/batch-mqar32.txt` (colliding,
  prepared, not launched), `scripts/cpu-screen/batch-mqar32d.txt`
  (distinct, running)
- Logs: `logs/mqar32d-screen-batch-mqar32d.log`,
  `logs/mqar32d-run.log`, `/tmp/mqar32-transformer.log`,
  `/tmp/mqar32d-smoke.log`
- Results (when they land): `results/mqar-32d-*.json`,
  `results/torch-transformer-mqar32.json`
