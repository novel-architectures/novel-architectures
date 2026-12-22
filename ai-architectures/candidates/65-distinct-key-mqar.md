# Candidate 65 — Distinct-Key MQAR Probe

## Idea

The load "collapse" may be the task, not the read. `batch_mqar2` draws keys
iid uniform over vocab 64, so at 128 pairs nearly every queried key collides
with another pair carrying a different value — the query is ambiguous and no
model can beat the key-collision ceiling (~45% at 128 pairs, see
`ai-architectures/results/mqar-key-collision-ceiling.md`). 52a's gap to that
ceiling is roughly flat (~3–8 pts) across loads, which says the read holds up
and the task gets ambiguous.

This candidate removes the ambiguity and re-measures: MQAR with keys sampled
**without replacement** per store, so every query key is unique and the
ceiling is 100% at every load. Same read as 52a (train at load, task loss
only), same 2000 steps, retrained on the distinct-key task.

## Mechanism

- Task variant only: `batch_mqar2_distinct` — keys drawn without replacement
  from vocab 64 (cap: 64 pairs per store at vocab 64; for the 128-pair probe
  use vocab 256 for keys, values stay vocab 64 — or cap the probe at 64
  pairs, see falsifier).
- Read: 52a as-is (`train_load52.py`, `--train-pairs` matching the eval
  load, lam 0.0). No new architecture. This is a measurement, not a model.

## Falsifier

On distinct-key MQAR, the 52a read trained at the eval load:

- MQAR at 128 pairs ≥ 90% (or ≥ 90% at 64 pairs if the probe caps at 64),
  AND the sweep 8 → 128 drops ≤ 5 pts.

If it holds: the collapse was the ceiling — the read was never collapsing,
and every load falsifier in the run needs re-baring ceiling-aware. If it
still collapses with the same shape (sweep falling 20+ pts from 8 to 128),
the read is the problem after all and the ceiling note's mechanism read is
wrong. Either way the probe settles it; there is no soft middle.

## Diagnostics to watch

- Per-load train loss (should stay low at all loads if the read is fine).
- Hit rate at 64/128 pairs — if hits stay ~95%+ while accuracy falls, the
  failure is discrimination, not retrieval.
- Gap between the distinct-key sweep and the collision sweep at matched
  loads — that gap IS the ceiling's contribution, measured directly instead
  of simulated.

## Queue note

Prototype after the ceiling note lands: `train_mqar_distinct.py` (task
variant + 52a read, smoke 200 steps first). If the probe confirms the
ceiling story, the next fresh model candidate inherits ceiling-aware bars
(judge by gap-to-ceiling, not raw %); if it refutes it, the queue goes back
to reads, and the ceiling note gets corrected in the repo.

## Result (fill in only after running it)

HEADLINE DONE 2026-11-17 ~07:24 EST — CLEAN PASS. Kaggle GPU (T4, kernelId 145589931, 2000 steps tp128/kv256/lam 0.0, seed 0, 3008.4 s): MQAR 99.80%, pair sweep 99.88/99.88/99.84/99.79/99.54/99.80% at 4/8/16/32/64/128 — drop 8→128 is 0.08 pts (bar ≤5), 128-pair 99.8% (bar ≥90%). falsifier_distinct_sweep: PASS-CEILING-CONFIRMED. Hit rates 99.0/93.6/90.9% at 8/64/128, margins +3.34/+2.99/+2.77, read ablation → 1.6%, key spread 0.152. The collapse was the ceiling: with distinct keys the read holds ~99.8% at every load. Every load falsifier in the run now needs re-baring ceiling-aware (judge by gap-to-ceiling, not raw %); 60/61 kills get the second look Cosmo promised if 65 confirmed. Result JSON: ai-architectures/results/torch-mqar65-distinct-mqar-lam0.0-tp128-kv256.json.
