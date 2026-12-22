# MQAR key-collision ceiling — the load "collapse" is mostly the task

## The observation

`batch_mqar2` draws pairs iid uniform over vocab 64: `pairs ~ U{0..63}^2`.
A query carries only the key token — no position, no pair index. When a key
appears in `m` pairs with different values, the query is ambiguous: the best
any model can do is guess the modal value among the `m` pairs sharing the key.
So MQAR has an information-theoretic ceiling that falls with load, before any
model is involved.

## Method

Oracle ceiling = expected modal-value share among pairs sharing the queried
key, simulated over 3000 random stores per load (vocab 64, same generator as
`batch_mqar2`). The oracle sees the full store; it is the best achievable
accuracy given only the query key.

## Ceiling vs best models

| pairs | ceiling | 52a | gap | 53a | gap | 61b | gap |
|------:|--------:|----:|----:|----:|----:|----:|----:|
| 4     | 97.9%   | 91.6% | 6.3 | 92.2% | 5.7 | 87.5% | 10.4 |
| 8     | 94.6%   | 90.4% | 4.2 | 89.1% | 5.5 | 83.8% | 10.8 |
| 16    | 89.2%   | 85.7% | 3.5 | 84.2% | 5.0 | 78.8% | 10.4 |
| 32    | 79.1%   | 71.1% | 8.0 | 75.1% | 4.0 | 72.2% | 6.9 |
| 64    | 64.5%   | 61.5% | 3.0 | 55.7% | 8.8 | 55.2% | 9.3 |
| 128   | 45.0%   | —     | —   | 40.4% | 4.6 | 42.1% | 2.9 |

(60a at 8 pairs: 94.1%, gap 0.5 — essentially at ceiling.)

## Reading

- The sweep's fall is mostly the ceiling falling (94.6% → 45.0% from 8 to
  128 pairs), not the read failing. 52a's gap to ceiling is roughly flat
  (~3–8 pts) across loads: the read holds up, the task gets ambiguous.
- 61b at 42.1% is 94% of the 128-pair ceiling. 53a at 40.4% is 90%.
- The falsifier bars at 128 were set blind to the ceiling — and two of them
  were literally impossible: 60's and 61's "beat 53a by ≥5 pts at 128" bar
  demands 45.4%, above the 45.0% ceiling. 61b missing it by 3.3 pts is not a
  model failure; the bar cannot be cleared by any model on this task.
- Same for the 64 re-bar: 42.1% is 94% of ceiling, so judging 64's control
  headline against it leaves ~3 pts of headroom total.

## What this does NOT overturn

- 52a's PASS stands (falsifier bars at 64 were below the ceiling, and it
  beat trm_attn on MQAR). 53a's weakened pass stands.
- 60/61's kills need a second look, not an overturn by fiat: 61b missed the
  8-pair guard too (83.8% vs ≥90%, ceiling 94.6% — clearable, but hard), so
  the kill has a leg independent of the impossible +5 bar. Cosmo to weigh in.
- The models are still 3–9 pts below ceiling at every load, so there is real
  retrieval headroom — it is just load-independent, not a collapse.

## Next

Candidate 65 (Distinct-Key MQAR probe): sample keys without replacement per
store so the ceiling is 100% at every load, retrain the 52a read on it. If
the sweep holds flat, the collapse was the ceiling; if it still collapses,
the read is the problem after all. See
`ai-architectures/candidates/65-distinct-key-mqar.md`.
