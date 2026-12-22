# Candidate 08 — TTT + DeltaNet + Attention Hybrid

## Name
TTT + DeltaNet + Attention Hybrid

## Core mechanism (in plain words)
All three mixing styles in one 4-layer stack: TTT fast-weight
layer, DeltaNet layer, DeltaNet layer, attention layer. The idea
is that the three mechanisms cover different timescales — TTT
adapts within a chunk, DeltaNet carries a compressed state across
chunks, attention retrieves exactly — and stacking them gives the
model all three tools instead of forcing one mechanism to do
everything.

## Why it could beat a transformer
- It is the most diverse stack we have tested. If the mechanisms
  are complementary rather than redundant, the combination should
  beat any single-mechanism model on at least one task, and
  possibly on both recall and language modelling.
- It is also the most honest test of the "kitchen sink" hypothesis:
  if even this does not beat the transformer, the problem is not
  missing mechanisms, it is something about how they compose.

## What it would fail at
- Three different recurrent mechanisms may interfere: the TTT
  layer's updates and the DeltaNet layers' gates are both learned,
  and their interaction could be unstable or just redundant.
- Slowest model in the run (4 layers, two sequential recurrent
  types), so the least training affordable per token of budget.

## What would falsify it (a test that could kill it)
- If it does not beat the best single-mechanism model on either
  task (TTT's 5.47 perplexity on char-LM, transformer's 46.7% on
  MQAR), the diversity adds complexity for nothing. Kill it.
- If it diverges or is unstable at the default learning rate, the
  composition itself is the problem.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "ttt_delta_hybrid" —
  [TTT, Delta, Delta, Attention], d=64.
- Tasks: MQAR (2000 steps), char-LM (1500). Running in matrix5.

## Result (fill in only after running it)

Run Nov 15, 2026 (matrix5, d=64):

| Task | Result | Baseline it was judged against |
|------|--------|-------------------------------|
| MQAR 2000 | **22.0%** (loss 2.72, 631s) | transformer 46.7%, TTT 14.2%, hybrid31 13.0% |
| Char-LM 1500 | **3.27 ppl** / 64.7% next-char (2435s) | TTT 5.47, hybrid31 6.89, transformer 9.96 |

**Verdict: SURVIVED — the strongest candidate in the whole run.**
Its falsifier was: beat the best single-mechanism model on either
task (TTT's 5.47 ppl on char-LM, transformer's 46.7% on MQAR) or
die. Char-LM 3.27 beats TTT's 5.47 by a wide margin — the best
language-modelling number of any model tested in either phase,
at 183k params and 64.7% next-char accuracy. MQAR 22.0% does not
beat the transformer, but it is the best recall number of any
non-transformer model in the run (next best is 14.5%), so the
diversity is doing *something* for retrieval too: the three
mechanisms are complementary, not just redundant. It did not
diverge at the default learning rate, so the composition is
stable. The kitchen-sink hypothesis is not dead — this is the
one stack where adding mechanisms actually helped on both tasks.
It still loses to the transformer on recall by more than 2x, so
it is a survivor, not a winner.
