# Candidate 285 — Cross-block delta state carry (depth-threaded state)

> Design Dec 16, 2026 after 281/282/283 add-on kills.
> Queued NOT launched, behind 280/284.

## Hypothesis
Every 263 block starts its matrix state at S=0 and must
rebuild context from the residual stream. Thread the
state through depth: block i+1 initializes S0 = a * S_i
(final state of block i, same H4 dk32 dv64 geometry,
a learned per-block scalar init 0.1), so deeper blocks
start with the associative memory shallower blocks built
instead of re-deriving it. Beats plain 263 by >0.05 val
at matched 3000 steps d255, params ~identical (5 scalars).

## Why novel / not closed
Not multi-stream residual (253 killed: parallel streams),
not depth reads (257: +0.016), not state erase (283:
zeroing state, killed — this is the opposite direction,
preserving state across depth). State-as-depth-channel
is untested in this run.

## Arms / gates
- (b) state-carry delta; (c) DECISIVE plain 263 (S0=0);
  (d) shuffled-carry control: S0 from a permuted sequence
  in the batch (carry content must matter, not just
  nonzero init scale).
- Chunk16 scan takes S0 input (one-line change, equiv vs
  loop with S0 asserted); lr probes 600 exact schedule,
  timing guard, leak gate (carry is same-sequence past
  only; future-swap must still pass 0.0), grad probe
  (carry scalar + block0 grads nonzero), learned a per
  block reported (a->0 = mechanism refused, kill reading).
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est ~2.3h; Kaggle post-refresh or AWS under $200 cap.
