# Candidate 284 — Vector (per-value-channel) beta delta write

> Design Dec 16, 2026 after 281/282/283 add-on kills.
> Queued NOT launched, behind 280. Plain 263 stands;
> gates/timescales/regularizers earned nothing, so this
> changes the write equation itself.

## Hypothesis
263 beta is one scalar per head per token: every value
channel is corrected at the same rate, though resid ratio
~0.99 says correction barely lands. Per-channel beta
(beta in R^dv per head, from Wbeta d->H*dv) lets channels
that store stable features write hard while noisy channels
barely write. Beats plain 263 by >0.05 val at matched
3000 steps d255. Chunkwise form: one triangular system per
dv channel (batched solve, C=16), same chunk16 scan.

## Why novel / not closed
Not surprise gating (281: scalar gate on when to write,
killed), not timescale partition (282: alpha ranges,
killed). This is write-strength resolution inside the
delta rule; scalar-beta is the special case.

## Arms / gates
- (b) vector-beta delta; (c) DECISIVE plain 263 scalar
  beta; (d) shuffled-channel beta control: same beta
  vectors with dv channels permuted per head (channel
  identity must matter, not just extra beta capacity).
- Param-match: Wbeta grows d*H -> d*H*dv (+~61k, ~3%);
  width trim d255->d247-ish to match 1,876,593 within
  0.5%, exact counts asserted pre-leg.
- Chunk16, lr probes 600 exact schedule, timing guard
  first (batched per-channel solve is the cost risk;
  abort if projected >4h), leak/equiv (vs loop form)/
  grad gates, beta channel spread reported (collapse to
  near-scalar = mechanism failure).
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est ~2.3-3h; Kaggle post-refresh or AWS under $200 cap.
