# Candidate 262 — Context-mixture embedding bounded conv LM

> Design Dec 15, 2026 ~00:45 EST during 255 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 256-261; driver dispatches.
> Evidence: embedding is a single fixed vector per char
> in every candidate so far (239 factorized it, 240
> added position; neither made it context-dependent).
> Same char means different things after different
> predecessors (space after period vs mid-word); the
> trunk must synthesize that in block 1 from additive
> taps. A prev-char-conditioned mixture at the embedding
> gives pair identity at layer 0, parametric like 255
> but at the input, not in every block.

## Hypothesis (one line)

214-form trunk whose input embedding is base emb(x_t)
plus a prev-char-selected mixture of K=4 low-rank
per-char offsets beats exact fixed-embedding trunk by
>0.1 val ppl at proof scale at matched params, because
context-dependent input features capture char-pair
identity the additive trunk pays depth for.

## Why different / closed axes avoided

Not 239 (context selection, not factorization), not
219 tables (parametric mixture, no hash capacity), not
255 (input locus only, blocks stay exact additive;
255's in-block product is a separate axis), not
attention/state/retrieval (selector sees only x_{t-1},
causal by construction). Head stays tied to base emb.

## Arms

- (b) mixture primary: emb_mix(x_t, x_{t-1}) = E[x_t] +
  P @ sum_k alpha_k(x_{t-1}) * U_k[x_t], U_k: vocab x r
  (r=32), P: r->d, alpha = softmax(W_sel E[x_{t-1}])
  (W_sel d->K), x_{-1} = learned BOS selector state
  (zero alpha input). Width trimmed at impl to match
  (c) params within 0.2% (record exact).
- (c) DECISIVE exact 214-form additive trunk d256.
- (d) shuffled-selector control: (b) shape/init/params,
  alpha computed from prev char of next batch sequence
  (batch roll) — same marginals, wrong pairing. (d)
  tying (b) = generic embedding capacity, not context
  identity (219 shuffled failure shape).
Leak: selector index t-1 asserted, future-swap 0.0
b/c/d; leaky control selector x_{t+1} must FAIL.
Probe: U/P/W_sel grad nonzero, alpha entropy recorded
(collapsed alpha = didn't engage, say so), offset RMS
share vs base emb, RF lag6/lag7 (selector adds no
reach beyond block taps), init sharing recorded.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first (mixture grads scale with alpha; Dec 11 probe
past risk point), PASS gap (c)-(b) > 0.1 AND (d) worse
than (b) by > 0.02. Diagnostics: alpha entropy/max
per position bucket, offset RMS share, gate/cand
stats, val buckets. Kill: gap <=0.1 or d-tie =
KILLED, no rescue, context-embedding axis closed.
