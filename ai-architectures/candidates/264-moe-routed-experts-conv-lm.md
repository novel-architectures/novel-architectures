# Candidate 264 — Top-1 routed mixture-of-experts conv LM

> Design Dec 15, 2026 ~01:10 EST during 256 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 257-263; driver dispatches.
> Evidence: conditional compute tried only as 206
> top-k sparse activation (explicitly not MoE/router,
> killed at screen, flat arms collapsed) and 220
> dynamic kernel mixture (kernel coefficients, located
> then closed family). Learned token routing to
> specialized expert FFNs — the standard MoE mechanism
> — has never run here. Every proof winner/loser so
> far is dense: all params fire on every position.

## Hypothesis (one line)

6L bounded gated conv trunk (narrowed) + per-block
top-1 routed MoE FFN (8 experts, router from LN
state, load-balance aux recorded, tied head, TOTAL
params matched to dense 214-form proof trunk ~1.87M
within 0.5%; active params per token lower, recorded)
beats exact fixed-lag 214-form trunk by >0.1 val ppl
at proof scale, because experts specialize by context
type (e.g. word-internal vs boundary positions) and
conditional capacity beats dense capacity at fixed
total params.

## Why different / closed axes avoided

Not 206 (learned routing to separate expert weights,
not top-k activation sparsity in one MLP), not 220
(expert FFNs, not kernel-mixture coefficients), not
236 SwiGLU (routed experts vs one dense FFN, killed),
not tables/retrieval (experts are compute, not stored
values), not kernel/norm/objective. Routing is
per-position from current state only (causal).

## Expected proof-scale behaviour (not just screen gap)

Judged at proof scale d256/1500 (PROTOCOL-V3.md):
PASS = gap (c)-(b) > 0.1 AND (d) random-routing
control (same experts/params/init/compute, router
replaced by fixed random assignment per position,
load matched) worse than (b) by >0.02 — (d) tying
means extra conditional capacity, not learned
specialization, was the lever. Diagnostics: expert
load fractions per block (collapse to 1-2 experts =
routing didn't engage, say so even if numbers pass),
router entropy, aux balance loss, expert output RMS,
gate stats, val bucket CE. Pre-register aux-loss
weight and whether it counts in train loss only
(eval CE pure) before any leg.

## Arms

- (b) MoE primary, total params recorded exact,
  matched to (c) within 0.5% by trunk/expert trim;
  active params/token recorded.
- (c) DECISIVE exact 214-form fixed-lag trunk d256
  (1,874,688; dense proof anchor val 3.834-3.844).
- (d) random-routing control: (b) shape/init/params,
  fixed random expert per position (seeded, load
  matched), router grad path cut.
Leak: router reads current position only, future-swap
0.0 b/c/d; leaky control (router pooled over full
sequence) must FAIL. Probe: router + every expert
grad nonzero (b; an expert with zero tokens is a
finding, record load), expert grad exactly 0 for
unrouted tokens, init b=d shared, RF lag6/lag7.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first (Dec 11: router collapse / expert starvation
early is the named risk — probe past risk point on
exact schedule, clip 1.0, fail-fast, expert loads
logged; do not assume screen stability transfers).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue,
routed-experts axis closed for this run.

## Result (fill in only after running it)
