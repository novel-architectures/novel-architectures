# Candidate 255 — Bilinear tap-product bounded conv LM

> Design Dec 14, 2026 ~23:40 EST during 252 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 252/253/254; driver dispatches.
> Evidence: every bounded-conv block so far mixes its
> two taps ADDITIVELY (W1*u_t + W0*u_{t-1}); the only
> multiplicative interaction is cand*gate after the sum.
> Char-pair identity (what follows what) is exactly what
> additive taps cannot represent in one block — hashed
> bigram tables bought it as capacity (219 proof gap
> +0.058, shuffled tied). A product term between taps
> is the parametric form of the same feature, untested.
> 222 FM crosses were channel-pairwise at one position,
> not cross-position; killed, different axis.

## Hypothesis (one line)

214-form trunk where each block adds a low-rank
bilinear term (A u_t) * (B u_{t-1}) (rank r=64,
projected back d->2d value+gate, width trimmed to
match params) beats exact fixed-lag additive trunk by
>0.1 val ppl at proof scale, because tap-product
features capture char-pair transitions additive taps
need depth to synthesize.

## Why different / closed axes avoided

Not 222 (cross-position product, not channel FM),
not 219 tables (parametric, no hash capacity, identity
is the mechanism), not 220 dynamic kernel (weights
fixed, no coeff mixture), not attention/state/
retrieval/norm/optimizer/objective change. Product
partner is exactly t-1, causal by construction.

## Expected proof-scale behaviour (not just screen gap)

Screen gap will overstate (all Dec 14 proofs collapsed
13-37x); judged ONLY at proof scale d256/1500: PASS =
gap (c)-(b) > 0.1 AND (d) rolled-partner control
(product partner rolled T//2, same marginals, wrong
pairing) worse than (b) by >0.02 — (d) tying means
generic multiplicative capacity, not pair identity,
same failure shape as 219 shuffled. Prior is modest:
219's +0.058 says pair capacity alone is worth ~0.06
at proof scale; 255 must beat that via learned
features or die. Diagnostics: product-term branch RMS
share per block (near 0 = didn't engage, say so),
product saturation frac, gate/cand stats, val buckets.

## Arms

- (b) bilinear primary, width set at impl to match
  (c) params within 0.2% (record exact).
- (c) DECISIVE exact 214-form additive trunk d256.
- (d) rolled-partner control, (b) shape/init/params.
Leak: partner index t-1 asserted, future-swap 0.0
b/c/d; leaky control partner t+1 must FAIL.
Probe: A/B/proj grad nonzero every block, init trunk
shared where shapes allow (record), product RMS at
init recorded (init A/B small so init ~= additive),
RF lag6/lag7.
Protocol: v2 screen ONLY as negative filter (kill
gap<=0.1 or d-tie), else proof-scale leg d256 batch32
1500, lr probe first (product grads scale with partner
RMS — blow-up path, Dec 11: probe past risk point,
clip 1.0, fail-fast, product RMS logged).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue,
cross-position product axis closed.

## Result (fill in only after running it)
