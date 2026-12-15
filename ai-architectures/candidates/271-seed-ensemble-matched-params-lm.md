# Candidate 271 — Seed-ensemble matched-params bounded conv LM

> Design Dec 15, 2026 ~05:27 EST during 260 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 261-270; driver dispatches.
> Evidence: every proof mechanism so far gains <=~0.06;
> seed spread on identical recipes is ~0.01-0.03, so
> basin variance is a first-order term nobody has
> harvested. 260 EMA averages within one basin; this
> averages predictions across basins. Different family:
> estimator/ensemble, no architecture change per member.

## Hypothesis (one line)

Logit-averaged ensemble of 2 independently-seeded
narrower trunks (total params matched to d256 single)
beats the d256 single by >0.1 val ppl at proof scale,
because cross-basin variance reduction is worth more
than the width it costs.

## Why different / closed axes avoided
Not EMA/SWA (260, within-run weight average), not
multi-stream (253, streams share one training signal
and one basin), not MoE (264 queued, routing inside
one model). Members train fully independently
(different init + data order), combine only at eval.
(d) control: duplicated-member ensemble (member 1
counted twice) — identical to a lone narrow trunk;
if (d) ties (b), diversity earns nothing and any gain
is width-accounting error. Width per member chosen so
2x member params = 1,874,688 within 0.2% (solve d
before leg, record in pre-leg; embedding dominates,
expect d~170-185).

## Arms
- (b) 2-member ensemble, logit-mean (pre-registered;
  no prob-mean rescue), members seeds 0,1.
- (c) DECISIVE exact-214-form d256 single, seed 0
  (val ~3.8418 @2.5e-3 anchor), total params matched.
- (d) duplicated-member control as above.
Fairness caveat pre-registered: (b) trains 2x1500
member-steps vs (c) 1500 — steps matched per member,
params matched total; compute is 2x and recorded, the
claim is params-efficiency not compute-efficiency.
Leak: members causal, ensemble future-swap 0.0; leaky
control = member trained/evaled with future tap must
FAIL. Probe: member disagreement (logit KL / argmax
agree rate), per-member val, init independence check.
Protocol: proof-scale leg batch32 1500/member lr probe
first (probe on member shape, judged live), PASS gap
(c)-(b) > 0.1 AND (d) worse than (b) by > 0.02.
Diagnostics: member vals, disagreement, ensemble gain
vs best member. Kill: gap <=0.1 or d-tie = KILLED, no
member-count rescue.
