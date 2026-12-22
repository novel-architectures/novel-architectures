# Candidate 259 — NEFTune embedding-noise bounded conv LM

> Design Dec 15, 2026 ~00:24 EST during 254 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 255-258; driver dispatches.
> Evidence: trunk is underfit/overfit-to-exact-embeddings
> at proof steps; every architecture-axis gain Dec 14 was
> +0.02..0.06. NEFTune (noisy embeddings, alpha scaled
> 1/sqrt(L*d)) is a training-signal change never run in
> this run (grep: no NEFTune candidate), distinct from
> 242 stochastic depth (drops blocks) and 246 SAM
> (optimizer geometry): noise only on embedding vectors
> during training, eval clean.

## Hypothesis (one line)

Exact-214-form trunk trained with uniform embedding
noise (alpha=5, scaled alpha/sqrt(seq*d) per NEFTune)
beats the same trunk clean-trained at matched params by
>0.1 val ppl at proof scale, because embedding noise
prevents the tied head memorising exact token vectors
and forces smoother features.

## Why different / closed axes avoided
Not optimizer (246), not block dropping (242), not aux
loss (254), no architecture change at all — params
identical b/c. (d) control isolates locus: same noise
norm added to final hidden (post ln_f) instead of
embeddings; if (d) ties (b), generic noise, not
embedding locus.

## Arms
- (b) NEFTune primary alpha=5 (pre-registered, no sweep).
- (c) DECISIVE clean exact-214-form, identical params.
- (d) hidden-noise control, matched noise RMS.
Leak: noise train-only, eval deterministic; future-swap
0.0 eval logits; leaky control = noise seeded from
future tokens must FAIL. Probe: noise RMS matches spec,
eval forward twice identical, init b=c=d shared.
Protocol: proof-scale leg d256 batch32 1500 lr probe
first, PASS gap (c)-(b) > 0.1 AND (d) worse than (b)
by > 0.02. Diagnostics: train/val gap per arm, emb norm,
noise-to-emb RMS ratio. Kill: gap <=0.1 or d-tie =
KILLED, no alpha rescue sweep.
