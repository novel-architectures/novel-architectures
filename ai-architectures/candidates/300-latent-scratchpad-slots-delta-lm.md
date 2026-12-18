# Candidate 300 — Persistent latent scratchpad slots delta (Dec 17, 2026)

Research: research/latent-thinking-space-2026-12-17.md.

## Core mechanism (plain words)
M=8 learned slots z (dim 64) per layer, carried across chunks. At
each chunk boundary: K=3 refinement iterations — slots query S
(r = S^T W_q z), gated MLP update z, no token input during
iterations (pure thinking); next chunk queries conditioned
q' = q + W·mean(z), W zero-init (starts exactly plain). Always on,
no tokens/positions/prompt. Distinct from 297 two-hop read
(per-token, single hop, no persistence): 300 is persistent
multi-slot iterative scratchpad. Sequence after 297 verdict — if
297 wins big, 300's marginal claim weakens.

## Novelty, honestly
Register/scratchpad slots and latent CoT (survey arXiv:2507.06203;
CODI scratchpad structure, NeurIPS 2025) published in transformer
form; persistent slots iteratively reading a delta-rule state and
conditioning its queries, pure LM loss, no owner found. Narrow
claim vs plain FLA 3.5083.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32 chunk16, 3000 steps, 2 seeds:
- (b) scratchpad: as above.
- (c) plain: replicate ~3.5083.
- (d) shuffledslot control: identical slots/iterations/compute,
  slots batch-rolled at each boundary before conditioning — same
  compute, wrong scratchpad content.
PASS (plain-b) > 0.05 AND (d-b) > 0.02. Lr probes; timing abort
>0.29 s/step (projected ~0.13); leak 0.0 (slots see past chunks
only); equiv W=0 == plain <1e-5; grad nonzero. Early-kill
step1500 T=0.00. Param-match all arms.

## Stability risks
Slots ignored (W stays ~0; log ||W·mean(z)|| vs ||q|| diagnostic);
slot collapse to identical vectors (log pairwise cos); query
conditioning destabilizing reads (zero-init + lr probe).

## Status
DESIGNED Dec 17, 2026, third of latent trio, gated on 297 result.
Driver owns queue insertion.
