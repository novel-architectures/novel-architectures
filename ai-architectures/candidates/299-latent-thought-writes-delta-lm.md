# Candidate 299 — Latent thought writes delta (latent thinking space, Dec 17, 2026)

Research: research/latent-thinking-space-2026-12-17.md.

## Core mechanism (plain words)
At each chunk boundary (every 16 tokens), a small MLP reads the
chunk's mean hidden state and emits K=4 thought key/value pairs,
delta-written into S like token writes (beta_thought init ~0.1,
learned per head, cap 0.25). No token emitted, no position consumed
(unlike Coconut 124 / pause 127, both killed in-run); thoughts
persist in associative memory and future reads retrieve them.
Write/read rules otherwise plain 263.

## Novelty, honestly
Coconut (arXiv:2412.06769) thoughts live in sequence positions;
storing generated latent thoughts as delta-rule memory writes,
always-on under pure LM loss, has no owner found. Narrow claim at
263 shape vs plain FLA 3.5083; audit before paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32 chunk16, 3000 steps, 2 seeds:
- (b) thoughtwrite: as above, MLP output zero-init (init == plain).
- (c) plain: replicate ~3.5083.
- (d) shuffledthought control: identical MLP/compute/write count,
  thought k/v from batch-rolled sequence's hidden state — same
  write load/pollution on S, content destroyed.
PASS (plain-b) > 0.05 AND (d-b) > 0.02. Lr probes per arm; timing
abort >0.29 s/step (projected ~0.12); leak 0.0; equiv zero-init
== plain <1e-5; grad nonzero. Early-kill step1500 T=0.00.
Param-match MLP all arms.

## Stability risks
Thought writes erasing real associations (small beta; control
matches load); MLP emitting near-duplicate thoughts (log pairwise
cos, diagnostic only).

## Status
DESIGNED Dec 17, 2026, second of latent trio after 301.
Driver owns queue insertion.
