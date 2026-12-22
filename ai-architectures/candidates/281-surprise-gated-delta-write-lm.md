# Candidate 281 — Surprise-gated delta write (novel on 263)

> Design Dec 16, 2026 after 263 rescue PASS (Arm A cosine-to-8000
> val 3.2489 vs H-Net 3.3109, +0.0620, half tokens; rung4 16k
> overfit to 3.5970, peak 3.2510@8k). Queued NOT launched.
> Quota Thomas ~1.50h / Andrew ~0.56h, refresh Dec 19 — proof
> waits for refresh, Kaggle first, no AWS.

## Hypothesis
Write only when the stored value is wrong: beta_t scaled by
sigmoid(a*(||v-S^T k||/||v|| - tau)), a,tau learned per head.
Plain 263 writes every position (resid ratio ~0.99, state fro
to ~35, late memorization). Surprise-gating should cut writes
on predictable chars, slow memorization, and beat plain 263
by >0.05 val at matched 3000 steps d255, and flatten the
8k->16k rise at scale if it passes.

## Why novel / not closed
DeltaNet/gated-delta write every token; write-sparsity by
residual is our addition. Not 279 conv (killed +0.0297), not
regularization-by-noise (259/261 dead, train/val gap was
small then; at 16k gap is 0.484, so write-budget is targeted).

## Arms / gates
- (b) surprise-gated delta d255; (c) DECISIVE plain 263 delta
  exact geometry; (d) random-write control, same realized
  write rate per head, writes chosen at random positions.
- Param-match within 0.5% (a,tau are 2/head/block, negligible).
- Chunk16, per-arm lr probes 600 on exact 3000 schedule,
  timing guard first, leak 0.0 + leaky FAIL, equiv vs loop.
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Report write rate,
  resid ratio, state fro, beta. Else axis closed, no tau sweep.
- Est cost ~2.3h Kaggle (279 leg shape: 3 arms x 2 seeds
  x 3000). Post-refresh only; split seeds across accounts.
