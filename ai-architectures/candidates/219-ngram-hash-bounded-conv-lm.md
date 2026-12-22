# Candidate 219 — Hashed n-gram input + bounded gated conv LM

> Design batch 218–219, Dec 14, 2026, during 215 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 215/216/217/218 queued ahead of this.
> Two located pieces combined honestly: 140 bigram
> conditioning bought ~0.1 (gap +0.109/+0.081, gate
> opened, gain on high-MI positions; salvageable piece
> was "bigram as an input feature for a later gate") and
> 214 bounded gated conv is the strongest trunk yet
> (beats (e) both lengths, miss +0.2158). 140's feature
> never rode the champion trunk; this tests whether
> explicit local n-gram identity closes 214's gap.

## Hypothesis (one line)

Hashed bigram+trigram embeddings summed into the input
of a bounded gated conv trunk beat the same trunk
widened to matched params by >0.2 at seq256, because
explicit n-gram identity is the local signal a k2/RF6
trunk must otherwise spend depth reconstructing.

## Why this is different

- Not 140: no pair-MLP modulation, no gate on embeddings;
  plain hashed n-gram tables (bigram + trigram) as input
  features on the 214 trunk, params matched by narrowing
  the trunk (140 was +40% params, verdict rested on its
  ablation).
- Not 133 copy channel: learned parameter tables, not a
  datastore; no repetition/copy mechanism.
- Not 217 product-key: tables addressed by exact n-gram
  hash of observed context, not by learned query retrieval.

## Architecture sketch

d~140-160 screen (params near (e) 875,120 counting hash
tables, exact asserted ±20%, recorded at impl): input =
char emb + bigram hash emb (table ~4096 x d, hash of
(x[t-1],x[t])) + trigram hash emb (table ~4096 x d, hash
of (x[t-2],x[t-1],x[t]); zero-pad context at t<2, causal
by construction), then 6 bounded gated conv blocks
(214 block: FULL k2 dil1, tanh x sigmoid, gate bias +1)
sized so trunk + tables match (e), residual, no pos emb,
tied head (char emb only). Screen lr 5e-3, warmup 10,
batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) n-gram hash + bounded gated trunk primary.
- (c) no-ngram decisive: tables removed, trunk widened
  to matched total params (214-shape family). DECISIVE
  (c)-(b) > 0.2 seq-256.
- (d) shuffled-hash: same tables/params, hash bucket
  assignment permuted (same table statistics, wrong
  n-gram identity); gap > 0.05 expected if n-gram
  identity is the mechanism, not just extra capacity.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: hash-table row usage/coverage, input-feature
norm share (ngram vs char), gate mean/saturation per
block, buckets. Dead-table check: coverage <5% rows
recorded as mechanism failure, not tuned mid-screen.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: n-gram context uses x[<=t] only,
future-swap diff 0.0 b/c/d both seq, future-ngram leaky
(hash includes x[t+1]) must FAIL. Grad probe: hash rows
hit by the batch get nonzero grad, unhit rows exactly 0,
gate grad nonzero every block. Proof only on
PASS/near-miss, lr probe first, no GPU while 204 owns
Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; hash-table sparse gradients + input norm
imbalance (ngram features swamping char emb) is the risk
(log norm share, first-batch assert finite; table init
small, recorded at impl); pre-norm + residual + clip
1.0, fail-fast. Proof/16k lr probes as standing (probe
past 2000 on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, n-gram identity adds
  nothing over the widened trunk; input-feature axis
  closed on the champion trunk too.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
