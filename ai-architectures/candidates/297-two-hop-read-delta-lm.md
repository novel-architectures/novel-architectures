# Candidate 297 — Two-hop iterative read delta (Thomas novel-rules pivot Dec 17, 2026)

## Core mechanism (plain words)
Every prior candidate changed how memory is *written*. 297 changes how
it is *read*. Plain 263 reads once: o_t = S^T q_t. 297 reads, thinks,
and reads again: first read r1 = S^T q_t from the chunk-start state,
form a refined query q' = normalize(q_t + W_h r1) with a learned
per-head low-rank W_h (rank 8, zero-init so q' = q at init), second
read r2 = S^T q', output o_t = r2 + intra-chunk plain delta term.
The memory gets to point at what to look up next — associative
chaining (A recalls B, B recalls C) in one layer, which a single
linear read cannot express. Write rule, beta, alpha, state shape all
plain 263. Not a gate (281), not geometry (280), not a regularizer
(283): the read computation itself is new.

## Novelty, honestly
Iterative/energy retrieval (Hopfield-style) is published, and our own
200 IER was designed earlier at screen scale. The tested claim is
narrow: two-hop read on a pure delta-rule state at 263 shape vs plain
FLA 3.5083, with the write rule untouched. Prior-art audit required
before any paper claim; a win is a clean result, not an invention
claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) twohop: chunk16 scan; inter-chunk read is two-hop as above,
  intra-chunk term plain causal delta (leak gate must stay 0.0 —
  refined query uses chunk-start state only, never future tokens).
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) shuffledhop control: identical W_h params/compute, second read
  uses q' built from r1 of a *different sequence in the batch*
  (batch-rolled r1) — same compute/params, chaining content destroyed.
  Isolates associative chaining from extra read compute.
PASS (plain-twohop) > 0.05 AND (shuffledhop-twohop) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort if twohop > 0.29 s/step; leak/equiv/grad gates
(W_h grad nonzero; W=0 reduction == plain <1e-5; init fwd == plain).
Step-1500 early-kill gate T=0.00 applies. Param-match W_h in all arms
(dead in plain, recorded).

## Status
QUEUED Dec 17, 2026 ~19:40 EST behind 296, second novel-rule leg
after Thomas stopped the tweak queue. Next candidate 298.
