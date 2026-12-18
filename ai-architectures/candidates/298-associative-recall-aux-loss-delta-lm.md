# Candidate 298 — Associative-recall auxiliary loss delta
# (designed Dec 17, 2026 ~20:20 EST daily direction check)

## What previous results taught (standing rule Dec 17)
Twelve straight kills (279-295 batch) say the plain delta write
balance is fragile: perturbing how memory is written — gates
(281, 294), decoupled erase (295, -0.2736), slots (286), bias
(292, learned = frozen), ring (293) — earns nothing or hurts
badly. 296 (spectral consolidation) and 297 (two-hop read) now
test changing what the state keeps and how it is read. Nobody has
changed what training asks of the state. 263's known failure is
late overfitting / forgetting (16k decider peaked at 8000 steps),
and LM loss only ever queries the state with the current token's
query, so nothing in training directly rewards the state for
staying readable for old associations. 298 leaves the write/read
rule completely plain and adds that missing pressure.

## Core mechanism (plain words)
Plain 263, unchanged. Plus an auxiliary loss: at chunk boundaries
(chunk16), take the chunk-start state S, query it with the keys
k_i of a sample of earlier tokens from the same sequence (lag
>= 32, strictly causal), and penalize MSE/cosine distance between
S^T k_i and the value v_i that was written for that token.
Total loss = LM loss + lambda * recall loss, lambda small
(pre-register one value, e.g. 0.1, after a grad-norm sanity check
that aux grads are ~10-30% of LM grad norm at init; no lambda
sweep). Apply at all layers if cost allows, else middle layers
only — decide in pre-leg timing, record it, same for control.
Sample fixed count per boundary (e.g. 16 queries/boundary) so
compute is bounded and identical across arms.

## Novelty, honestly
Auxiliary memory/retention losses exist in the literature in
other forms; no exact owner claimed here. Tested claim is narrow:
explicit old-association recall pressure on a pure delta-rule
state at 263 shape vs plain FLA 3.5083, write rule untouched.
Prior-art audit required before any paper claim. A win is a clean
new-axis result (objective, not architecture), not an invention
claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) recallaux: plain delta + recall loss as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) shuffledrecall control: identical queries, lambda, compute;
  target values v_i taken from a different sequence in the batch
  (batch-rolled) — same regularization/compute pressure, recall
  content destroyed. Isolates true retention pressure from
  generic aux-loss regularization.
PASS (plain-recallaux) > 0.05 AND (shuffledrecall-recallaux) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort if recallaux > 0.29 s/step (measure first,
VERIFY_ONLY; if aux cost blows timing, cut query count once in
pre-leg, do not launch slow — 256 lesson); leak gate: recall
queries/targets strictly from tokens before the chunk boundary,
leak 0.0; equiv gate: lambda=0 reduction == plain <1e-5;
diagnostic reported either way: recall error at lag 32/64/128
for (b) vs (c) at end of training (mechanism check — if (b) wins
LM but recall error is not lower, the win is not the mechanism).
Step-1500 early-kill gate T=0.00 applies. No added params.

## Status
DESIGNED Dec 17, 2026 ~20:20 EST direction check. Not queued
directly (two-writer rule, driver active on 284/296): driver to
insert Q-proof-298 behind Q-proof-297, ahead of parked tweaks
285/288 and Scrap published-core transfers S-335/S-336. Next
candidate after insertion: 299.
