# Candidate 289 — Householder rotation write (norm-preserving memory)

> Design Dec 16, 2026, novelty-first batch after 280.
> Queued NOT launched, behind 288.

## Hypothesis
Delta writes shrink and overwrite: S moves toward v along
k and old content in that direction is erased by
subtraction. Replace the additive correction with a
rotation: per token, apply a Householder reflection in
value space that rotates the current read S k toward v by
a learned fraction of the angle between them, preserving
||S||_F exactly. Memory is rearranged, never destroyed —
forgetting happens only through alpha decay, not through
write interference. Beats plain 263 by >0.05 val at matched
3000 steps d255, params ~identical (angle gate replaces
beta projection).

## Why novel / not closed
Every state rule tested so far (263 delta, 281-285, 286-288
designs) is additive in S. Orthogonal-update memory is a
different algebra: spectrum of S is invariant under writes.
If interference-by-overwrite is the binding constraint,
this is the direct test. Rotation angle -> 0 = refused.

## Arms / gates
- (b) Householder-rotation delta; (c) DECISIVE plain 263
  additive; (d) random-axis rotation control: same angle
  distribution, reflection axis random unit vector instead
  of the (v - S k) direction (aimed rotation must matter).
- No chunk triangular form: sequential scan over seq256,
  dk32/dv64 batched Householder (rank-1, cheap per step but
  256 sequential steps — 256 lesson: timing guard FIRST,
  measure s/step before probes, abort if projected >4h).
  Norm preservation asserted in verify (||S|| drift <1e-4
  with alpha=1). Lr probes 600 exact schedule, leak/grad
  gates.
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est unknown until timing guard; Kaggle post-refresh or
  AWS under $200 cap.
