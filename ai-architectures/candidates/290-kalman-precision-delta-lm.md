# Candidate 290 — Kalman precision-gated memory write

> Design Dec 16, 2026, daily direction check. Queued behind
> 287-289, ahead of deprioritized 284/285. NOT launched.

## Hypothesis
263's beta is a learned scalar guess at how much to trust
each write. Replace the guess with tracked uncertainty:
state carries a per-key-direction precision estimate P
(diagonal in key space, dk per head). Write gain is the
Kalman gain P/(P+r) with learned observation noise r;
after writing, precision updates P <- P(1-gain) + q
(process noise q learned, so old certainty decays and the
direction becomes writable again). Directions written
often and consistently get protected; novel directions
write hard. This is a second state variable with its own
dynamics, not a beta reparameterization: gain depends on
write history per direction, which no scalar/per-channel
beta (284) can express. Beats plain 263 by >0.05 val at
matched 3000 steps d255, params +2 scalars/head/block
plus precision state (recorded as state cost).

## Why novel / not closed
281 gated writes by surprise magnitude (killed, gate stayed
open); 290 gates by accumulated directional certainty,
which can stay shut for a surprising token in a saturated
direction and open for a boring token in a fresh one.
Precision -> constant collapse = mechanism refused,
reported as kill reading.

## Arms / gates
- (b) Kalman precision-gated delta; (c) DECISIVE plain 263;
  (d) shuffled-precision control: precision vector permuted
  across key channels each chunk, same gain statistics
  (directional assignment must matter, not gain schedule).
- Chunk16 form: gains are per-position scalars inside the
  triangular solve; precision update is sequential over
  chunks, equiv vs sequential loop asserted. Lr probes 600
  exact schedule, timing guard first, leak/grad gates
  (q, r grads nonzero).
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est ~2.3h; Kaggle post-refresh (Dec 19) first, else AWS
  under $200 cap (cumulative ~$127.3 Dec 16).
