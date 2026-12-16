# Candidate 287 — Phase-rotated (oscillatory) delta state

> Design Dec 16, 2026, novelty-first batch after 280.
> Queued NOT launched, behind 286.

## Hypothesis
263 state only decays (alpha 0.5-0.8 learned = short memory,
everything older fades the same way). Give the state a
phase: per key channel a learned rotation rate theta, state
carried as complex S, each step S <- diag(e^{i theta}) S
before the delta write; write key and read query are
demodulated by cumulative phase so an association written
at time t is read back rotated by e^{i theta (now-t)} —
age is encoded as phase, not just amplitude. Old memories
stop colliding with new ones even at equal strength, which
decay alone cannot do. Beats plain 263 by >0.05 val at
matched 3000 steps d255. Params +dk thetas/head/block
(negligible); state memory doubles (complex), recorded as
the cost claim, params matched within 0.5%.

## Why novel / not closed
Not two-timescale decay (282, killed — amplitude only).
Rotation is a different state transition: norm-preserving,
age-addressable. Theta -> 0 collapse = mechanism refused,
reported as kill reading.

## Arms / gates
- (b) phase-rotated delta; (c) DECISIVE plain 263;
  (d) frozen-random-theta control: same theta magnitudes,
  random signs/permutation per channel, not learned
  (learned phase structure must matter, not just rotation
  noise). Alpha decay kept identical in all arms.
- Chunk16 form: phase factors are per-position diagonal
  scalings on k/q rows inside the chunk solve; equiv vs
  sequential complex loop asserted. Lr probes 600 exact
  schedule, timing guard first (complex arithmetic cost
  risk; abort if projected >4h), leak/grad gates.
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed.
- Est ~2.3-3h; Kaggle post-refresh or AWS under $200 cap.
