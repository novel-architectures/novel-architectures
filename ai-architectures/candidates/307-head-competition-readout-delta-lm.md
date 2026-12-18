# Candidate 307 — Inter-head competitive readout delta
# (designed Dec 18, 2026 ~14:20 EST, driver, behind 306)

## What previous results taught (standing rule Dec 17)
Heads in plain 263 never interact until Wo sums them; every kill
so far modified one head's state/write/read in isolation (286
slots inside state, 284 vector-beta, 290 precision) or added
content (293/300). 287 phase rotation (+0.0317, best add-on) says
readout-side structure is the least-dead direction. Untested rule:
heads COMPETE at readout — a token's four head outputs are
reweighted by their relative match strength, winner amplified,
losers suppressed, total scale preserved. No new content, no aux.

## Core mechanism (plain words)
Plain 263 shape, FLA bf16 all arms. Per block/token: head score
s_h = ||o_h||_rms (detached), weights w = softmax(s_h/tau_h),
tau_h learned per block init 1.0 (6 params), o_h scaled by
4*w_h (mean scale 1, plain-equivalent when heads tie). Applied
before existing gate/Wo. q/k/v/beta/alpha/write unchanged.
Diagnostic: weight entropy + tau either way (win with uniform
weights is not the mechanism). Param-matched 1,876,599 all arms
(tau dead in plain).

## Novelty, honestly
Mixture/competition weighting is published broadly; norm-based
inter-head competition inside a pure delta-rule LM readout is our
slice, no invention claimed. Prior-art audit required pre-paper.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) headcomp: as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) shuffledcomp control: identical compute; head weights
  permuted across heads per token (fixed roll by 1) — same weight
  distribution, winner identity destroyed.
PASS (plain-headcomp) > 0.05 AND (shuffledcomp-headcomp) > 0.02.
Per-arm lr probes 600 exact schedule; timing abort >0.29 s/step;
leak 0.0; equiv gate tau->inf (uniform) == plain <1e-5; shuffle
bites output diff >1e-4; step-1500 early-kill T=0.00. Est ~$1.2.

## Stability risks
Winner-take-all collapse starving 3 heads (entropy diag, tau
init soft); detached score avoids feedback loop by construction;
scale preservation keeps Wo input rms plain-like.

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-307 behind 306.
Next candidate after this batch: 308.
