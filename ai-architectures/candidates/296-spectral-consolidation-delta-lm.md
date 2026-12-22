# Candidate 296 — Spectral consolidation delta (Thomas novel-rules pivot Dec 17, 2026)

## Core mechanism (plain words)
Plain 263 memory fades everything uniformly (alpha). 296 instead
periodically *consolidates* the memory matrix itself: at each chunk
boundary (every 16 tokens), take the SVD of the state S (dk32 x dv64
per head), soft-shrink its singular values
sigma_i -> sigma_i * sigmoid(a_h - b_h * i/r) with learned per-head
a_h, b_h, and rebuild S. Dominant memory directions (the associations
written most consistently) survive near-intact; the long tail of weak,
one-off directions is compressed away. This is a new memory rule —
what is kept is decided by the state's own spectrum, not by a gate on
the incoming token (281 surprise, killed), not by channel timescales
(282, killed), not by slot routing (286, killed). Write/read/beta/
alpha inside the chunk are plain delta rule.

## Novelty, honestly
SVD shrinkage / spectral filtering exists in signal processing and
low-rank state compression exists in serving. The claim tested here is
narrow: learned per-head spectral consolidation of a delta-rule state
during training, at pure-263 shape, vs plain FLA 3.5083. Not claimed
as a published-core invention; a win is a clean new-rule result at
1.88M char scale, then needs prior-art audit before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) spectral: chunk16 delta scan; at chunk boundaries batched SVD
  of S per head/batch, learned soft-shrink, rebuild. Init a_h large
  (shrink ~ identity at init, fwd == plain exact at init gate).
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) normmatch control: identical SVD compute, singular values all
  scaled by the *mean* shrink factor of (b) that step (uniform scaling,
  same state norm trajectory, no spectral selection) — isolates
  spectrum-selective keeping from mere extra decay/compute.
PASS (plain-spectral) > 0.05 AND (normmatch-spectral) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort if spectral > 0.29 s/step (SVD cost measured first,
VERIFY_ONLY; if SVD blows timing, kill spec pre-leg, do not launch
slow — 256 lesson); leak/equiv/grad gates (a_h,b_h grad nonzero;
shrink=identity reduction == plain chunkwise <1e-5).
Step-1500 early-kill gate T=0.00 applies. Param-match: a_h,b_h in all
arms (+8 params/head-set, recorded; dead in plain).

## Status
QUEUED Dec 17, 2026 ~19:40 EST behind running 284 (ETA ~21:17 EST),
first novel-rule leg after Thomas stopped the tweak queue.
Next candidate 297.
