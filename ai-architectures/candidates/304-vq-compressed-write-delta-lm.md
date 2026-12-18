# Candidate 304 — VQ-compressed write delta
# (designed Dec 18, 2026 ~09:30 EST, driver, behind 303)

## What previous results taught (standing rule Dec 17)
The state keeps failing when given more to hold: ring exact memory
(293, -1.4023), slots (286/300), thought writes (299) all hurt —
unfiltered content interferes. The opposite direction is untested:
force what gets written to be compressible. If only a small codebook
of value prototypes can enter S, writes cannot encode window-specific
noise, interference structure becomes discrete and shared across
contexts, and the delta rule's erase step operates on a cleaner
alphabet. 298 tests recall pressure, 302 state lifecycle, 303 local
credit; 304 tests write compression — a fourth distinct family.

## Core mechanism (plain words)
Plain 263 shape; per-head value v (dv64) is vector-quantized before
the delta write: nearest entry of a shared codebook (128 codes x 64,
8,192 params, shared across heads and layers), straight-through
estimator v_q = v + (code - v).detach(), standard VQ commitment loss
||sg(v)-code||^2 + 0.25||v-sg(code)||^2 with small locked weight set
in pre-leg by grad sanity. q/k/beta/alpha/readout unchanged. Scan:
chunkwise fp32 (quantized v enters chunkwise recurrence; plain arm
FLA decisive as usual, candidate/control same scan).

## Novelty, honestly
VQ-VAE discrete bottlenecks are published; quantized writes into a
delta-rule associative state at this shape have no owner found in our
searches, but no invention claimed. Tested claim is narrow:
codebook-compressed writes vs plain FLA 3.5083. Prior-art audit
required before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) vqwrite: learned codebook as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083
  (codebook params exist dead, param-matched).
- (d) frozencode control: identical quantization/commitment/compute;
  codebook frozen at init (same init as (b)) — same compression
  error pressure, no learned prototypes. Isolates learned codebook
  from generic quantization regularization.
PASS (plain-vqwrite) > 0.05 AND (frozencode-vqwrite) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3); timing
abort if candidate >0.29 s/step (VERIFY_ONLY first; codebook distance
is the cost risk — cut codes 128->64 once in pre-leg if timing
fails, record it, do not launch slow); leak 0.0; equiv gate:
quantization bypassed == plain chunkwise <1e-5; diagnostic either
way: codebook usage entropy/perplexity and quantization MSE
(mechanism check — win with collapsed codebook usage is not the
mechanism). Step-1500 early-kill T=0.00 applies. Param-match.

## Stability risks
Codebook collapse (few codes used; usage entropy diag, commitment
weight locked in pre-leg); STE gradient mismatch destabilizing v
(lr probe, grad clip); quantization error swamping delta erase
precision (frozen control measures exactly this cost); timing from
distance computation (abort gate).

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-304 behind 303.
Next candidate after this batch: 305.
