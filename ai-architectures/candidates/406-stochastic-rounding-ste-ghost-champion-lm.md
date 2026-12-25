# 406 STOCHASTIC-ROUNDING STE GHOST (unbiased ternary forward)
DESIGNED Dec 24, 2026, breakthrough-swarm wild lane. Spec only:
NOT launched, runner NOT built, STATE/QUEUE untouched, 390-394
untouched. Champion xxlongghost384 tail64 3.0272 ppl (raw final
2.9991), cap 3,442,470B. Bands (ppl): PROMOTE gap0 > +0.01,
PASS two-seed mean > +0.0235 AND abs <= 3.0507, KILL gap0 <
-0.01. Noise SD 0.01177. 6k falsifier before 24k spend.
Sequencing: after 399's D2 diagnostic bundle reports; if D2
convicts STE as the bottleneck, 406 jumps ahead of 401/402.

## Plain verdict / prediction
Ternary training with deterministic rounding + straight-through
estimator gives biased gradients: weights below threshold get
zero forward effect but full backward gradient, systematically
distorting updates. Stochastic rounding (round up with
probability = fractional part) makes the forward weight an
unbiased estimate of the latent weight. If STE bias is costing
us anything, this is the cheapest possible fix — same bytes,
same shape, one rounding rule. Predicted gap +0.030 ppl
(0.00..0.055), P(PASS) ~35%, EV 0.0105. Novelty honest:
stochastic rounding is published (quantization literature);
ours is applying it to the pure ternary DeltaNet ghost where
every weight is ternary and STE bias, if real, taxes everything.

## Mechanism
Identical champion recipe (teach512 3000 steps in-leg, shared,
discarded; student xxlongghost384, WSD warmup800, lr1.25e-3,
KD 0.5CE + 0.5*T^2*KL T=2). Only change: ternary quantization
in the training forward pass uses stochastic rounding with a
per-step RNG seeded deterministically from (seed, step) for
reproducibility; backward remains straight-through. Export/eval
unchanged: deterministic rounding of final latent weights,
house export path. Eval-time stochasticity is forbidden — if
shipped weights need sampling to score, it fails the byte/
determinism contract and is killed regardless of val.

## Arms
- Control: deterministic rounding + STE (current champion path).
- Treatment: stochastic rounding + STE, training forward only.
- Shuffled/noise control (falsifier stage only): deterministic
  rounding + matched-variance additive noise on latent weights
  in forward. If noise control matches treatment, gain is
  generic noise regularization (fever-training family), not
  unbiased rounding — mechanism claim dies, re-price as noise
  regularizer or kill.
Engagement gate: log fraction of weights whose stochastic round
differs from deterministic per 500 steps; if < 1% differ, the
treatment never engaged (latent weights saturated) and the leg
is VOID, not a kill.

## Cheap falsification FIRST
6k paired mini-leg, seed 0, three arms (det / stoch / noise),
identical init/batches/teacher. PROMOTE to 24k only if stoch
gap0 > +0.01 vs det AND stoch beats noise control by > +0.005.
KILL if stoch gap0 < -0.01. Variance warning: stochastic arm
has extra seed variance; seed-0 gap near the PROMOTE line is
read against SD 0.01177, not celebrated.

## Byte ledger
Exact champion: d384, 10blk, params 12,486,000, state 122,880
floats, stored <= 3,442,470B cap, entropy disclosure as 379/385,
coder roundtrip exact, packed/materialized match 0.005. Stored
artifact identical in kind: deterministic ternary export.
Raw + tail + cooldown-avg recorded per arm; primary rule per 397.

## Anti-re-pitch (5 lines)
Not binary/codebook/half-byte (alphabet unchanged, rounding rule
only — those kills were capacity, this is gradient bias), not
quantization-aware noise injection for robustness (unbiasedness
is the claim, noise control enforces it), not optimizer change
(401/402 lane untouched), not export trick (export identical),
not 399 symplectic (dynamics unchanged, weights only).

## Crown wording if PASS
"Stochastic-rounding STE, recipe change, matched bytes/steps,
noise control beaten, deterministic export." If D2 + 406 both
point at STE, next step is a designed STE-replacement candidate,
not more rounding variants.
