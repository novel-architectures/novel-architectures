# 380 STOCHASTIC-ROUNDING STE (unbiased ternary codes in training)
DESIGNED Dec 23, 2026 ~15:55 EST mechanism-first, queue depth
after 379. Slot: PC after 379, free only, spend $150.4/$200.
Champion longghost384 tail64 3.1650 (373 PASS, 6000-step ghost
recipe, compute-unmatched disclosed).

Claim: the champion's ternary STE forward uses deterministic
rounding, codes = round(clamp(W/s,-1,1)) with s = per-row
absmean, so every latent weight below the 0.5 threshold is
exactly zero in the forward pass and the forward function is a
biased, piecewise-constant distortion of the latent weights the
optimizer thinks it is training. sr384 replaces deterministic
rounding in the TRAINING forward only with stochastic rounding:
for x = clamp(W/s,-1,1), code = floor(x) with prob 1-frac,
ceil(x) with prob frac (frac = x-floor(x)), so E[code] = x
exactly and the expected forward weights equal the clipped
latent weights. Gradients stay straight-through (same STE as
champion). Eval, packed export, and checkpointing use the exact
champion deterministic rounding, so the stored model is the
identical shape/ledger and the test is purely whether unbiased
code noise during training lands in a better deterministic
code configuration. Distinct from killed families: 372
flip-freeze (froze late code churn, -0.101: churn is
load-bearing — this adds principled churn instead of removing
it), 366 discrete flip search (post-hoc flips), residual-
ternary compensation and static rotation-before-ternary
(export-side transforms), 368 fixed-mask binary sparsity.
Novelty honest: stochastic rounding is published (quantization
literature); ours is unbiased stochastic-rounding STE inside
the exact entropy-coded ternary ghost champion at the 6000-step
recipe vs in-leg control.

Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (373
precedent). Rounding noise is runtime-only, seeded per step
from the training RNG stream; nothing stored. No anneal, no
noise-scale knob: pure unbiased rounding for all 6000 steps is
the locked mechanism (an anneal would be a schedule variant
and a rescue axis).

Causal / no-leak: rounding noise is independent per weight per
step, no token/future information. Leak probe <1e-5 mandatory
(eval path is deterministic champion forward, so leak identity
should be exact).

Arms: sr384 exact champion shape/ledger + stochastic-rounding
training forward, ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared
teach512 in-leg discarded (teacher compute disclosed, not
equal-compute), AdamW 6000 steps batch32 seq256 WSD warmup200
wd0.01 tail-avg64 (exact longghost384 champion recipe);
longghost384 in-leg exact champion, same recipe/teacher/steps,
identical init stream + batches. lr probe sr384 only
{0.625,1.25,2.5}e-3 x400 (forward noise changes effective
gradient variance; control lr inherited 1.25e-3), fail-fast
state-norm guard. Gates: leak0, packed match, coder round-trip,
coded saving >=8%, deterministic-eval identity gate (eval
forward bitwise equals champion quantize path on same latents),
checkpoints. Seed1 only on PROMOTE. Diagnostics recorded not
gated: code flip rate per 500 steps vs control, fraction of
latent weights in the stochastic band (|x| in (0,1) non-integer),
train-vs-eval loss gap (noise cost readout).

Implementation notes: single change in the STE linear forward
(training mode + sr arm only): sample codes via
floor(x) + Bernoulli(frac) with the same scale s; STE backward
unchanged. Verify path must assert E[code]=x empirically on a
synthetic tensor and eval-mode determinism (two eval forwards
bitwise equal). Est. PC seed0 ~30min (teach3000 + 2x6000 KD
students at 373 pace), full two-seed ~55-60min; lr probe adds
~3x400 steps candidate-only (~2min).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (longghost384 - sr384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.1885 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No anneal,
  noise-scale, partial-layer, or eval-sampling rescue.

Predicted gap +0.006 (range -0.012..+0.025), P(PASS) ~10%.
Honest base rate: mechanism add-ons on the ghost recipe are
running ~0.000+-0.006 (374 -0.00139, 375 +0.00033, 376
-0.00639, all killed-by-band); unbiased rounding has a real
estimator argument and 372 proved code churn matters, but the
deterministic eval codes are what get scored and 6000 steps of
tail-averaging already smooths much of the rounding bias.
Scaling-potential: STE bias grows with width/depth and lower
bit-widths, so a kill here does not close it at vessel scale;
flag on kill, bands honored here. Champion longghost384
3.1650 stands until a PASS replaces it.

## Implementation status (Dec 23, 2026 ~16:05 EST)
Runner built launch-ready: kaggle/kernel-380-pc/ (run_380.py,
run380.sh, run380verify.sh, register380.ps1; out380,
heartbeat-380.json, USE_COMPILE=0). Derived from run_378.py
(probe + exact-ledger layout) grafted with 379 ARM_STEPS:
students sr384/longghost384 6000 WSD warmup200 tail snaps
4800..6000, shared teach512 3000 decoupled, candidate-only lr
probe {0.625,1.25,2.5}e-3 x400, bands as locked above
(abs<=3.1885). Mechanism: quantize_sr in ste_linear, training
mode + sr384 only, code=floor(x)+Bernoulli(frac(x)) same row
scale, STE identity backward, eval/export deterministic.
Engagement: GPU counters flip rate vs deterministic codes +
stochastic-band fraction, windows every 500 headline steps in
summary mechanism_engagement, engagement_pass gated in
gates_ok (anti-noop). Verify adds unbiasedness synthetic,
eval==champion bitwise, eval determinism, seeded train-mode
future-swap leak with mechanism on.
Local verify (no GPU/torch on VM): py_compile + bash -n pass;
AST ARM_RECIPES/VERDICT_SPEC/ARM_STEPS/bands/ledger checked
(params 12486000, est-coded 3443486, twobit 4065120, saving
15.29%>=8%, S 122880); stale-reference scan clean (no
373/378/379 arm names/paths, no bare ghost384); extracted
stochastic_round_codes unit-tested via numpy shim: max
|E[code]-x| 0.0125 at n=20000/col, flip rate 0.2495 synthetic,
endpoints exact. Remaining PC-side: VERIFY_ONLY at watchdog
launch (FLA scan, leak/packed/coder gates, smoke, timing).
