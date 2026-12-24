# 383 GRID-ATTRACTION (pull latent weights onto the ternary grid)
DESIGNED Dec 23, 2026 ~19:20 EST mechanism-first, queue depth
after 382. Slot: PC free only, spend $150.4/$200.
Champion longghost384 tail64 3.1650 (373 PASS, 6000-step ghost
recipe, compute-unmatched disclosed).

Claim: the stored model is ternary, but training is not. Every
ternary matrix carries a full-precision latent W, the forward
uses round(clamp(W/s,-1,1))*s with s the per-row absmean, and
the STE passes gradients straight through as if latent and
stored weights were the same object. They are not: over 6000
steps latents drift off-grid (and past the clamp, where the
forward stops responding to them entirely), so part of every
update is spent moving weights the eval model cannot see, and
the tail-averaged latent snaps to a grid point the training
loss never actually evaluated. grid384 adds one deterministic
penalty that pulls latents toward the grid they will be stored
on: loss += 200 * mean over all ternary weights of
(u - round(clamp(u,-1,1))_detached)^2, u = W/s_row with s_row
detached absmean exactly as quantize() computes it. All ternary
matrices, all blocks, every training step including the lr
probe; embedding (unquantized) and biases/gamma excluded; eval
untouched. The coefficient is set in gradient terms, locked:
per-coordinate penalty gradient rms ~5% of CE gradient rms at
champion grad norms, a gentle pull that dominates only where
the CE gradient is near zero (dead weights snap to grid instead
of wandering). Distinct from killed families: 380 stochastic
rounding added unbiased noise to the forward codes and died
decisively (-0.114); this is the opposite direction, no noise,
no forward change, a deterministic latent-space bias correction.
372 flip-freeze changed the optimizer, 366 searched discrete
flips post-hoc, 368 fixed-mask sparsity froze a mask; none
regularized latent-to-grid distance during ghost training.
Novelty honest: quantization-aware regularization is published;
ours is the exact grid-attraction form inside the ternary delta
ghost champion at 6000 steps vs in-leg control. Stacks with
horizon: latent drift grows with steps, so if this pays at
6000 it should pay more at 12000 (379 recipe) where drift and
tail-snap error are larger.

Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (373
precedent). Penalty is training-only; nothing stored.

Causal / no-leak: penalty depends only on current latent
weights, no token content, no future position. Leak probe
<1e-5 mandatory on the deterministic eval path. State
size/shape identity gate (dk32 dv64 H6 unchanged).

Arms: grid384 exact champion shape/ledger + grid-attraction
penalty C=200 locked, ghost recipe 0.5*CE + 0.5*T^2*KL T=2,
shared teach512 in-leg discarded (teacher compute disclosed,
not equal-compute), AdamW 6000 steps batch32 seq256 WSD
warmup200 wd0.01 tail-avg64 (exact longghost384 champion
recipe); longghost384 in-leg exact champion, same
recipe/teacher/steps, identical init stream + batches.
lr probe grid384 only {0.625,1.25,2.5}e-3 x400 (penalty changes
the effective gradient field; control lr inherited 1.25e-3),
fail-fast state-norm guard. Gates: leak0, packed match, coder
round-trip, coded saving >=8%, eval determinism, checkpoints.
Seed1 only on PROMOTE. Diagnostics recorded not gated: mean
squared grid deviation and frac |u|>1 (past-clamp mass) at init
and final for BOTH arms, penalty value trace, code histogram /
zero fraction vs control (from packed), per-matrix-type final
deviation.
Engagement diagnostic (gated anti-noop): penalty call counter
must equal 6000 headline steps and final mean squared grid
deviation must be below its init value; final deviation vs
control final deviation recorded either way (the mechanism
claim is candidate ends closer to grid than control; if it
does not, the readout is a no-op regardless of gap). Verify
path asserts endpoints on synthetic weights: on-grid W gives
penalty exactly 0 with zero gradient, penalty is scale-invariant
(penalty(cW)=penalty(W), c>0, absmean absorbs scale), and the
gradient sign pulls each latent toward its nearest grid point.

Implementation notes: clone 381 runner; grid_penalty(model) in
train_steps added to loss for grid384 only, computed fp32 per
matrix over quant_mats (embedding excluded), counters
GPU-resident. Overhead est 5-10% per step (11M-element elementwise
pass). Est. PC seed0 ~32min (teach3000 + 2x6000 KD students at
373 pace + penalty overhead), full two-seed ~60min; lr probe
adds ~3x400 steps candidate-only (~2min).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (longghost384 - grid384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.1885 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No coefficient,
  per-layer, matrix-subset, or anneal rescue.

Predicted gap +0.010 (range -0.015..+0.035), P(PASS) ~16%.
Honest base rate: ghost-recipe add-ons are running
~0.000+-0.006 (374/375/376 all killed-by-band) and the one
quantization-training intervention tried at this recipe (380)
was a decisive kill, so the prior is poor. In its favor: it
targets a real, measurable train/eval mismatch (latent vs
stored weights) rather than adding capacity or noise, the
engagement diagnostic can prove the mismatch actually shrank,
and the mismatch grows with the horizon that is currently
paying. Main risk is coefficient choice: C=200 may be too weak
to move deviation against Adam's per-coordinate normalization,
or strong enough to fight CE on coordinates that need to sit
off-grid; the probe does not tune C, by design. Scaling-
potential: grid mismatch matters more at longer horizons and
larger ternary models; seq256/6000 steps may understate it,
flag on kill, bands honored here. Champion longghost384
3.1650 stands until a PASS replaces it.

## Implementation status (Dec 23, 2026 ~19:35 EST)
Runner built launch-ready: kaggle/kernel-383-pc/ (run_383.py,
run383.sh, run383verify.sh, register383.ps1; out383,
heartbeat-383.json, USE_COMPILE=0). Cloned from run_381.py:
grid_penalty in train_steps for grid384 only (C=200, all ternary
mats, embedding excluded), engagement counters + init/final grid
deviation both arms recorded, engagement gated calls==6000 and
final dev < init dev, candidate lr probe {0.625,1.25,2.5}e-3
x400, bands as locked above. Local verify (no GPU/torch on VM):
py_compile + bash -n pass; AST VERDICT_SPEC/bands/ledger checked
(params 12486000, est-coded 3443486, saving 15.29%>=8%);
stale-reference scan clean; numpy unit of penalty formula:
on-grid exactly 0, scale-invariant, detached-scale gradient
sign pulls toward grid, penalty-only step reduces deviation
0.181 -> 0.083 on synthetic W. Remaining PC-side: VERIFY_ONLY
at watchdog launch (FLA scan, leak/packed/coder gates, smoke,
timing).
