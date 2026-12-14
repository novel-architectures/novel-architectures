# Candidate 226 — Spline (KAN-style) candidate + bounded gated conv LM

> Design batch 226-227, Dec 14, 2026, during 219 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 220-225 queued ahead of this.
> 214 located piece is bounded candidate x gate; every
> follow-up changed width/depth/input, never the
> nonlinearity itself. This asks whether a learnable
> univariate shape per channel beats fixed tanh.

## Hypothesis (one line)

Replacing tanh(candidate) with per-channel learnable
B-spline functions (8 basis, bounded output) in the
214 bounded gated block beats the same trunk widened
to matched params by >0.2 at seq256, because char-LM
candidate distributions are channel-specific and a
fixed tanh wastes capacity saturating (214 cand
|tanh| 0.81-0.91).

## Why this is different

- Not 222 FM-cross / 223 ISTA: no pairwise crosses, no
  dictionary inference; univariate shape learning only.
- Not dynamic-kernel 220: kernels fixed, nonlinearity
  learned; no per-position coefficients.
- Bounded output kept (spline output scaled tanh-bounded
  or coefficient-clamped, recorded at impl) so the 214
  stability property is not thrown away.

## Architecture sketch

6L bounded gated k2 dil1 trunk, d sized at impl so
total params near (e) 875,120 counting spline coeffs
(d x 8 per block) + base silu path (KAN residual form:
spline(x) + w*silu(x)), gate sigmoid bias +1 unchanged,
residual, no pos emb, tied head. Screen lr 5e-3,
warmup 10, batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) spline-candidate primary.
- (c) fixed-tanh decisive: splines removed, trunk
  widened to matched total params (214-shape family).
  DECISIVE (c)-(b) > 0.2 seq-256.
- (d) shuffled-spline: spline coefficient sets permuted
  across channels (same shapes, wrong channel); gap
  > 0.05 expected if per-channel shape is mechanism.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: spline output range/saturation per block,
coeff norm drift from init, gate mean/sat, basis
occupancy (dead basis check <5% = mechanism failure).

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both
bars AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2,
worst miss <=0.15) proof-eligible; gap>0.2 miss>0.15
LOCATED; gap <=0.2 KILLED. Leak gate: causal padding,
future-swap diff 0.0 b/c/d both seq, future-tap leaky
must FAIL. Grad probe: spline coeff grad nonzero every
block, gate grad nonzero. Proof only on PASS/near-miss,
lr probe first, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; spline extrapolation outside knot range is
the blow-up path (bounded output + knot range covering
candidate pre-activations, first-batch range assert,
log saturation); pre-norm + residual + clip 1.0,
fail-fast. Proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, learnable univariate
  shape adds nothing over fixed tanh at matched params.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
