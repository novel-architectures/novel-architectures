# Candidate 243 — Sine candidate + bounded gated conv LM

> Design batch 242–243, Dec 14, 2026, during 239 screen.
> Design only — nothing launched. 240/241/242 ahead.
> Evidence: 226 showed candidate SHAPE is a real lever
> (spline cand gap +0.6514, near-miss) while 237 maxout
> and 233 spline-gate killed; every candidate tried so
> far is monotone (tanh/spline/maxout). A periodic
> candidate cand=sin(v) is the one bounded shape class
> never tested on this trunk.

## Hypothesis (one line)

A 6L bounded gated k2 trunk d168 with sine candidate
cand=sin(v) (gate sigmoid bias +1 unchanged) beats the
tanh-candidate trunk by >0.2 at seq256 at matched
params, because periodic candidate features give the
conv stack a Fourier-like basis monotone activations
cannot express at this width.

## Why this is different

- Not 226 spline candidate: spline is learned monotone
  piecewise shape; sine is fixed periodic, zero extra
  params, non-monotone — different function class.
- Not 237 maxout / 233 spline gate: candidate path
  only, gate untouched, no extra paths/coeffs.
- Not 227 Legendre memory: no state/long context;
  periodicity is per-position feature shape, RF lag6.
- Closed axes avoided: no state, retrieval, sharing,
  attention, depth, kernel or residual change.

## Architecture sketch

Params exact 214: 6L bounded gated k2 d168, 875,448
b/c/d identical init (activation swap consumes no RNG).
Pre-LN, gate sigmoid bias +1, no pos emb, tied head.
(b) cand=sin(v) plain (no frequency scale — a learned
omega would confound shape with scale; record pre-leg).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) sine-candidate primary d168.
- (c) tanh DECISIVE: exact 214 d168 875,448 (expect
  5.9895/6.5991); gap (c)-(b) > 0.2 seq256 isolates
  periodic candidate shape.
- (d) softsign candidate cand=v/(1+|v|), identical
  params/init; (d) tying (b) means any non-tanh bounded
  shape pays, not periodicity specifically. Record
  init fwd diff b vs d > 0.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: cand abs/sat per block, v RMS (how far
into sine periods pre-activations reach), gate sat,
stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (periodic candidate closed; spline
remains the candidate-shape lever). Leak gate: causal
padding (1,0), future-swap diff 0.0 b/c/d both seq,
future-tap leaky must FAIL. Grad probe: value+gate
grad nonzero every block, init b=c=d bit-identical,
fwd diff b vs c and b vs d > 0, RF lag6 live / lag7
exactly 0 (perturbation diff).
Proof only on PASS/near-miss, lr probe first (sine
gradients oscillate — probe past risk point, Dec 11),
second seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are sine gradient sign flips at large
|v| (v RMS + cand sat logged, fail-fast) and dead
zones near cos(v)=0 (value grad asserted nonzero in
probe, per-block grad norms logged). Bounded cand +
pre-LN + clip 1.0. Screen lr standing; proof lr probe
mandatory before any scale-up.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, periodic candidate
  does not pay; candidate shape stays spline/tanh.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
