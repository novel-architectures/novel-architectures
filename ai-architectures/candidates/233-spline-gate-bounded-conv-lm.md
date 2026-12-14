# Candidate 233 — Spline gate + bounded gated conv LM

> Design batch 232–233, Dec 14, 2026, during 230 screen.
> Design only — nothing launched. 231/232 queued ahead.
> Evidence: 226 spline *candidate* PROOF-ELIGIBLE
> NEAR-MISS (5.8590/5.9477, gap +0.6514, worst miss
> +0.0852; cand saturation collapsed 0.18-0.32 vs
> 0.49-0.74 fixed-tanh). The gate path has never had a
> learnable shape: every 214-family arm uses plain
> sigmoid(g) with bias +1. 233 moves the spline to the
> gate and keeps the candidate fixed tanh, asking
> whether learnable shape helps on the multiplicative
> path too, or only on the candidate path 226 found.

## Hypothesis (one line)

A per-channel B-spline gate, gate =
sigmoid(spline(g) + w*silu(g)), with fixed tanh
candidate in a 6L bounded trunk at matched params,
beats the same trunk widened with plain sigmoid gate
by >0.2 at seq256, because the gate's fixed sigmoid
shape saturates the same way fixed tanh did in 226.

## Why this is different

- Not 226 rerun: spline location is the variable —
  gate path here, candidate path in 226; candidate
  stays tanh so the gap isolates gate shape.
- Not 230 composition: no tables; pure trunk shape.
- Not a gate-bias/temperature tweak: full per-channel
  cubic B-spline (8 basis, grid -3..3) as 226, with
  channel-differentiated coeff init (see (d)).
- Closed axes avoided: no state, retrieval, sharing,
  crosses, attention hybrid, depth.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: 6L bounded gated k2 trunk d~167 (226 width),
pre-LN, FULL causal conv, v/g split, cand = tanh(v),
gate = sigmoid(spline(g) + w*silu(g)), per-channel
cubic B-spline 8 basis grid -3..3, coeff init = grid
points with small deterministic per-channel slope
differentiation (recorded at impl; 226 exact-tie
lesson), w init 0, gate bias +1 folded as spline
offset recorded at impl, residual, no pos emb, tied
head. Screen lr 5e-3, warmup 10, batch 8. Proof
shape follows winner at d=256.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) spline-gate primary.
- (c) plain-sigmoid DECISIVE: trunk widened to matched
  params (214 shape d168 if exact, 875,448); DECISIVE
  (c)-(b) > 0.2 seq256 isolates gate shape vs width.
- (d) shuffled-spline-gate: coeff sets permuted across
  channels in forward, identical params; channel-
  differentiated init makes this a real control (226
  shuffled tied exactly under symmetric init — do not
  repeat that degeneracy). (d) tying (b) means gate
  capacity, not per-channel identity, is the lever.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: gate mean/saturation vs (c), coeff drift,
basis occupancy/dead basis, w_silu growth, cand
saturation, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (spline shape is candidate-path only;
226 proof shape stands). Leak gate: causal padding
asserted, future-swap diff 0.0 b/c/d both seq,
future-tap leaky conv must FAIL. Grad probe: spline
coeff + w_silu + gate grad nonzero every block (b/d),
init identical b vs d params, RF lag6 live / lag7
exactly 0 (perturbation diff, 228 lesson).
Proof only on PASS/near-miss, lr probe first (spline
extrapolation risk), second seed if within ~0.15, no
GPU while 204 decider runs; queued behind
Q-proof-219/Q-proof-226 (and Q-proof-230 if earned).

## Pre-train stability review (Dec 11 rule)

No state; risks are spline extrapolation outside knot
range on the gate path (gate saturation blow-up if
spline(g) grows) + coeff drift — 226 inits verbatim
plus recorded slope differentiation, gate sat + coeff
drift logged, first-batch finite assert, pre-norm +
residual + clip 1.0, fail-fast. Proof/16k lr probes
as standing (probe past 2000 on exact schedule).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, gate shape adds
  nothing; spline lever is candidate-path only.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
