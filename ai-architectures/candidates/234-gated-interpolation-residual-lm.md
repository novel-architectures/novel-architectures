# Candidate 234 — Gated-interpolation residual LM

> Design batch 234–235, Dec 14, 2026, during 231 screen.
> Design only — nothing launched. 232/233 queued ahead.
> Evidence: 214 bounded gating (x + tanh(v)*sigmoid(g))
> is the trunk every live lead sits on (219/226/230),
> but the residual update has only ever been additive.
> GRU-style interpolation, x' = (1-g)*x + g*cand, makes
> the gate a carry/forget control on the stream itself
> instead of only a write-strength control — never
> varied in 205–233 at matched params.

## Hypothesis (one line)

A 6L bounded trunk with gated-interpolation residual
x'=(1-g)*x+g*tanh(v) beats the identical-params
additive 214 trunk by >0.2 at seq256, because letting
the gate protect the stream from writes (not just
scale them) is the missing half of 214's mechanism.

## Why this is different

- Not 208 QRNN pooling / 211 RWKV decay / 139 state
  reset: no recurrent state, no pooling; interpolation
  is inside each conv block's residual, RF stays lag6.
- Not 224 shared iteration alpha: alpha was a scalar
  per-iteration step on a shared block; here g is the
  per-channel, per-position gate already in 214,
  reused as carry control at identical params.
- Not a gate-shape tweak (233): sigmoid gate verbatim,
  candidate tanh verbatim; only the residual algebra
  changes, so the gap isolates interpolation.

## Architecture sketch

Params exact 214: 6L d168 bounded gated k2 dil1,
pre-LN, FULL causal conv d->2d, v/g split, cand=tanh(v),
gate=sigmoid(g) bias +1, x'=(1-gate)*x+gate*cand,
no pos emb, tied head, 875,448. Note gate bias +1
means init carry ~0.27/write ~0.73 — recorded, not
tuned; stream norm logged per block. Screen lr 5e-3,
warmup 10, batch 8. Proof shape follows winner d=256.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) gated-interpolation primary, 875,448.
- (c) additive 214 DECISIVE: x'=x+gate*cand, identical
  params/init/construction (expect 5.9895/6.5991
  replication); DECISIVE (c)-(b) > 0.2 seq256 isolates
  interpolation vs additive at zero param difference.
- (d) gate lag-16 interpolation: gate shifted 16
  positions (zero-filled head), identical params;
  (d)-(b) > 0.05 expected if gate alignment matters
  (212/214 lag-16 lesson).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: gate mean/sat, carry fraction (1-g) mean,
stream RMS per block, cand saturation, buckets.
Gate collapsing to carry~1 (no writes) recorded.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (additive residual stands). Leak
gate: causal padding asserted, future-swap diff 0.0
b/c/d both seq, future-tap leaky conv must FAIL. Grad
probe: gate+value grad nonzero every block, init
identical b/c/d params, RF lag6 live / lag7 exactly 0
(perturbation diff, 228 lesson).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind earlier proofs.

## Pre-train stability review (Dec 11 rule)

No state; risk is stream washout — interpolation with
gate~0.73 init shrinks carried stream by ~0.27 per
block before writes, possible signal loss at depth.
Stream RMS per block + first-batch finite assert
logged, pre-norm + clip 1.0, fail-fast. Screen lr
standing schedule; proof/16k lr probes as standing
(probe past risk point on exact schedule).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, additive residual
  is not the bottleneck; 214 algebra stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
