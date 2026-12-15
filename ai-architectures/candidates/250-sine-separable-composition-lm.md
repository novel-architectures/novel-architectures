# Candidate 250 — Sine + separable-conv composition LM

> Design Dec 14, 2026, during 246 screen. Design only —
> nothing launched. 247/248/249 queued ahead.
> Evidence: two independent winners on the bounded
> trunk. 243 sine candidate PASS (5.5683/5.5213, gap
> +1.0778 vs tanh d168). 244 depthwise-separable
> kernel near-miss (5.8518/6.3833, gap +0.2158 vs
> dense d168): separable factorization funds width
> d168->d224 at matched params, spatial tap
> load-bearing ((d) pointwise-only collapsed).
> 248 tests sine+tables (input axis); sine+separable
> (kernel/width axis) is the other composition and
> is untested. 230 showed shape gains stack on an
> independent axis (spline+tables PASS).

## Hypothesis (one line)

244's separable trunk d224 with cand=sin(v) instead
of tanh beats exact 244 (separable+tanh) by >0.2 at
seq256 at identical params, because candidate shape
and kernel factorization are independent levers and
sine's plain-trunk gain stacks on the wider
separable trunk.

## Why this is different

- Not 243 or 244 rerun: composition is the variable;
  (c) is exact 244 so gap isolates adding sine at
  matched params (sine zero-param, trunk stays d224).
- Not 248: independent axis differs (kernel/width
  vs input tables); both compositions can win or
  die separately, and a triple composition is a
  later design only if both pay.
- Not 228 low-rank / 235 k3 / 210 separable-era:
  244's exact separable form verbatim, no new
  factorization, tap count or rank change.
- Closed axes avoided: no state, retrieval, sharing,
  attention, depth, gate, residual or norm change.

## Architecture sketch

Exact 244 shape: 6L pre-LN depthwise k2 + pointwise
bounded gated conv d224, gate sigmoid bias +1, no
pos emb, tied head, 868,896 params (record exact at
impl; b/c/d identical). Only candidate activation
changes: (b) cand=sin(v) plain, no frequency scale
(243 verbatim). Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) separable + sine primary d224.
- (c) exact 244 separable+tanh DECISIVE (868,896;
  expect 5.8518/6.3833); gap (c)-(b) > 0.2 seq256
  isolates sine-on-separable composition. Context
  (not a gate): 243 sine-only d168 5.5683/5.5213 —
  record whether wider separable (b) beats it.
- (d) separable + softsign cand=v/(1+|v|): bounded
  non-periodic shape at (b) shape; (d) tying (b)
  means bounded-shape swap, not periodicity, pays
  on separable trunk (243 found softsign loses on
  dense trunk — retest on this axis).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: depthwise/pointwise grad norms, branch
RMS ratio, v RMS, frac |v|>pi/2, cos-dead frac,
cand abs/sat, gate sat, stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst
miss <=0.15) proof-eligible; gap>0.2 miss>0.15
LOCATED; gap <=0.2 KILLED (sine does not compose
on separable; 243/244 proof shapes stand separate).
Leak gate: causal padding (1,0) both depthwise tap
and pointwise, future-swap diff 0.0 b/c/d both
seq, future-tap leaky must FAIL. Grad probe:
depthwise+pointwise value/gate grad nonzero every
block, init b=c=d bit-identical, fwd diff b vs c
> 0 and b vs d > 0, RF lag6 live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first (sine
oscillation + separable thin gap in 244, Dec 11),
second seed if within ~0.15 (244 gap was thin),
queued behind Q-proof-243/Q-proof-244; PASS merges
into one composed proof shape — driver/Thomas
decides, not launched here.

## Pre-train stability review (Dec 11 rule)

No state; risks are sine gradient sign flips at
large |v| on a wider trunk (v RMS / cos-dead
logged; 243 no dead-zone collapse at d168) and
244's thin decisive gap amplifying seed noise —
bounded cand + pre-LN + clip 1.0, fail-fast
non-finite, first-batch finite assert. Proof/16k
lr probe past risk point on exact schedule first.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED as composition
  claim; sine and separable do not stack.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
