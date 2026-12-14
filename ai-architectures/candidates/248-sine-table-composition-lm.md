# Candidate 248 — Sine candidate + hashed-table composition LM

> Design Dec 14, 2026, during 244 screen. Design only —
> nothing launched. 245/246/247 queued ahead.
> Evidence: 243 sine candidate SCREEN PASS, best screen
> in run (5.5683/5.5213 vs bars 5.7737/6.4980, decisive
> gap vs tanh +1.0778 seq256, softsign loses too —
> periodicity specifically pays). 219 hashed tables PASS
> (5.7044/5.8483, gap +0.7508, shuffled ties = capacity).
> 230 spline+tables composed PASS (5.6497/5.5424, gap
> +0.3059 vs exact 219) — candidate-shape gains stack on
> table input. Sine is a stronger candidate lever than
> spline (+1.0778 vs +0.6514 on plain trunk) and costs
> zero params, so sine+tables is the obvious composition
> 230's result points at.

## Hypothesis (one line)

219's hashed-table input (4224 buckets x r16) feeding a
243 sine-candidate bounded trunk d152 at matched params
beats the exact 219 allocation (table + tanh trunk) by
>0.2 at seq256, because input capacity and periodic
candidate shape are independent levers and sine's plain-
trunk gain should stack on tables as spline's did in 230.

## Why this is different

- Not a 243 or 219 rerun: composition is the variable;
  (c) is exact 219 so the gap isolates adding sine at
  matched params (sine is zero-param, trunk stays d152,
  unlike 230 where spline coeffs narrowed trunk to d151).
- Not 230: candidate shape differs (fixed periodic sine
  vs learned spline); 248 asks if the stronger shape
  composes at least as well. Sine+spline stacking
  (cand=sin(spline(v))) deliberately NOT tested here —
  both act on candidate shape, stacking confounds which
  pays; tables are the independent axis.
- Not 229/232: table allocation/order unchanged.
- Closed axes avoided: no state, retrieval, sharing,
  attention, depth, kernel or residual change.

## Architecture sketch

Params exact 219: bigram+trigram hashed tables 4224 x
r16 each projected to d, summed with char emb, 6L
bounded gated k2 trunk d152, cand=sin(v) plain (no
frequency scale, 243 verbatim), gate sigmoid bias +1,
pre-LN, no pos emb, tied head char-emb only. Total
874,040 (b/c/d identical; record exact at impl).
Table init std 0.02, proj biases zeroed (219 verbatim).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) table + sine primary d152.
- (c) exact 219 allocation DECISIVE (4224xr16, 6L d152
  tanh, 874,040; expect 5.7044/5.8483); gap (c)-(b)
  > 0.2 seq256 isolates sine-on-table composition.
  Context (not a gate): 243 sine-only d168 5.5683/
  5.5213 and 230 spline+table 5.6497/5.5424 — record
  whether (b) beats both.
- (d) shuffled-hash at (b) shape: bucket ids permuted,
  identical params/init; (d) tying (b) confirms table
  half is still capacity, not identity, composed.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: table coverage, input norm share, v RMS,
frac |v|>pi/2, cos-dead frac, cand abs/sat, gate sat,
stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (sine does not compose on tables;
243/219/230 proof shapes stand separate).
Leak gate: causal n-gram context x[<=t] only + causal
padding, future-swap diff 0.0 b/c/d both seq, future-
ngram leaky must FAIL. Grad probe: hit table rows grad
nonzero / unhit exactly 0, value+gate grad nonzero
every block, init b=d shared bit-identical, fwd diff
b vs c > 0, trunk RF lag6 live / lag7 exactly 0
(post-input h; token RF lag8 via trigram).
Proof only on PASS/near-miss, lr probe first (sine
gradients oscillate + sparse table grads, Dec 11),
second seed if within ~0.15, queued behind Q-proof-230
and Q-proof-243; a PASS should merge into one composed
proof shape — driver/Thomas decides, not launched here.

## Pre-train stability review (Dec 11 rule)

No state; risks are sine gradient sign flips at large
|v| (v RMS / |v|>pi/2 / cos-dead logged, 243 showed
39-61% beyond pi/2 with no dead-zone collapse), sparse
table grads, input norm imbalance — 219/243 inits
verbatim, bounded cand + pre-LN + clip 1.0, fail-fast
non-finite, first-batch finite assert. Proof/16k lr
probe past risk point on exact schedule first.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED as composition claim;
  sine and tables do not stack, separate proofs stand.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
