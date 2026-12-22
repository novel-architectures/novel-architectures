# Candidate 230 — Spline candidate + hashed-table composition LM

> Design batch 230–231, Dec 14, 2026, during 228 screen.
> Design only — nothing launched. 229 queued ahead.
> Evidence: the two live leads are independent mechanisms
> in different places — 219 hashed-table input capacity
> SCREEN PASS (5.7044/5.8483, gap +0.7508, shuffled ties)
> and 226 spline candidate PROOF-ELIGIBLE NEAR-MISS
> (5.8590/5.9477, gap +0.6514, worst miss +0.0852).
> Neither proof has run (Q-proof-219/Q-proof-226 queued
> behind 204 decider). 230 asks whether the gains compose
> at matched params before GPU proofs spend on either
> shape alone.

## Hypothesis (one line)

219's hashed-table input (4224 buckets x r16, shuffled-
tie capacity mechanism) feeding a 226 spline-candidate
bounded trunk at matched total params beats the exact
219 allocation (table + fixed-tanh trunk) by >0.2 at
seq256, because input capacity and candidate shape are
independent levers and their screen gains should stack.

## Why this is different

- Not a 219 or 226 rerun: composition is the variable;
  (c) is the exact 219 shape so the gap isolates adding
  the spline candidate at matched params (trunk narrowed
  by the spline coefficient cost only).
- Not 229: 229 varies table/trunk allocation with fixed
  tanh; 230 holds 219 allocation and varies candidate.
- Closed axes avoided: no long-context state, retrieval,
  shared iteration, crosses, attention hybrid, depth.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: bigram+trigram hashed tables 4224 x r16 each
projected to d, summed with char emb, 6L bounded gated
k2 trunk d~150 (narrowed from 219's d152 to pay spline
coeffs: per-channel cubic B-spline 8 basis grid -3..3,
cand = tanh(spline(v) + w*silu(v)) as 226), residual,
no pos emb, tied head char-emb only. Table init std
0.02, proj biases zeroed. Screen lr 5e-3, warmup 10,
batch 8. Proof shape follows winner at d=256.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) table + spline primary.
- (c) exact 219 allocation DECISIVE (4224xr16, 6L d152
  fixed-tanh, 874,040); DECISIVE (c)-(b) > 0.2 seq256
  isolates spline-on-table composition.
- (d) shuffled-hash at (b) shape: bucket ids permuted,
  identical params/init; (d) tying (b) confirms the
  table half is still capacity, not identity, composed.
  Spline coeff init must differ per channel or record
  the 226 exact-tie degeneracy if permuted (not used).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: table coverage, input norm share, spline
coeff drift, cand saturation vs (c), gate stats, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (gains do not compose; 219/226 proofs
proceed as separate shapes). Leak gate: n-gram context
x[<=t] only + causal padding, future-swap diff 0.0
b/c/d both seq, future-ngram leaky must FAIL. Grad
probe: hit table rows grad nonzero / unhit exactly 0,
spline coeff + gate grad nonzero every block, RF lag6
live / lag7 exactly 0 (perturbation diff, 228 lesson).
Proof only on PASS/near-miss, lr probe first (spline
extrapolation risk), second seed if within ~0.15, no
GPU while 204 decider runs; a PASS should merge
Q-proof-219/Q-proof-226 into one composed proof.

## Pre-train stability review (Dec 11 rule)

No state; risks are spline extrapolation outside knot
range + sparse table grads + input norm imbalance —
226/219 inits verbatim, coeff drift + cand sat + norm
share logged, first-batch finite assert, pre-norm +
residual + clip 1.0, fail-fast. Proof/16k lr probes
as standing (probe past 2000 on exact schedule).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED as composition claim;
  separate 219/226 proof shapes stand.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
