# Candidate 237 — Maxout candidate + bounded gated conv LM

> Design batch 236–237, Dec 14, 2026, during 233 screen.
> Design only — nothing launched. 234/235 queued ahead.
> Evidence: 226 showed candidate-path shape matters
> (spline candidate gap +0.6514, saturation collapsed
> 0.18–0.32 vs 0.49–0.74 fixed tanh). Maxout is the
> opposite shape bet: piecewise-linear convex candidate
> cand = max(v1, v2) over two conv candidate paths,
> unbounded above, no saturation at all — never tested
> in 205–235 (220 dynamic kernel mixed whole kernels
> by coefficient; this maxes candidate activations).

## Hypothesis (one line)

A 6L bounded trunk with maxout candidate
cand = max(v1, v2) (two candidate conv paths, plain
sigmoid gate) at matched params beats the same trunk
widened with fixed tanh candidate by >0.2 at seq256,
because removing candidate saturation entirely beats
reshaping it (226) if saturation is the binding cost.

## Why this is different

- Not 226/233 spline: no basis/coefficients; shape is
  a hard max over two learned linear paths.
- Not 220 dynamic kernel: no per-position mixing
  coefficients; selection is per-channel activation
  max, gradient routes to the winning path only.
- Not 212 GLU / 214 gate: gate stays plain sigmoid;
  the candidate nonlinearity is the variable.
- Closed axes avoided: no tables, state, retrieval,
  sharing, crosses, attention, depth.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: 6L bounded gated k2 trunk d~140 (two
candidate halves + gate half from one conv, out 3d),
pre-LN, cand = max(v1, v2), gate = sigmoid(g) bias
+1, residual, no pos emb, tied head. Candidate
unbounded above — record cand norm; if impl finds
blow-up risk, a recorded soft clip is a spec change
requiring pre-leg note, not a silent fix.
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) maxout-candidate primary.
- (c) fixed-tanh DECISIVE: trunk widened to matched
  params (214 shape d168 if exact, 875,448); gap
  (c)-(b) > 0.2 seq256 isolates candidate shape vs
  width (same decisive arm as 226/233).
- (d) mean-candidate control: cand = (v1+v2)/2,
  identical params/init to (b); isolates max
  selection vs simply having two candidate paths.
  (d) tying (b) means path count, not max, is lever.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: winner fraction v1 vs v2 per block,
cand norm/sat vs (c), dead-path fraction (path
winning <1% = dead), gate sat, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (candidate shape lever is spline
only; 226 proof shape stands). Leak gate: causal
padding asserted, future-swap diff 0.0 b/c/d both
seq, future-tap leaky conv must FAIL. Grad probe:
both candidate paths + gate grad nonzero every block
at init (winner fraction strictly inside (0,1)),
init b=d params, RF lag6 live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first
(unbounded candidate = extrapolation risk), second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; main risk is unbounded candidate norm
growth through residual (no tanh bound) — cand norm
+ winner fraction logged per block, pre-LN, gate
sigmoid-bounded, clip 1.0, fail-fast non-finite,
first-batch finite assert. Screen scale only; proof
(if earned) gets lr probe past risk point first.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, maxout shape adds
  nothing; spline is the candidate-path lever.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
