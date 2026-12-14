# Candidate 242 — Stochastic-depth bounded gated conv LM

> Design batch 242–243, Dec 14, 2026, during 239 screen.
> Design only — nothing launched. 240/241 queued ahead.
> Evidence: no candidate in 205–241 ever regularized the
> residual stream stochastically; 224 showed unshared
> depth matters, 238 showed deterministic branch damping
> (LayerScale 0.1) loses, 234 showed capping stream
> growth loses. Whether RANDOM whole-branch dropping
> during training (identity at eval) regularizes the
> 6L trunk into a better optimum is untested.

## Hypothesis (one line)

A 6L bounded gated k2 trunk d168 with stochastic depth
(per-sample whole-branch drop p=0.1, train-only, branch
rescaled 1/(1-p), identity at eval) beats the identical
deterministic trunk by >0.2 at seq256 at matched params,
because random depth prevents co-adaptation across the
six residual branches at screen step counts.

## Why this is different

- Not 238 LayerScale: deterministic per-channel damping
  lost; this is random per-sample on/off with eval-time
  full strength — opposite stream-RMS profile.
- Not 224 shared iteration: depth/params unchanged,
  weights unshared; only training-time branch masking.
- Not 234 interpolation: additive residual untouched
  at eval; no stream cap.
- Closed axes avoided: no state, retrieval, sharing,
  attention, kernel, gate or candidate shape change.

## Architecture sketch

Params exact 214: 6L bounded gated k2 d168, 875,448
b/c/d identical init (drop mask consumes no init RNG;
mask RNG separate Generator seeded per step in trainer,
recorded pre-leg). Pre-LN, cand tanh, gate sigmoid
bias +1, no pos emb, tied head. (b) drop mask shape
(batch,1,1) per block per step, p=0.1 fixed (no schedule
— screen steps too short to anneal fairly; record).
Eval deterministic full trunk. Screen lr 5e-3,
warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) stochastic-depth primary p=0.1 whole-branch.
- (c) deterministic DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates stochastic-depth regularization.
- (d) element-dropout: per-element branch dropout
  p=0.1 same rescale/init; (d) tying (b) means generic
  branch noise, not whole-branch depth randomness, is
  the lever. Record init fwd diff (train mode) > 0.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: realized drop rate per block, gate/cand
sat, stream RMS (eval), train-vs-val gap, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (regularization axis closed at
screen scale). Leak gate: causal padding (1,0),
future-swap diff 0.0 b/c/d both seq in EVAL mode,
future-tap leaky must FAIL; train-mode mask is
per-sample, position-independent, causal by
construction (assert mask shape). Grad probe:
value+gate grad nonzero every block, init b=c=d
bit-identical, train-mode fwd diff b vs c > 0,
eval-mode fwd b == c at init exactly, RF lag6 live /
lag7 exactly 0 (eval perturbation).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are train/eval mismatch (rescale
asserted, eval identity asserted in probe) and mask
RNG contaminating batch/init streams (separate
Generator, asserted). Pre-norm + bounded branch +
clip 1.0, fail-fast. Screen lr standing; proof/16k
lr probes as standing (drop p may need re-probe at
16k horizon — record, do not assume transfer).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, stochastic-depth
  regularization does not pay at screen scale.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
