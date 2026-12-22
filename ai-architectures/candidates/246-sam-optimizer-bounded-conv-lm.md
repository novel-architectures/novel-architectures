# Candidate 246 — SAM optimizer + bounded gated conv LM

> Design batch 246–247, Dec 14, 2026, during 243 screen.
> Design only — nothing launched. 244/245 queued ahead.
> Evidence: every 205–245 candidate changed the MODEL;
> the optimizer has been fixed AdamW throughout (147
> Muon was H-Net era, never on the 214 trunk). 242
> showed the trunk is underfit, not overfit, at screen
> steps, so dropout-style regularization taxes fitting.
> Sharpness-aware minimization (SAM) is the opposite
> bet: same steps, same tokens, but each step descends
> the worst-case loss in a rho-ball, landing in flatter
> minima that generalize better per step.

## Hypothesis (one line)

A 6L bounded gated k2 trunk d168 trained with SAM
(rho=0.05, AdamW base, identical steps/tokens/init)
beats the identical trunk trained with plain AdamW by
>0.2 at seq256 at matched params, because flat-minimum
seeking buys generalization the fixed recipe leaves on
the table at screen step counts.

## Why this is different

- Not 242 stochastic depth / dropout: no noise, no
  dropped branches, eval identical; the training
  OBJECTIVE changes (max over rho-ball), not the model.
- Not 147 Muon: base optimizer stays AdamW; SAM wraps
  it with an adversarial weight perturbation.
- Not a recipe tweak (lr/wd/schedule): lr 5e-3,
  warmup 10, cosine, wd 0.01 all standing; rho is the
  only new knob, fixed pre-leg, no tuning sweep.
- Closed axes avoided: model is exact 214, no state,
  retrieval, sharing, attention, kernel, gate,
  candidate, table, head or norm change.

## Architecture sketch

Params exact 214: 6L bounded gated k2 d168, 875,448
b/c/d identical init (SAM consumes no init RNG).
Pre-LN, cand tanh, gate sigmoid bias +1, no pos emb,
tied head. (b) SAM: per step, grad g at theta,
perturb eps = rho * g/||g|| (rho=0.05 fixed, global
norm over all params, recorded pre-leg), grad at
theta+eps, restore theta, AdamW step on perturbed
grad, clip 1.0 on the perturbed grad. Batch stream
seed=1000+step identical all arms. Screen lr 5e-3,
warmup 10, batch 8. Compute fairness recorded: b/d
cost ~2 fwd/bwd per step (s/step logged); steps and
tokens matched, compute is not — a PASS owes a
compute-matched check before any proof claim.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) SAM primary rho=0.05 d168.
- (c) plain AdamW DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates flat-minimum seeking.
- (d) random-perturbation control: eps = rho * u/||u||,
  u random Gaussian per step (separate Generator
  seeded 246000+seed*100000+step), same restore/step
  procedure and compute as (b); (d) tying (b) means
  generic weight perturbation, not adversarial
  sharpness, is the lever. Record init fwd b=c=d
  exact (optimizer-only difference).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: perturb norm (assert = rho), grad norm
pre/post perturbation, sharpness gap (loss at
theta+eps minus loss at theta), clip fraction,
gate/cand sat, stream RMS, buckets, s/step ratio.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (optimizer-geometry axis closed at
screen scale). Leak gate: causal padding (1,0),
future-swap diff 0.0 b/c/d both seq (model identical
all arms), future-tap leaky must FAIL. Grad probe:
value+gate grad nonzero every block, init b=c=d
bit-identical, fwd b=c=d exact at init, perturb norm
= rho asserted, theta restored bit-exact after
perturbation, RF lag6 live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first (SAM
interacts with lr horizon — probe past risk point,
Dec 11), compute-matched control owed, second seed
if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are perturbation compounding with
lr 5e-3 near peak on longer horizons (sharpness gap
+ grad norms logged, fail-fast non-finite) and
restore bugs silently training perturbed weights
(bit-exact restore asserted in probe). Bounded cand
+ pre-LN + clip 1.0. Screen lr standing; proof/16k
lr+rho probes mandatory — do not assume rho=0.05
transfers to 16k horizon.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, SAM does not pay
  at screen scale; AdamW recipe stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
