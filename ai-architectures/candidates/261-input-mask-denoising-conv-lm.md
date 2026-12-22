# Candidate 261 — Input span-mask denoising bounded conv LM

> Design Dec 15, 2026 ~00:45 EST during 255 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 256-260; driver dispatches.
> Evidence: every architecture-axis gain Dec 14-15 at
> proof scale was +0.00..0.06 (251-254 killed); the
> training-signal axis is barely touched (254 MTP aux
> hurt, 259 NEFTune queued). Input corruption is a
> different locus from both: mask input chars during
> training only, target stays the clean next char, so
> the trunk must use wider context instead of leaning
> on the exact previous char (RF is only lag6).

## Hypothesis (one line)

214-form trunk trained with 10% of input positions
replaced by a learned mask embedding (eval clean)
beats the same trunk clean-trained by >0.1 val ppl at
proof scale, because denoising forces context features
that transfer to clean prediction.

## Why different / closed axes avoided

Not 259 (discrete input masking, not embedding-space
noise), not 254 (no aux targets, loss unchanged), not
242 (no blocks dropped), not curriculum/data-order
(190-196, data distribution itself changes here, order
does not). Mask rate 10% pre-registered, no sweep.

## Arms

- (b) mask primary: exact-214-form d256 + 1 mask row
  (+256 params, +0.014%, record exact), train-only
  Bernoulli(0.10) per input position, seeded per step;
  targets clean. Eval clean, mask never used.
- (c) DECISIVE clean exact-214-form d256, same seed/init
  trunk (mask row absent).
- (d) random-replacement control: same rate/seed/params,
  masked positions replaced by unigram-sampled chars
  instead of mask row — same input destruction, no
  explicit "missing" signal. (d) tying (b) = generic
  input-noise effect, not denoising-with-mask.
Leak: masking train-only, eval deterministic;
future-swap 0.0 eval logits b/c/d; leaky control =
mask pattern seeded from future tokens must FAIL.
Probe: realized mask rate ~0.10, eval fwd twice
identical, init trunk b=c=d shared where shapes allow
(record), mask-row grad nonzero in (b).
Protocol: proof-scale leg d256 batch32 1500, lr probe
first (primary, exact schedule), PASS gap (c)-(b) > 0.1
AND (d) worse than (b) by > 0.02. Diagnostics:
train(clean-eval-batch)/val gap per arm, loss at
positions after masked vs unmasked prev char, mask-row
norm. Kill: gap <=0.1 or d-tie = KILLED, no rate
rescue sweep, input-corruption axis closed.
