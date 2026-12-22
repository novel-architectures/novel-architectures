# Candidate 274 — Deep-supervision bounded conv LM

> Design Dec 15, 2026 ~05:40 EST during 261 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 262-272; driver dispatches.
> Evidence: 254 MTP aux (future targets) hurt -0.025;
> depth supervision is the orthogonal locus — same
> next-char target, gradient injected at every block
> instead of only through 6 blocks of bounded tanh
> branches. If early blocks are undertrained through
> the saturating stack, direct signal is a bigger
> lever than the +0.00..0.06 mechanism band.

## Hypothesis (one line)

214-form d256 with per-block next-char aux losses
(shared tied head, weight 0.1 per block, final loss
weight 1.0) beats the same trunk final-loss-only by
>0.1 val ppl at proof scale.

## Why different / closed axes avoided

Not 254 (no future targets, same t+1 target at every
depth), not 257 depth-reads (no inference change,
aux heads removed at eval — shared head, zero extra
params), not 270 self-distillation (targets are true
labels, not teacher logits), not focal (272, loss
reweighting at final only). Aux weight 0.1/block
pre-registered, no sweep.

## Arms

- (b) deep-sup primary: exact-214 d256, aux CE at
  blocks 0-4 outputs (ln_f + tied head shared),
  weight 0.1 each, final weight 1.0. Params identical
  to (c). Eval final head only.
- (c) DECISIVE final-loss-only exact-214 d256, same
  seed/init (anchor ~3.8418 @2.5e-3).
- (d) shuffled-target aux control: same aux weights/
  compute, aux targets batch-rolled (wrong sequence)
  — same gradient magnitude injection, no true signal.
  (d) tying (b) = generic gradient-noise effect.
Leak: aux uses same-position target y_t only (label,
not input); eval future-swap 0.0 b/c/d; leaky control
aux target shifted to y_{t+1} input-side must FAIL
future-swap on train-mode logits... recorded precisely
at pre-leg (label leak vs input leak distinction).
Probe: aux loss per block decreasing, aux grad share
per block, init b=c=d, eval fwd b=c=d at init,
RF lag6/lag7 (aux RF smaller per block, record).
Protocol: proof-scale d256 batch32 1500, lr probe
first (primary, exact schedule), PASS gap (c)-(b)
> 0.1 AND (d) worse than (b) by > 0.02. Diagnostics:
per-block aux CE final, per-block grad norms b vs c,
train/val gap, gate/cand stats. Kill: gap <=0.1 or
d-tie = KILLED, no aux-weight rescue, deep-supervision
axis closed.
