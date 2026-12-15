# Candidate 269 — Muon optimizer bounded conv LM

> Design Dec 15, 2026 ~05:12 EST during 259 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 260-268; driver dispatches.
> Evidence: every proof gap Dec 14-15 was +0.01..+0.06
> architecture-side; optimizer axis only tested SAM
> (246, hurt). Muon (orthogonalized momentum via
> Newton-Schulz, 2024) reports ~2x data efficiency vs
> AdamW on LM pretraining — a bigger claimed effect
> than any architecture tweak tried, never run here.

## Hypothesis (one line)

Exact-214-form trunk trained with Muon on 2D conv/head
weights (AdamW on embeddings/LN/biases, standard split)
beats the same trunk AdamW-trained at matched params/
steps by >0.1 val ppl at proof scale.

## Why different / closed axes avoided
Not SAM geometry (246 perturbs weights), not EMA
estimator (260 averages iterates), no architecture/
objective change, params identical b/c. (d) control:
spectral-normalized momentum (same momentum, Frobenius
rescale instead of orthogonalization) — if (d) ties
(b), generic update rescaling, not orthogonalization.

## Arms
- (b) Muon primary: NS5 orthogonalization, lr probe
  must include Muon-scale lrs (probe grid recorded
  pre-leg; Muon lr ~0.02 class vs AdamW 2.5e-3 —
  probe each arm-class fairly, decisive (c) at its
  best probe lr, 258 caveat).
- (c) DECISIVE AdamW exact-214-form, identical params.
- (d) Frobenius-rescaled momentum control, matched lr grid.
Leak: optimizer only, eval future-swap 0.0; leaky =
future-tap conv must FAIL. Probe: NS output singular
values ~1, update RMS logged, init b=c=d shared.
Protocol: proof d256 batch32 1500, timing guard first
(NS iterations cost), PASS gap (c)-(b) >0.1 AND
(d)-(b) >0.02. Diagnostics: update/weight RMS ratio,
clip frac, grad norms. Kill: gap <=0.1 or d-tie =
KILLED, no lr rescue beyond probe grid.
