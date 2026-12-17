# Candidate 292 — B,C-bias delta (Mamba-3 bias transfer into pure 263)

## Name
292 B,C-bias: learned per-head q/k biases in plain 263 DeltaNet shape.

## Core mechanism (in plain words)
Mamba-3 (Lahoti et al., arXiv:2603.15569) adds learned biases to its B
and C projections; together with trapezoidal discretization that lets it
drop the short causal convolution earlier recurrent LMs needed. Plain
263 already has no short convolution and no q/k biases — its keys and
queries are pure functions of the current token. This candidate adds a
learned constant per head to each: q = normalize(Wq u + bq),
k = normalize(Wk u + bk), bias post-projection, pre-L2-norm so keys stay
unit-norm as the delta rule assumes. The bias is a learned default
address / DC component shared by every token: writes always partly land
in a common direction, reads always partly query it. Scrap reserve #1
(ranking B,C-bias > S-332 > S-330 > S-319), assigned by driver Dec 17.

## Novelty, stated honestly
Mamba-3's mechanism is published. Ours is the transfer test into the
pure DeltaNet shape (no conv to replace, delta correction present) plus
the matched in-leg comparison — a clean result if it wins, not an
invention. Eight add-on kills in a row around plain 263 (281-291); this
is a different axis (projection bias, not write algebra/gain/geometry).

## Why it could beat a transformer / plain 263
A constant key component gives the state a stable shared slot the model
can use for running-average / register-like information without spending
token-dependent key capacity, and a constant query component reads it
back every step. If Mamba-3's bias gain is about the constant component
itself rather than conv replacement, it should transfer.

## What it would fail at
Shared key direction raises key cosine / interference: every write
partly overwrites the same slot. If interference dominates, bcbias
loses to plain and to frozen (learned bias grows into the interference).

## What would falsify it (a test that could kill it)
Proof leg, d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds, all
arms FLA chunk_gated_delta_rule bf16 (exact rebaseline math):
- (b) bcbias: learned bq/bk (H,DK) per block, init N(0,0.1) dedicated
  seed 292000+block (proj output per-dim std ~0.58 at init, so bias is
  a ~17% perturbation, not a takeover). Params 1,878,129 (+1,536, +0.08%).
- (c) plain: DECISIVE plain 263 FLA, must replicate ~3.5083.
  Params 1,876,593.
- (d) frozenbias: identical bias init, requires_grad=False — isolates
  learned-vs-merely-present. Params 1,878,129 (same count as b).
PASS (plain-bcbias) > 0.05 AND (frozenbias-bcbias) > 0.02,
pre-registered, bands honored as written. Per-arm lr probes 600 on
exact 3000 schedule (1.25e-3/2.5e-3/5e-3), timing guard first,
leak/equiv/grad/eval-smoke gates, VERIFY_ONLY before training.
Diagnostics: bq/bk norm per block (did the bias grow/shrink?),
key_cos_abs, beta/alpha means.

## Prototype plan
aws-292/run_292.py from aws-291 pattern; pre-leg logs/proof-292-preleg.md
locked before launch. AWS g4dn (Kaggle quota too low until Dec 19).

## Result (fill in only after running it)
Pending launch Dec 17, 2026.
