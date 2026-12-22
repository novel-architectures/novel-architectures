# Candidate 18 — TRM + TTT Stack

## Name
TRM + TTT Stack

## Core mechanism (in plain words)
Two poles in one stack: a TTT fast-weight layer first, then a
TRM recursion layer on top. Phase 3 left three poles owned by
three different models — TTT hybrids own language modelling
(3.27 ppl), TRM owns recall (56.7% MQAR), the transformer owns
adaptation (48.6% switch) — and no stack owns more than one.
This is the direct test of whether the poles combine: TTT
builds the soft language statistics, TRM refines the latent
over 3 recursions for exact recall.

## Why it could beat a transformer
- It is the only stack in the run that combines the two best
  mechanisms we have actually measured (TTT's LM, TRM's
  recall) instead of combining two weak ones.
- If TRM's recall win comes from iterative refinement of a
  latent, feeding it TTT-processed representations (which
  already carry chunk-level context) should give the
  recursion more to work with than raw embeddings.

## What it would fail at
- TRM's z never converges (z_delta ~1.0-1.8 everywhere), so
  the recursion may just be extra compute on top of TTT
  rather than refinement — in which case this is TTT with a
  slow, noisy layer on top.
- If TTT blurs exact token identity before TRM sees it (the
  same risk that killed ttt_hybrid as a recall fix), TRM
  has nothing sharp to refine and recall stays at TTT's
  level (~14%).

## What would falsify it (a test that could kill it)
- MQAR: if it does not beat plain TRM (56.7%), the TTT layer
  adds nothing to recall. Kill it as a recall stack.
- Char-LM: if perplexity is worse than plain TTT (5.47), the
  TRM layer hurts the language modelling. Kill it as an LM
  stack.
- The bar for a real win: beat TRM on MQAR AND beat TTT on
  char-LM in the same model — the first model in the run to
  own two poles.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "trm_ttt" —
  [Block(TTT), TRMLayer(r=3)], d=64, ~100k params.
- Tasks: MQAR (2000), copy (1500), char-LM (1500), switch
  (2000). Running in matrix9.

## Result (matrix9, Sun Nov 15, 2026 — seed 0, d=64 unless noted)

| Task | trm_ttt | Plain TRM | Plain TTT | Transformer |
|------|---------|-----------|-----------|-------------|
| MQAR 2000 | **69.5%** (loss 1.24, 312s, 100k params) | 56.7% | 14.2% | 46.7% |
| Copy 1500 | **91.5%** (loss 0.25, 518s, 94k) | 84.0% | — | 80.3% |
| Char-LM 1500 | **3.86 ppl** (58.5% next-char, 1067s, 100k) | 9.93 | 5.47 | 9.96 |
| Switch 2000 | **35.0%** (loss 1.99, 320s) | 31.5% | 8.2% | 48.6% |

Source files: `results/torch-trm_ttt-{mqar,copy,charlm,switch}.json`.
z_delta 0.93–1.81 (latent still never converges, same as plain TRM).

**Verdict: SURVIVED — and it meets the file's own two-pole bar.** MQAR
69.5% beats plain TRM (56.7%) and char-LM 3.86 beats plain TTT (5.47)
in the same model: the first stack in the run to own two poles by the
bar written above. The feared failure did not happen — TTT did not
blur token identity before TRM (recall went UP 13 points, not down
to TTT's level). Copy 91.5% is also the best d=64 copy in the run
until trm_attn. Switch 35.0% is a small gain over TRM (31.5%) but
still far from the transformer (48.6%).

Honest caveats: it does not beat ttt_delta_hybrid on LM (3.27 ppl),
and trm_attn beats it on recall (86.5% MQAR, 96.6% copy), so it owns
two poles only against the two named baselines, not outright. Single
seed (0), one run each — same confirmation caveat as TRM itself.

## Result (matrix11, Sun Nov 15, 2026 — seed 1 MQAR confirmation, d=64)

| Task | Seed 1 | Seed 0 |
|------|--------|--------|
| MQAR 2000 | **72.1%** (loss 1.10, 339s, 100k) | 69.5% |

Source file: `results/torch-trm_ttt-mqar-seed1.json`. z_delta 1.77.

**Verdict: CONFIRMED on MQAR.** 72.1% vs 69.5% reproduces the
recall half of the two-pole bar at a second seed (and improves
it). The two-pole stack stands. The char-LM half (3.86 ppl) was
not re-run at seed 1 in this matrix, so it stays single-seed —
the full two-pole claim is confirmed on one pole, unconfirmed on
the other.
