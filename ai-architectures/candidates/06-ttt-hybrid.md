# Candidate 06 — TTT + Attention Hybrid (2-layer)

## Name
TTT + Attention Hybrid

## Core mechanism (in plain words)
One test-time-training fast-weight layer, then one full attention
layer, in a 2-layer stack at the same size as the plain transformer
(~100k params). The TTT layer does the language modelling (it was
the best language modeler in phase 1: 5.47 perplexity); the
attention layer does the exact recall the TTT layer is bad at
(14.2% MQAR). Each layer does what it is good at, and neither has
to do the other's job.

## Why it could beat a transformer
- Phase 1 showed the trade-off is real and clean: recurrent/TTL
  layers are good at soft language statistics, bad at exact
  retrieval; attention is the opposite. A stack that splits the
  work by layer should get the best of both, at the same parameter
  count as the transformer.
- The 3:1 hybrid (hybrid31) already showed the idea works in
  principle (6.89 perplexity, second-best), but it used DeltaNet
  layers, which are weaker language modelers than TTT. Swapping
  DeltaNet for TTT is the direct upgrade.

## What it would fail at
- The attention layer sits on top of the TTT layer's output, so if
  the TTT layer blurs exact token identity (its known weakness),
  the attention layer may have nothing sharp to attend to — the
  recall could stay bad even with attention present.
- If the TTT layer's fast-weight updates fight the attention
  layer's gradients, training could be unstable or slower than
  either alone.

## What would falsify it (a test that could kill it)
- MQAR: if it does not beat plain TTT (14.2%) by a wide margin,
  the attention layer is not rescuing recall. Kill it.
- Char-LM: if its perplexity is worse than plain TTT (5.47), the
  attention layer is hurting the language modelling. Kill it.
- The bar for a real win: beat the transformer on MQAR (46.7%)
  OR beat TTT on char-LM while also beating TTT on MQAR.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "ttt_hybrid" —
  [Block(TTTFastWeightLayer), Block(CausalAttention)], d=64.
- Tasks: MQAR (2000 steps), copy (1500), char-LM (1500). Switch
  probe (2000) to check adaptation.
- Running in matrix5.

## Result (fill in only after running it)

Run Nov 15, 2026 (matrix5, d=64; all from results/*.json and
logs/matrix5.log):

| Task | Result | Baseline it was judged against |
|------|--------|-------------------------------|
| MQAR 2000 | **13.6%** (eval loss 3.01, 189s) | TTT 14.2%, transformer 46.7% |
| Copy 1500 | **19.9%** (loss 2.20, 269s) | transformer 80.3%, DeltaNet 47.5% |
| Char-LM 1500 | **4.16 ppl** / 56.7% next-char (535s) | TTT 5.47, transformer 9.96 |
| Switch 2000 | **9.0%** (loss 3.46, 167s) | transformer 48.6% |
| MQAR 6000 (matrix6) | **14.6%** (loss 2.60, 499s) | transformer 58.2% at 6000 |
| MQAR 2000, d=128 (matrix6) | **13.9%** (364k params, 321s) | transformer 64.9% at d=128 |
| Char-LM 1500, d=128 (matrix6) | **3.25 ppl** / 63.0% next-char (1089s) | transformer 7.77 at d=128 |

**Verdict: KILLED as a recall fix (per its own falsifier), demoted
to a language-modelling variant.** The falsifier said: if it does
not beat plain TTT (14.2%) on MQAR by a wide margin, the attention
layer is not rescuing recall — kill it. It scored 13.6%, *below*
plain TTT, and 6000 steps (14.6%) and d=128 (13.9%) did not move
it either. The attention layer on top of a TTT layer has nothing
sharp to attend to: the TTT layer blurs exact token identity
before attention ever sees it, exactly the failure mode the file
warned about. Copy (19.9% vs 80.3%) and switch (9.0% vs 48.6%)
confirm the same story — the attention layer rescues nothing.

The one real gain: char-LM 4.16 ppl beats plain TTT (5.47) and
crushes the transformer (9.96), and at d=128 it is 3.25 vs the
transformer's 7.77. So the hybrid is a better language modeler
than either parent — just not a better retriever. It survives
only as a language-modelling direction, not as the recall fix it
was built to be.
