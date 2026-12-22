# Candidate 07 — TTT 3:1 Hybrid (4-layer)

## Name
TTT 3:1 Hybrid

## Core mechanism (in plain words)
The Qwen3-Next rhythm (3 recurrent layers per 1 attention layer),
but with TTT fast-weight layers instead of DeltaNet layers: TTT,
TTT, TTT, Attention. Same 4-layer, ~183k-param shape as hybrid31,
so the comparison with hybrid31 is direct: same layout, better
recurrent layer.

## Why it could beat a transformer
- Hybrid31 was the second-best language modeler in phase 1 (6.89
  perplexity) and the only direction with both real-world evidence
  and a stable prototype. TTT is a stronger language modeler than
  DeltaNet (5.47 vs 7.35), so the same layout with TTT layers
  should be stronger still — and the attention layer is there for
  recall.
- Three TTT layers give the fast-weight memory more depth to build
  up representations before the attention layer reads them.

## What it would fail at
- Same risk as candidate 06: if TTT blurs exact identity, three
  TTT layers blur it three times before attention sees it, and
  recall could be worse than hybrid31's 13.0% MQAR.
- 4 layers at d=64 is slow on CPU (hybrid31 char-LM took 3333s);
  this will be slower still, so fewer steps are affordable.

## What would falsify it (a test that could kill it)
- Char-LM: if perplexity is worse than hybrid31's 6.89, the TTT
  swap did not help the layout. Kill it.
- MQAR: if it does not beat hybrid31's 13.0%, the extra TTT depth
  adds nothing for recall. Kill it.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "ttt_hybrid4" —
  [TTT, TTT, TTT, Attention], d=64.
- Tasks: MQAR (2000 steps), char-LM (1500). Running in matrix5.

## Result (fill in only after running it)

Run Nov 15, 2026 (matrix5 + matrix6, d=64 unless noted):

| Task | Result | Baseline it was judged against |
|------|--------|-------------------------------|
| MQAR 2000 | **14.5%** (loss 3.03, 306s) | hybrid31 13.0%, transformer 46.7% |
| Char-LM 1500 | **3.51 ppl** / 60.4% next-char (957s) | hybrid31 6.89, TTT 5.47, transformer 9.96 |
| MQAR 6000 (matrix6) | **13.8%** (loss 2.55, 891s) | transformer 58.2% at 6000 |

**Verdict: SURVIVED — narrowly, against its own falsifiers.**
Both falsifiers were set against hybrid31, and it beat hybrid31
on both: char-LM 3.51 vs 6.89 (the TTT swap helped the layout a
lot) and MQAR 14.5% vs 13.0% (a small win, not a real one). It is
the second-best language modeler in the whole run, behind only
candidate 08 (3.27). But the survival is thin: 14.5% MQAR is
still a third of the transformer's 46.7%, longer training made it
slightly *worse* (13.8% at 6000 steps), and three TTT layers blur
exact identity three times before attention sees it — the exact
failure mode this file warned about. It survives as a language
modeler, not as evidence that the 3:1 TTT layout fixes recall.
