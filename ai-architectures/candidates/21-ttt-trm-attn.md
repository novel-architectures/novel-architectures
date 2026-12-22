# Candidate 21 — TTT + TRM + Attention (three-pole stack)

## Name
TTT + TRM + Attention

## Core mechanism (in plain words)
Three layers, one per pole: a TTT fast-weight layer (language
modelling, the best LM mechanism in the run), a TRM recursion
layer (recall, the best recall mechanism in the run), and a
full attention layer (adaptation, the only mechanism that has
ever done well on the switch probe). Phase 4 showed two-pole
stacks work: trm_ttt owns LM + recall (3.86 ppl, 69.5% MQAR)
and trm_attn owns recall + adaptation (86.5% MQAR, 42.1%
switch). This is the direct test of whether all three poles
can live in one stack — and whether the transformer keeps
any pole at all.

## Why it could beat a transformer
- Every two-pole combination tried so far improved on its
  parts. If the poles compose additively, this stack should
  beat the transformer on MQAR and char-LM and close the
  switch gap to near zero, in one model.
- It is also the natural endpoint of the run's whole arc:
  the hybrid direction (phase 1), TTT (phase 2), recursion
  (phase 3), and two-pole stacks (phase 4) all point here.

## What it would fail at
- Three different mechanisms in one stack is the most
  complex composition tried. The TRM layer's never-converging
  latent (z_delta ~1.0) feeding an attention layer could
  destabilise training, or the attention layer could
  dominate and the TRM layer could be ignored (like the
  skip-LM gate collapsing, or RLT's feedback staying off).
- At ~150k params it is the largest d=64 model in the run
  (transformer: 108k). A win here is partly a size win —
  say so honestly. The clean comparison is trm_attn (108k)
  on recall/switch and trm_ttt (100k) on LM.

## What would falsify it (a test that could kill it)
- MQAR: if it does not beat trm_attn (86.5%), the TTT layer
  adds nothing on top of the best recall stack. Kill it.
- Char-LM: if perplexity is worse than trm_ttt (3.86), the
  attention layer hurts the LM pole. Kill it.
- Switch: if it does not beat trm_attn (42.1%), the third
  layer adds no adaptivity either. Kill it.
- The bar for the headline: own all three poles — beat the
  transformer on MQAR and char-LM and match it on switch
  in a single model.

## Prototype plan
- prototypes/torch_lab/models.py: build_model "ttt_trm_attn" —
  [Block(TTT), TRMLayer(r=3), Block(CausalAttention)], d=64,
  ~150k params.
- Tasks: MQAR (2000), copy (1500), char-LM (1500), switch
  (2000). Running in matrix11.

## Result (fill in only after running it)

## Result (matrix11, Sun Nov 15, 2026 — seed 0, d=64)

| Task | ttt_trm_attn | trm_attn | trm_ttt | Transformer |
|------|-------------|----------|---------|-------------|
| MQAR 2000 | 84.2% (loss 0.65, 440s, 150k params) | **86.5%** | 69.5% | 46.7% |
| Copy 1500 | **99.0%** (loss 0.03, 692s, 144k) | 96.6% | 91.5% | 80.3% |
| Char-LM 1500 | 3.91 ppl (59.2% next-char, 1413s, 150k) | 7.73 | **3.86** | 9.96 |
| Switch 2000 | 40.2% (loss 1.59, 448s, 150k) | **42.1%** | 35.0% | 48.6% |

Source files: `results/torch-ttt_trm_attn-{mqar,copy,charlm,switch}.json`.
z_delta 0.74–1.11 (latent still never converges).

**Verdict: KILLED on all three of its own falsifiers — narrowly,
on every one.** MQAR 84.2% does not beat trm_attn (86.5%), so the
TTT layer adds nothing on top of the best recall stack. Char-LM
3.91 does not beat trm_ttt (3.86), so the attention layer hurts
the LM pole slightly. Switch 40.2% does not beat trm_attn
(42.1%), so the third layer adds no adaptivity either. The
headline bar — own all three poles in one model — fails: it owns
none of the three outright. The poles interfere rather than add:
adding TTT to trm_attn cost 2.3 points of MQAR and 1.9 points of
switch; adding attention to trm_ttt cost 0.05 ppl of LM. The one
genuine record is copy: 99.0% is the best copy score in the
entire run (trm_attn 96.6%, TRM at d=128 97.7%), at ~150k params
— 1.4x trm_attn, so part of that is size. Single seed (0), one
run each. The three-pole stack is demoted below its two-pole
parents; the run's arc ends with stacking stopping at two.
