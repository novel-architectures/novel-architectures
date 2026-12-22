# Candidate 103 — H-Net dynamic chunking (single-stage, comp101 as main network)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — 100, 101, 102 are taken; 103 is the next free number.
> Design doc: `new-candidate-design-fresh.md` (Hwang et al.,
> arXiv:2507.07955, ICLR 2026). Built Nov 28, 2026 by the H-Net build
> worker. GPU proof test queued, gated on the matched seq-256 control.

## Name
H-Net (dynamic chunking, hierarchical) — single-stage, comp101 as the
main network

## Core mechanism (in plain words)
Every model in this run reads fixed 1-char units. H-Net removes that
fixed granularity: a small encoder reads the raw chars, a learned
router compresses them into variable-length chunks (boundaries where
the content changes, learned end-to-end from the next-char loss — no
tokenizer, no BPE, no hand-set boundaries), comp101 does the heavy
modelling on the chunk sequence (~57 chunks instead of 256 chars at
seq 256), and a decoder expands back to chars for prediction. The
chunk boundaries are discrete (STE) with a smoothing interpolation so
the discrete choice stays learnable, and a ratio loss targets
~4.5 bytes/chunk (the paper's observed compression, same as BPE).

## Why it could beat a transformer
It is the one axis none of the eight closed legs touched: granularity.
A chunk is a learned word-like abstraction, so comp101's fixed state
covers ~4.5x more text, its depth is spent on chunk-level structure
instead of re-spelling words, and compute is allocated where content
changes rather than uniformly. Paper evidence is at 1B+ params /
tens of billions of bytes (1-stage H-Net beats a strong BPE
Transformer compute-matched; 2-stage matches a 2x Transformer), with
active independent follow-ups (H-Net++, LDARNet, GeneZip, ByteGen).

## What it would fail at
- The router may never learn boundaries at this scale (1500 steps x
  batch 32 x seq 256 = ~12M chars vs the paper's ~30B bytes). Then the
  verdict is "engagement not reached at this scale", not "H-Net fails".
- Random/early chunking destroys local structure (cuts words at random
  points) — this is why there is NO 200-step CPU screen: it would be a
  false negative by design.
- The encoder/decoder/router overhead dominates at short seq; seq 256
  is the smallest scale where the hierarchy has room to matter.

## What would falsify it (a test that could kill it)
GPU proof test, d=128, seq 256, 1500 steps, lr 5e-3, warmup 100, vs
the matched seq-256 comp101 control (queued first, same recipe).
Verdict rule (design doc): router engages (boundaries non-random,
compression near target) AND val ties/beats the control → ALIVE,
next step is a longer run (3000+ steps) and the 2-stage version.
Router engages and val clearly WORSE → hierarchy hurts at this
scale, direction closed for the small-model run. Router stays random
after 1500 steps → scale too small to judge, report engagement not
reached.

## Prototype plan
New model class `prototypes/torch_lab/hnet.py` (HNetModel), NOT a flag
on Comp85Model — it replaces the input/output interface. Components
per the design doc §Exact form: (1) encoder, 2 LatticeBlocks with an
S4D (trained SSM) mixer — the paper's compressive encoder bias, NOT a
Transformer encoder; (2) router, cosine similarity + STE + ratio loss;
(3) downsample to chunk reps (h_enc at boundary positions), padded +
masked; (4) comp101 backbone via a refactored `backbone_hidden(h,
mask)` (comp85.py) that accepts a pre-embedded (B,C,d) chunk tensor —
TTT chunkwise update is a no-op on zero keys/values, GRU lattice gate
multiplied by the chunk mask (lattice.py); (5) upsample + smoothing,
h_up = (1-p)*main + p*h_enc; (6) decoder, 2 LatticeBlocks (S4D) on
(h_up + h_enc), shared LM head; (7) ratio loss, target 1/4.5, coef
1.0; (8) one-chunk-lag causality — decoder reads the most recent chunk
ended at or before t, never the in-progress chunk. Trainer
`train_hnet_charlm.py` mirrors run_charlm85 (AdamW, cosine + warmup,
tau anneal, same eval seeds) with loss = CE + ratio loss. Extended
leak gate (`scripts/leak-check.py --hnet` / `--hnet-leaky`).

Three deliberate deviations from the design doc's literal text, all
documented in `hnet.py`:
(a) ROUTER CAUSALITY SHIFT — the doc's s_t = cosine(h_enc_t,
h_enc_{t+1}) makes a boundary ending at t depend on token t+1, which
the decoder at t reads to predict t+1: a leak. The build scores the
pair (t-1, t). Same structure, shifted one position.
(b) SMOOTHING FORMULA vs PROSE — the doc's formula gives the encoder
the weight at a confident boundary while its prose says the chunk
dominates. The build follows the explicit formula; flip is one line.
(c) RATIO LOSS TARGETS THE HARD BOUNDARY RATE, NOT THE SOFT MEAN —
the doc's (mean_t(p_t) - target)^2 collapses in practice: it is
satisfiable with zero hard boundaries, and the router fell to 1 chunk
per sequence by step 25 and stayed there through step 100 (d=64, seq
64, mean_chunk_length 64.0 at every eval). The build targets
(mean_t(b_ste) - target)^2, which has a restoring force toward real
boundaries; after the fix, mean chunk length 3.26 → 3.88 → 3.89 → 4.05
over 100 steps (target 4.5), compression 0.26 (target 0.222).

Param count (exact, from the build): d=64 total 746,221 (backbone
488,426 + encoder/decoder/router 257,795); d=128 total 2,047,021
(backbone 1,237,034 — matches the control kernel's asserted count
exactly — + encoder/decoder/router 809,987). The design doc's ~570K
(+17%) estimate undercounted LatticeBlock cost (a full block with its
4d MLP is ~65K at d=64, not ~20K). At d=128 H-Net is +65% params over
the matched control — reported, not hidden; a proof-test win carries
that capacity caveat.

## Result (fill in only after running it)
BUILD DONE Nov 28, 2026. Extended leak gate: correct variant PASSES
(diff 0.000e+00 at both cuts, exit 0); leaky variant FAILS (diff
2.732 at t=8, exit 1) — the gate can see a chunking-boundary leak.
Comp101 regression gate still PASSES (exit 0); known-leaky comp101
still FAILS (exit 1). Local CPU smoke only (30 steps, d=64, seq 64,
batch 8, 13.8 s): finite loss (final train loss 3.840), mean chunk
length 3.47, compression 0.298, router entropy 0.659, ratio loss
0.024 — router engaged, diagnostics sane. NO screen numbers, by
design (see the design doc's testability section). Router-collapse
diagnostic (100 steps, d=64, seq 64): with the fixed ratio loss the
router holds real chunking (mean chunk length 3.26 → 4.05, target
4.5); with the doc's literal soft-mean loss it collapsed to 1 chunk
by step 25 and never recovered — that failure and the fix are in
`hnet.py` deviation (c).
GPU proof test QUEUED Nov 28, 2026, gated on the matched seq-256
control result
(`results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256-headread-perblock.json`):
kernel `kaggle/kernel-hnet-wt2-d128-causal-seq256`, slug
`charlesblob/arch-hnet-wt2-d128-causal-seq256`, d=128, seq 256,
batch 32, 1500 steps, lr 5e-3, warmup 100, seed 0, TF32 off, eta
5400 s. Result file (when it lands):
`results/torch-hnet-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json`.
VERDICT PENDING the control result + the proof-test run.
