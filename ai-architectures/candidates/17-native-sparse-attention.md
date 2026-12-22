# Candidate 17 — Native Sparse Attention (hierarchical compress + select + local)

## Name
Native Sparse Attention (NSA)

## Core mechanism (in plain words)
Keep attention, but make it sparse from the start of
training instead of approximating a dense model afterwards.
Each query reads the past through three parallel branches,
gated per head: (1) **compression** — past tokens are
grouped into blocks and each block is summarised by an MLP,
so the query gets a coarse global view cheaply; (2)
**selection** — the query picks the top-k most relevant
blocks from the compression scores and attends to the
individual tokens inside just those blocks, for fine
precision; (3) **sliding window** — the recent tokens are
always attended to directly, for local context. The three
branch outputs are combined with learned gates.

## Why it could beat a transformer
- It is the one sparse-attention design with evidence that
  it does not cost quality: a 27B-parameter MoE backbone
  pretrained with NSA maintains or exceeds full attention
  across general benchmarks, long-context tasks and
  instruction-based reasoning, and one write-up reports it
  ahead on 7 of 9 general benchmarks, with the biggest
  gains on reasoning tasks (DROP +0.042, GSM8K +0.034 in
  that write-up). (Yuan et al., DeepSeek-AI, Feb 2025,
  arXiv:2502.11089, ACL 2025.) The lesson for us is that
  sparsity can be *trained into* the representations
  instead of bolted on — the model co-adapts to only
  looking at what matters.
- For MQAR the selection branch is the interesting part:
  the query can select the block containing its key and
  ignore the rest, which is a learned retrieval step. For
  the switch probe, the compression branch gives a cheap
  global summary that could flag that the distribution
  changed, while the sliding window keeps the new rule's
  recent examples in view.
- Its successor is already shipped: DeepSeek Sparse
  Attention (DSA) in DeepSeek-V3.2 (Dec 2025, arXiv:
  2512.02556) replaces NSA's block selection with a
  learned "lightning indexer" that scores every past token
  and keeps the top-k (k=2048), cutting main-model
  attention from O(L^2) to O(Lk). The family is the live
  direction, not a dead end.

## What it would fail at
- At our toy sequence lengths (128 for char-LM, 64 for
  copy) sparsity buys almost nothing: the whole sequence
  nearly fits in a block or two, so NSA is approximately
  the transformer with extra machinery. Expect it to
  roughly tie the transformer, not beat it — this is a
  bet on the *selection* mechanism helping retrieval, not
  on efficiency, and at toy scale the efficiency side is
  untestable.
- **No public code.** DeepSeek's implementation is
  internal (one paper note lists code as "None"), so this
  would be a from-paper reimplementation, and the
  hardware-aligned blockwise kernels that make NSA fast
  are not reproducible on CPU at all. The toy prototype
  tests the algorithmic idea (compress + select + local),
  not NSA itself.
- Top-k block selection is non-differentiable and can
  collapse: if the compression scores are uninformative
  early in training, the selection branch picks random
  blocks and never learns to pick better ones. The
  sliding-window branch can then carry the whole model
  and the other two branches become decoration. Log the
  branch gates to catch this.
- Ranked last because the expected toy-scale outcome is a
  tie with the transformer, and a tie teaches us less
  than the five candidates above. It is here because it is
  the best sparse-attention representative and the
  selection mechanism is genuinely untested in our lab.

## What would falsify it (a test that could kill it)
- MQAR: if it does not beat the plain transformer (46.7%),
  the selection branch is not retrieving better than dense
  attention at this scale. Kill it — sparsity without a
  recall gain is just overhead here.
- Branch-gate diagnostics: if the learned gates put ~all
  weight on the sliding-window branch, the model has voted
  that compression and selection are useless at this scale.
  Kill it.
- Char-LM: if perplexity is worse than the transformer
  (9.96) by more than a point, the sparse pattern is
  actively hurting. Kill it.

## Prototype plan
- prototypes/torch_lab/models.py: NSALayer. d=64. Block size
  8 tokens (so a 128-token sequence is 16 blocks). Branch 1:
  block summaries via a small MLP over mean-pooled block
  K/V. Branch 2: top-2 blocks by compression score, full
  attention to their 16 tokens. Branch 3: sliding window
  of the last 16 tokens. Learned per-head scalar gates over
  the three branch outputs (softmax). Causal masking
  throughout; blocks are non-overlapping and causal.
- Tasks: MQAR (2000 steps) first, then char-LM, then copy.
  Switch probe if MQAR shows anything.
- This is the only candidate where the honest expectation
  is "tie the transformer, and learn whether selection
  helps retrieval". Say so in the result either way.

## Sources
- Yuan et al., "Native Sparse Attention: Hardware-Aligned
  and Natively Trainable Sparse Attention", DeepSeek-AI,
  Feb 2025, arXiv:2502.11089. No public code found —
  DeepSeek internal implementation.
- DeepSeek-AI, "DeepSeek-V3.2", Dec 2025, arXiv:2512.02556
  (DSA: lightning indexer + top-k selection, k=2048,
  O(Lk) main attention; open-source inference code on
  Hugging Face under DeepSeek-V3.2-Exp).
- Related: MoBA (Mixture of Block Attention, Moonshot AI,
  Feb 2025, arXiv:2502.13189) — block-level routing
  instead of NSA's three branches; HSA (Hierarchical
  Sparse Attention, arXiv:2511.23319, Nov 2025).

## Result (matrix8, Sun Nov 15, 2026 — NO RESULTS, all four runs crashed)

| Task | NSA | Notes |
|------|-----|-------|
| MQAR 2000 | CRASH | RuntimeError, first forward pass |
| Copy 1500 | CRASH | same error |
| Char-LM 1500 | CRASH | same error |
| Switch 2000 | CRASH | same error |

No `results/torch-nsa-*.json` files exist. The error, identical on
all four tasks (`logs/matrix8.log`):

```
File "models.py", line 293, in forward
    pos = sel * blk + torch.arange(blk, device=x.device)  # (B,H,T,16)
RuntimeError: The size of tensor a (2) must match the size of tensor b (8)
    at non-singleton dimension 3
```

`sel` is the top-k block selection with last dim 2 (top-2 blocks)
and `torch.arange(blk)` has length 8 (block size) — the expression
as written cannot broadcast to the intended (B,H,T,16) positions;
it needs the block indices expanded over the 8 positions in each
block (e.g. an unsqueeze/reshape) before adding the in-block
offsets. This is a shape bug in the selection branch, not a
training failure.

**Verdict: UNTESTED — blocked on a bug, not killed on its
falsifier.** No NSA number exists to judge against the transformer,
and the branch-gate diagnostics were never produced. Correction to
the record: the phase-4 brief said all five models were
"smoke-tested, 30 steps each, no crashes", but no `torch-nsa-*-s30.json`
file exists in `results/` (only omega and pkm s30 files do) — NSA
was evidently never smoke-tested, and the bug would have shown up
immediately if it had been. A one-line fix to line 293 plus a real
30-step smoke test is all that stands between NSA and a test; that
fix was not made here because the phase-4 task was run/record only,
not new builds.

## Result (matrix11, Sun Nov 15, 2026 — first real test, seed 0, d=64)

Two bugs fixed in phase 6 before running (verified in models.py):
(1) the block-index broadcasting bug above — `sel` is now expanded
over the 8 in-block positions before adding offsets; (2) softmax
over all -inf for early queries (no block ended yet) now uses -1e9
with rows zeroed where no block is valid. Real smoke tests passed
this time: `results/torch-nsa-{mqar,charlm}-s30.json`, 30 steps,
finite loss, gates ~uniform (0.33 each). The phase-4 "untested"
status is now resolved — NSA has been tested for real.

| Task | NSA | Transformer | Gates [compress, select, window] |
|------|-----|-------------|----------------------------------|
| MQAR 2000 | 23.6% (loss 2.82, 459s, 124k) | **46.7%** | [0.32, 0.51, 0.17] |
| Copy 1500 | **97.3%** (loss 0.08, 732s, 118k) | 80.3% | [0.23, 0.64, 0.14] |
| Char-LM 1500 | 8.01 ppl (39.1% acc, 1742s, 124k) | 9.96 | [0.17, 0.05, 0.78] |
| Switch 2000 | 14.8% (loss 3.01, 459s, 124k) | **48.6%** | [0.23, 0.48, 0.29] |

Source files: `results/torch-nsa-{mqar,copy,charlm,switch}.json`.
Gates are per-head means; order confirmed in models.py
(`g[...,0]*out_c + g[...,1]*out_s + g[...,2]*out_w`).

**Verdict: KILLED on its MQAR falsifier.** MQAR 23.6% does not
beat the transformer (46.7%) — the selection branch is not
retrieving better than dense attention at this scale, so per the
file's own bar, sparsity without a recall gain is just overhead
here. The other two falsifier clauses do NOT fire: the window
branch does not dominate everywhere (it dominates only on
char-LM, where selection is nearly off at 0.05 and the model is
effectively sliding-window attention), and char-LM 8.01 beats
the transformer (9.96) rather than being worse by a point. Copy
97.3% is the second-best copy score in the run, behind only
ttt_trm_attn's 99.0% — NSA beats trm_attn's 96.6% on copy at
similar params. The honest shape: the mechanism works as
designed (selection leads on recall tasks, window on LM), and it
still does not beat dense attention where it was supposed to.
NSA is a good copy mechanism and a mediocre everything else.
Single seed (0), one run each.
