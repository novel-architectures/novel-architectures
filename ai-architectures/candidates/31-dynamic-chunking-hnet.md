# Candidate 31 — Dynamic Chunking (H-Net style hierarchical compression)

## Name
Dynamic Chunking (H-Net style)

## Core mechanism (in plain words)
Every model in this run so far processes the sequence at
one flat resolution: every token gets the same attention,
the same recursion, the same memory write. H-Net does the
opposite — it learns where the natural boundaries in the
sequence are and compresses the sequence into chunks
before the heavy model ever sees it. A small encoder reads
the raw tokens, a lightweight router scores the boundary
between each pair of adjacent positions (a similarity
score between neighbouring representations), and a
smoothing module interpolates representations across
uncertain boundaries so the whole thing stays
differentiable. Positions the router calls a boundary
become chunk edges; each chunk is pooled into one latent
vector. The main network — our TRM or transformer block —
then runs on the SHORT compressed sequence, and a decoder
upsamples back to full resolution for the output. One
level of chunking at toy scale: encoder -> chunk ->
main network -> decoder, an autoregressive U-Net.
The point for this run: compression is a different
resource than recursion or memory. If MQAR's keys and
values land inside the same chunk, the main network sees
a 2-4x shorter sequence, so its fixed-size memory and
its attention cover 2-4x more of the original context.
And chunking is hierarchical abstraction in miniature —
the model learns its own segmentation instead of being
handed token boundaries — which is the closest thing in
this batch to a model that builds its own representations
of the problem, the recursive-intelligence goal.

## Why it could beat a transformer
- It attacks a weakness nothing in the run has touched:
  fixed resolution. TRM+attention owns recall (MQAR
  85.3-86.5% vs transformer 46.7%) by recursing harder,
  TTT owns LM (3.27 ppl vs 9.96) by writing more memory
  — both pay full price on every token. A 2x compression
  gives the main network twice the effective context at
  the same state size, for free, if the chunks are real.
- The paper's mechanism is published and measured:
  Hwang, Wang & Gu, "Dynamic Chunking for End-to-End
  Hierarchical Sequence Modeling", arXiv:2507.07955,
  ICLR 2026. H-Nets match tokenized pipelines on
  efficiency while improving modelling, with the gains
  largest where segmentation is non-obvious (Chinese,
  code, DNA — 3.6x improved data efficiency on DNA).
  Those are large-scale LM numbers, not toy recall —
  but the mechanism (learned boundaries + smoothing)
  is exactly the part that has never been tried here,
  and the smoothing module is the published answer to
  "a hard boundary decision has no gradient", the same
  problem MoR (candidate 28) solves with a gradient
  trick on the router score.
- Parity is a secondary prize, and an honest one:
  chunking SHORTENS the effective sequence, and a parity
  circuit needs depth proportional to length. If the
  router learns to chunk the parity string into blocks
  whose XOR the main network can compute per chunk, the
  effective length halves and the problem gets easier
  instead of harder. If it does not, parity stays
  unsolved and the chunking story is an LM/recall story
  only — say so plainly.
- It composes with what already works: the main network
  can be the TRM+attention block that owns recall, so
  this is a wrapper around the best model, not a
  replacement for it.

## What it would fail at
- The router can collapse in two directions, and both
  are silent: (a) it puts a boundary everywhere, so
  compression is 1x and the model is a transformer with
  overhead; (b) it puts a boundary nowhere, so the whole
  sequence is one chunk and the main network sees a
  single vector. The diagnostics below exist to catch
  exactly this — a chunking run without the compression
  ratio and boundary histogram is uninterpretable.
- Causality is the hard constraint the paper does not
  have to respect the way we do. H-Net's router scores
  boundaries from adjacent representations that can see
  both sides; our tasks are autoregressive, so a boundary
  decision at position t may only use information up to
  t. Getting this wrong leaks the future into the chunk
  and the MQAR/copy numbers become meaningless. The
  prototype spec below enforces a causal router.
- Chunking can destroy exactly the information the
  tasks need. MQAR recall depends on exact key-value
  pairs; if the pooling inside a chunk blurs a key into
  its neighbours, recall collapses even though the main
  network is strong. Copy-with-delay has the same risk.
  A chunking model that is worse than its own main
  network run flat is a finding about pooling, not
  about chunking — run the flat ablation and say so.
- The paper's gains are at scale with real text. At toy
  scale (d=64, 2000 steps, synthetic tasks with no
  natural segmentation) the router has almost nothing
  to learn boundaries FROM — MQAR keys are random
  symbols, there is no morphology to discover. It may
  never learn, and then this is a transformer with a
  random compressor. That is a real possibility, and
  the char-LM task (Tiny Shakespeare, real text) is
  where the router has the best chance to show anything.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if chunked TRM+attention does not
  beat flat TRM+attention (86.5%) at a compression ratio
  >= 1.5x, kill it — compression bought nothing on the
  task the main network owns. Absolute floor: MQAR below
  flat TRM (56.7%) at any compression is a kill, because
  a lossy compressor on top of a good model is not a win.
- Char-LM (1500 steps): if perplexity is worse than
  flat TRM+attention's LM number, demote it to a recall
  specialist even if MQAR passes; if it is worse than
  plain TRM (9.93 ppl), the chunker hurts the LM pole —
  kill it outright.
- Parity N=32 (1000 steps, chance 50%): if it does not
  beat chance clearly (bar: >60%), the chunking parity
  story fails with TRM's — report it as such, don't
  reframe it as an LM result. If it clears 60%, it is
  the first model in the run to learn parity.
- Router diagnostic: if mean compression is < 1.2x or
  > 6x, or if the boundary histogram is identical on
  MQAR and char-LM (the router is not responding to the
  task), the router collapsed — report that as the
  mechanism failing, not the idea failing.
- Ablation (mandatory): run the same main network flat
  (no chunking) at the same seed and steps. If the
  chunked model is worse than its own flat ablation on
  MQAR, the pooling is destroying information — say so
  and do not blame the router.

## Prototype plan
- prototypes/torch_lab/models.py: `ChunkedLayer(nn.Module)`
  — wraps an existing main-network layer (TRM+attention
  first, plain transformer block as the control). Reuse
  `Block`, `CausalAttention`, `TRMLayer`, `SequenceModel`,
  `build_model` exactly as they are.
- Exact specification:
  - Encoder: one `Block(d, CausalAttention(d))` over the
    raw sequence, producing h_t per position. (One block
    only — the encoder is a feature extractor, not a
    second model.)
  - Causal router: at each adjacent pair, compute the
    boundary score from PAST information only:
    s_t = sigmoid(w . [h_t, h_{t-1}] + b), a single
    linear layer on the concatenation of the current and
    previous encoder outputs (init weight zeros, bias
    -1.0, so the prior is "no boundary" and compression
    starts near 1x — the model must LEARN to chunk,
    not unlearn over-chunking). Boundary is hard at
    inference (s_t > 0.5) and soft during training via
    the smoothing module below. (Labelled choice:
    causal router, bias -1.0 init — the paper's router
    is non-causal by default and that would leak the
    future on our autoregressive tasks.)
  - Smoothing module (the paper's learnability trick):
    chunk representations are formed by a weighted pool
    where the weight of each position decays with the
    cumulative boundary probability — i.e. positions
    after a likely boundary contribute less to the
    current chunk. Implement as: alpha_t = 1 - s_t
    (continuation probability), cumulative weight
    w_t = prod over the chunk of alpha, chunk vector =
    sum(w_t * h_t) / sum(w_t) within the chunk, with
    hard chunk edges at s_t > 0.5 for the forward pass
    and the soft weights on the gradient path (same
    pattern as MoR's router-score gradient trick in
    candidate 28 — a hard decision with a soft gradient
    is the only way the router learns at all).
  - Main network: the chunk sequence (length T / c,
    c = compression ratio) goes through the main layer
    — `TRMLayer` wrapped around attention first
    (`trm_attn` config), plain `Block` as control.
    Main network runs at chunk resolution only.
  - Decoder: upsample chunk outputs back to token
    resolution by repeating each chunk's output over its
    positions, then one `Block(d, CausalAttention(d))`
    over the upsampled sequence (causal, so no leakage),
    then the output head. (The decoder block is where
    token-level detail is restored; without it the model
    can only predict chunk-level answers.)
  - Diagnostics: `self.last_compression` = T /
    (#chunks) over the last forward pass; `self.last_
    boundary_hist` = fraction of positions that are
    boundaries, per task; `self.last_chunk_len_mean` =
    mean chunk length. Log all three in the result JSON.
  - Load balancing: add NO auxiliary loss in v1. The
    diagnostic watches collapse. If compression
    collapses to 1.0x or explodes past 6x, the v2 fix is
    an auxiliary loss (mean boundary rate vs target
    0.33, MSE, weight 0.01) — do NOT add it
    pre-emptively; a collapsed router with no aux loss
    is a finding, a router propped up by an aux loss is
    a different experiment.
- build_model entry:
  - `if name == "chunk_trm_attn": return
    SequenceModel(vocab, d, [ChunkedLayer(d, "trm_attn")],
    "chunk_trm_attn")`, and `chunk_block` for the plain
    control.
  - Expected params: encoder Block (~50k) + router
    (~129) + main TRM+attn Block (~50k) + decoder Block
    (~50k) ≈ **~150k params** — 3x the flat model, so
    this is NOT param-matched with TRM+attention. Say
    so in the result file and run the flat ablation at
    the same d; the comparison is a mechanism comparison
    at 3x params, and the compression ratio is the
    efficiency claim that has to justify it. (If a
    param-matched run is wanted, drop the decoder block
    in v2 and predict from upsampled chunks directly.)
- train.py diagnostics: add to the diagnostic loop:
  ```
  if hasattr(layer, "last_compression"):
      result["compression"] = layer.last_compression
      result["boundary_rate"] = layer.last_boundary_hist
      result["mean_chunk_len"] = layer.last_chunk_len_mean
  ```
  ChunkedLayer sits directly in `model.layers` (like
  TRMLayer), so the `layer` check catches it.
- Tasks, steps, LR: mqar 2000 (headline), parity 1000
  (headline), copy 1500, switch 2000, charlm 1500.
  LR 2e-3 (train.py default — do not change it, the
  TRM+attention comparison must be clean). Batch 64,
  seed 0, d=64.
- Smoke test: 30 steps on mqar. Criteria: finite loss,
  `torch-chunk_trm_attn-mqar-s30.json` exists,
  compression in (1.1, 4.0) (outside that range at step
  30 the router has already collapsed — check the bias
  init before training further), mean chunk length > 1.
  Cost: encoder + main + decoder is ~3 blocks vs 1, but
  the main network runs on a shorter sequence — expect
  roughly 1.5-2x TRM+attention wall time on MQAR.

## Sources
- Hwang, Wang & Gu, "Dynamic Chunking for End-to-End
  Hierarchical Sequence Modeling" (H-Net),
  arXiv:2507.07955, ICLR 2026. Abstract read directly:
  dynamic chunking learns content- and context-dependent
  segmentation jointly with the model; routing module
  predicts boundaries via a similarity score, smoothing
  module interpolates representations across uncertain
  boundaries; hierarchical encoder/main/decoder U-Net;
  matches tokenized pipelines on efficiency while
  improving modelling, largest gains on Chinese, code
  and DNA (3.6x data efficiency on DNA).
  Code: github.com/Dao-AILab/h-net (per the paper's
  project page; verify the path before cloning).
- TRM+attention (candidate 19) and its numbers are the
  baseline the main network must beat: MQAR 85.3-86.5%
  vs transformer 46.7%, copy 96.6-98.0%, char-LM via
  TTT hybrids 3.27 ppl vs transformer 9.96.
- Mixture-of-Recursions (candidate 28) is the sibling
  idea: adaptive compute per token instead of adaptive
  resolution per sequence. The two are complementary —
  MoR decides HOW LONG to think per token, chunking
  decides HOW MANY tokens the thinker sees. If both
  work, the combination (chunk, then recurse per chunk)
  is the obvious matrix-14 candidate.
- H-Net++ (Zakershahrak & Ghodratnama, arXiv:2508.05628)
  is deliberately NOT a separate candidate: it is H-Net
  plus a Transformer mixer and a hyper-prior for
  morphologically-rich languages — a scaling of this
  idea, not a different mechanism.

## Result (fill in only after running it)
