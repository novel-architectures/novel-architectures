# Non-transformer landscape — survey, Nov 14, 2026

Sources actually read via search on Nov 14, 2026. Vendor numbers are
flagged as vendor numbers. Nothing here is a claim about a run in this
workspace; run results live in results/.

## 1. Delta-rule linear attention — the current frontier
- **Gated DeltaNet** (Yang et al., Dec 2024): linear attention whose
  state is a matrix updated by the delta rule — write the correction,
  not the whole fact: S <- S + beta (v - S^T k) k^T, with a learned
  per-step decay gate. Fixes much of linear attention's recall
  weakness vs Mamba-2 and plain linear attention.
- **Gated DeltaNet-2** (NVIDIA, May 2026, arXiv 2605.22791): decouples
  the erase gate (key axis) from the write gate (value axis) and keeps
  channel-wise decay. At 1.3B params / 100B FineWeb-Edu tokens it
  reports the strongest overall results among Mamba-2, Gated DeltaNet,
  KDA and Mamba-3 variants on LM, commonsense and retrieval, with the
  clearest gains on long-context RULER multi-key needle retrieval.
  Code: github.com/NVlabs/GatedDeltaNet-2. (Vendor numbers.)
- **Mamba-3** (2026): exponential-trapezoidal discretization,
  complex-valued state transitions, multi-input multi-output form.
  Competitive with Gated DeltaNet on retrieval, per the same paper's
  tables, but not ahead of Gated DeltaNet-2.
- **KDA**: refines Gated DeltaNet's per-head scalar decay into
  per-channel gating.

What they fix: O(T) training, O(1) decoding, constant state, much
better recall than first-generation linear attention.
What they lose: exact recall still worse than softmax attention when
many associations share one fixed-size state. This is the central
tension of the whole field.

## 2. Log-Linear Attention (ICLR 2026)
- Replaces the flat state with a hierarchical one (Fenwick-tree style):
  O(T log T) time, O(log T) memory at decoding, instead of O(T) / O(1).
- Applied to Mamba-2 and Gated DeltaNet: MQAR (64 pairs) improves
  Mamba-2 89.6 -> 92.9 and Gated DeltaNet 79.0 -> 84.4 at dim 32;
  WikiText/LAMBADA perplexity improves slightly; RULER multi-needle
  improves in 8/9 cases (Mamba-2) and all multi-needle cases (GDN).
  Parameter cost <3% (Mamba-2) / <0.4% (GDN).
- Lesson: giving the state *structure* (hierarchy) helps recall more
  than giving it *size*. This directly motivates the sorted-key idea
  (candidates/04-sorted-key-memory.md).

## 3. Hybrids — the shipped answer so far
- **Qwen3-Next** (Sep 2025, 80B total / 3B active): 48 layers as 12
  repeats of [3 x Gated DeltaNet, 1 x gated full attention], MoE with
  512 experts (10 routed + 1 shared per token), 262k native context
  (extendable to ~1M with YaRN), native multi-token prediction.
  Qwen's own experiments: linear attention is cheaper but weaker at
  recall; full attention recalls but costs quadratically; 3:1 was the
  ratio that consistently won in their tests. (Vendor figures.)
- **Qwen3.5** (Feb 2026, 397B / 17B active) promotes the same 3:1
  layout to flagship status. **Qwen3.6** continues it.
- **Kimi Linear / MiniMax-01**: same 3:1-ish rhythm with different
  linear layers (KDA + MLA, Lightning Attention).
- **Jamba, Griffin, Hymba**: earlier hybrids, same idea — recurrent
  layers for the bulk, attention sparingly for exact recall.
- What hybrids fix: most of the recall gap, at most of the efficiency.
  What they lose: they do not remove the fixed-state limit; they
  route around it with attention layers. The attention fraction is
  the tax.

## 4. Test-time training / neural memory — Titans
- **Titans** (Google, Dec 2024): three memories — short-term sliding
  window attention, a deep neural long-term memory module updated at
  test time by gradient steps on an associative-memory loss, and
  persistent task memory. The memory update is gated by *surprise*:
  surprising inputs trigger a stronger update. Claims perfect recall
  over 100k+ tokens at constant memory and linear cost, and beats
  transformers and recurrent models on LM, reasoning and long-doc
  retrieval. (Vendor/paper claims; no independent reproduction at
  frontier scale on record.)
- **TTT (test-time training)**: fast weights updated by gradient
  steps on a self-supervised reconstruction loss during inference.
  The delta rule is the closed-form cousin of this idea.
- What they fix: the state is no longer a fixed-size passive store;
  it is a learned function that can in principle hold more than a
  matrix of the same size.
  What they lose: test-time gradient steps cost compute and can be
  unstable; surprise gating only helps if the surprise signal is
  trustworthy; nobody has shown this winning at frontier scale yet.
- This motivates candidates 01 and 02 (surprise-gated delta rule,
  fast-weight consolidation).

## 5. RWKV, Hyena, and the rest
- **RWKV-7**: RNN-style with parallel training, strong on LM at
  moderate scale, still weaker on exact recall than attention.
- **Hyena / long convolutions**: implicit long filters, O(T log T)
  via FFT. Good at long-range smoothing, weak at precise recall.
- **Diffusion / non-autoregressive LMs**: parallel decoding and
  iterative refinement. Interesting for reasoning/planning, but a
  decoding change rather than a new memory, and hard to test fairly
  at toy scale. Deprioritised for this run.

## 6. The hard limit everyone is working around
- **Jelassi et al. 2024 ("Transformers are Better than SSMs at
  Copying")**: a fixed-size SSM state cannot bit-perfectly copy an
  arbitrarily long random string — pigeonhole argument. Empirically,
  hybrid Mamba-2 models show 36-88% errors on a 19-digit copy bench,
  while a Gated DeltaNet hybrid at 3:1 attention ratio scored 0%
  errors on a small validation (community bench, n=5, unconfirmed).
- Implication for this run: any candidate that is just "a bigger
  fixed state" cannot win in principle. A candidate must change the
  *structure* of storage or retrieval — sorting, stacking, graphs,
  iteration, surprise-based selection — or it is a tuning change.
  This is the falsification standard applied to every candidate.

## 7. Where the field is heading (my read, Nov 14)
- The shipped frontier is convergent: ~3:1 recurrent-to-attention
  hybrids with a delta-rule recurrent layer. The interesting
  frontier is structural memory: hierarchy (log-linear), surprise
  gating (Titans), and whatever replaces the flat associative
  matrix. The next break, if there is one, is likelier to be a new
  storage/retrieval primitive than a better decay gate.
- Open weights to watch: Qwen4-Max-Preview launched Nov 11, 2026
  (14-day preview, Token Plan only, no benchmarks published yet).
  Its architecture is not public; do not assume it is a break.
