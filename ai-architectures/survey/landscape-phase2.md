# Non-transformer landscape — phase-2 update, Nov 15, 2026

What is new since `landscape-2026-11.md` (Nov 14). Sources actually
read via search on Nov 15, 2026. Vendor numbers are flagged as vendor
numbers. Nothing here is a claim about a run in this workspace.

## 1. Recurrence across tokens — the parity breakthrough (Sep 2026)

- **Recurrent Looped Transformer (RLT)** — Zhang, Feng & Qin, Sep 12
  2026 (rev. Oct 5 2026), arXiv:2610.07591. Splits layers into a
  parallel causal encoder and a recurrent decoder; the decoder's
  final hidden state feeds back into the next token through a
  learned gate. Trained on at most 40 bits, two splits reach 100%
  parity at 256 bits in every seed while the matched transformer
  stays at chance; 97% on swap-based S5 tracking at 8x training
  length vs under 1% for the transformer. Removing the feedback
  drops both to chance. This is directly relevant: parity is the
  task nobody in phase 1 learned.
- Caveats, both found in search: an independent evaluation (Empero
  AI, Sep 2026) found RLT ties a parameter-matched transformer on
  LM at 50M params, was worst of three at 140M, and needed ~20x
  the GPU-hours; a small-scale replication got only 60.8% parity
  at 4x length. The parity headline may not survive downscaling.
  Code: github.com/yifanzhang-pro/recurrent-looped-tranformer.
- **Looped / recurrent-depth transformers generally.** Geiping et
  al. 2025 (Huginn, 3.5B, ~800B tokens): more loops at test time
  raise reasoning accuracy (ARC-Easy 49.1% at r=4 to 69.9% at
  r=32). ByteDance's Ouro family scaled looped pretraining to
  7.7T tokens. A 2026 survey/meta-analysis of looped LMs (557
  core papers, preprints.org 202610.1404) finds a recurrence is
  worth less than a fresh block of parameters — looping helps
  when parameters are the limiting resource and hurts when it
  replaces them at fixed compute. SMELT (Sep 2026) is the one
  compute-matched counter-datapoint, suggesting looped MoE models
  reach the same loss with ~7-18% less training compute; single
  study, treat as tentative.
- Candidate: `candidates/12-recurrent-looped-transformer.md`.

## 2. Recursive reasoning — HRM and its simpler successor TRM

- **HRM** — Wang et al., Sapient, Jun 26 2025, arXiv:2506.21734.
  Two recurrent modules at different timescales (slow planner,
  fast worker), 27M params, ~1,000 training examples per task:
  ARC-AGI-1 40.3%, Sudoku-Extreme 55%, Maze-Hard ~75%. Code:
  github.com/sapientinc/HRM.
- **TRM** — Jolicoeur-Martineau, Samsung SAIL Montreal, Oct 6
  2025, arXiv:2510.04871. Drops the hierarchy and HRM's 1-step
  gradient approximation; one 2-layer network (~7M params, 5M
  MLP variant), full BPTT, deep supervision. Sudoku-Extreme
  87.4% (vs HRM 55%), Maze-Hard 85%, ARC-AGI-1 44.6%,
  ARC-AGI-2 7.8%. Won the ARC Prize 2025 Paper Award.
- Caveats: ARC Prize Foundation verification and a mechanistic
  analysis (Ren & Liu, 2026) argue HRM's gains owe much to
  iterative refinement and heavy data augmentation, that HRM
  depends on a puzzle_id embedding seen in training, and that
  it fails even on single-unknown-cell Sudoku. TRM answers part
  of this (it beats HRM without the hierarchy), but the whole
  family is puzzle-only: no published language-modelling result.
- Candidate: `candidates/13-tiny-recursive-model.md`.

## 3. Test-time memorisation, second generation — ATLAS

- **ATLAS** — Behrouz et al., Google, May 2025, arXiv:2505.23735.
  Successor to Titans from the same group. Three changes: the
  Omega rule (memory optimised over a sliding window of c tokens
  together, not one token at a time), polynomial/exponential
  feature maps on keys/queries, and the Muon optimizer
  (Newton-Schulz) for the memory update. MAD synthetic benchmark
  average 79.50 vs Titans 76.44, transformer 75.46, Gated
  DeltaNet 71.04; +80% accuracy over Titans on BABILong at 10M
  context. Also introduces DeepTransformers (attention replaced
  by an Omega-rule memory). No public code link turned up in
  search — the paper is the spec.
- This is distinct from phase-2 work (TTT-in-hybrid, bounded
  surprise): different inner objective and different inner
  optimizer, not a re-ratio.
- Candidate: `candidates/14-atlas-omega-rule.md`.

## 4. Sparse attention goes native — NSA and DSA

- **NSA (Native Sparse Attention)** — Yuan et al., DeepSeek-AI,
  Feb 2025, arXiv:2502.11089, ACL 2025. Three gated branches:
  block compression, top-k block selection, sliding window.
  A 27B-parameter MoE backbone pretrained with NSA maintains or
  exceeds full attention on general, long-context and reasoning
  benchmarks (one write-up: ahead on 7 of 9 general benchmarks).
  No public code — DeepSeek internal implementation.
- **DSA (DeepSeek Sparse Attention)** — DeepSeek-V3.2, Dec 2025,
  arXiv:2512.02556. Replaces block selection with a learned
  "lightning indexer" plus top-k token selection (k=2048),
  main-model attention O(L^2) to O(Lk); shipped in V3.2, with
  open-source inference code on Hugging Face. Related: MoBA
  (Moonshot AI, Feb 2025, arXiv:2502.13189), HSA (Nov 2025,
  arXiv:2511.23319).
- Candidate: `candidates/17-native-sparse-attention.md`.

## 5. Sparse memory layers — now a serious contender

- **Memory Layers at Scale** — Berges et al., Meta FAIR,
  arXiv:2412.09764, ICML 2025. Product-key trainable key-value
  lookup replaces FFNs: up to 128B memory parameters, 1T tokens,
  backbones to 8B. Beats dense models with >2x the compute and
  MoE models matched for compute and parameters; gains >100% on
  factual QA (NaturalQuestions, TriviaQA). Code:
  github.com/facebookresearch/memory (CC-BY-NC). One write-up
  of the repo reports ~3 memory layers is the sweet spot.
- Follow-ups: UltraMemV2 (arXiv:2508.18756) redesigns value
  processing to put memory in every block; PEER (arXiv:
  2407.04153) bridges memory layers and MoE with a million
  rank-one experts.
- Candidate: `candidates/16-product-key-memory-layers.md`.

## 6. Diffusion LMs — watched, not a candidate yet

- **LLaDA** (8B, arXiv:2502.09992), **LLaDA 1.5**, **Dream 7B**
  (arXiv:2508.15487, Apr 2025 — best open diffusion LM to date
  per its authors, beats LLaDA across general/math/code with
  1/4 the training data), **Mercury** (Inception Labs, 2025;
  Mercury Coder 2, Feb 2026) and **Gemini Diffusion** (DeepMind,
  2025). The 2025-26 survey literature reports dLLMs now
  comparable to AR counterparts on code/math with ~10x decoding
  speedups (~1000 tokens/sec). **BD3-LM** (Arriola et al., ICLR
  2025, arXiv:2503.09573) is the hybrid worth watching: block
  diffusion — autoregressive over blocks, diffusion within each
  block — with KV caching and parallel sampling; state of the
  art among discrete diffusion models, within ~0.5-1.0 perplexity
  of AR on WikiText-103 at GPT-2 scale per a secondary analysis.
- Why not a candidate now: our char-LM perplexity comparison
  assumes one next-token distribution per position; diffusion
  needs a different eval (generative perplexity / denoising
  steps), and at toy scale the iterative-refinement advantage
  (planning, infilling) does not map onto MQAR/copy/parity.
  BD3-LM is the form to revisit if a reasoning/planning probe
  is ever added. Deprioritised, not rejected.

## 7. Older ideas revisited — DNC

- **Differentiable Neural Computer** — Graves et al., Nature
  2016, doi:10.1038/nature20101. External N x W memory matrix,
  content addressing, temporal linkage, allocation and
  deallocation. The 2019 improved DNC (ICLR 2019,
  arXiv:1904.10278) gets zero error and 3x faster convergence
  on large repeated copy, where the original DNC could not
  solve it at all. Old, hard to train, never scaled to LM —
  but it is the only candidate built specifically for the
  copy/associative-recall tasks, and it is structurally
  different from everything in phase 1 (addressable store,
  not a state vector).
- Candidate: `candidates/15-differentiable-neural-computer.md`.

## Rejected / not proposed (and why)

- **Plain Mamba / Mamba-3, RWKV-7, xLSTM, Hyena, plain Gated
  DeltaNet-2** — covered in the phase-1 survey; incremental
  variants of the fixed-state recurrence already tested
  (DeltaNet 12% MQAR). A new decay gate is not a new
  mechanism.
- **Bigger state / bigger model at the same architecture** —
  fails the Jelassi pigeonhole test in principle; phase 1
  showed longer training widens the recall gap, not closes it.
- **Re-ratioed hybrid (e.g. 1:1 or 5:1 instead of 3:1)** —
  tuning, not a mechanism; phase 2 is already testing the
  hybrid family.
- **RAG / retrieval over the context** — external lookup, not
  an architecture; explicitly excluded by the task.
- **Mixture-of-SSMs / MoE of recurrent layers** — routing
  between the same fixed-state experts; no new storage
  primitive.
- **Infini-attention / compressive memory** — compressive
  memory plus local attention is close to DeltaNet plus a
  sliding window, both already tested; nothing new to falsify.
- **Coconut / latent chain-of-thought** — latent reasoning
  without tokens, but needs supervision of the latent steps
  and is a training trick on top of a transformer, not a
  memory primitive. TRM/RLT cover the latent-iteration idea
  with cleaner falsifiers.
- **Multi-token prediction** — a training objective (already
  in Qwen3-Next), not a memory or retrieval mechanism.
- **Full diffusion LM (LLaDA-style)** — see section 6: eval
  mismatch at toy scale; BD3-LM kept as the watch item.

## Ranked candidate list (phase 2 research)

1. RLT (`12`) — only one that directly targets parity, the
   task nobody learned; cheapest to build.
2. TRM (`13`) — strongest tiny-model iterative result; tests
   the other kind of iteration (latent answer vs across tokens).
3. ATLAS Omega rule (`14`) — windowed memory + feature maps;
   attacks TTT's recall weakness with a mechanism, not a tweak.
4. DNC (`15`) — built for copy/associative recall; highest
   implementation risk.
5. Product-key memory layers (`16`) — strongest published
   evidence of any candidate, but its win is factual QA, and
   in-context associations may not live in a trained table.
6. NSA (`17`) — best sparse-attention representative; expected
   toy-scale outcome is a tie with the transformer.
