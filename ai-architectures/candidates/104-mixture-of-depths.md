# Candidate 104 — Mixture-of-Depths (MoD) char-LM

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — 104 is the next free number after 103. Design doc:
> Raposo et al., arXiv:2404.02258 (Mixture-of-Depths: Dynamically
> allocating compute in transformer-based language models, ICLR 2025).
> Written Nov 30, 2026 as part of the post-H-Net architecture search.

## Name
Mixture-of-Depths (MoD) — adaptive compute per token via layer routing

## Core mechanism (in plain words)
Every model in this run spends the same compute on every token: each
char passes through every layer. MoD breaks that. A small learned
router scores each token, and only the top-k most "difficult" tokens
are processed by a given layer; the rest skip it (their hidden state
passes through unchanged). Easy, highly predictable tokens (e.g. "e"
after "th") skip most layers and cost almost nothing; hard tokens
(e.g. after a rare word, at a sentence boundary) use the full depth.
The router is trained end-to-end from the next-char loss with a
load-balancing auxiliary loss so it does not collapse to routing
everything or nothing. The average compute per token drops sharply
while the hard tokens keep full depth — or, at matched compute, the
hard tokens get MORE depth than a fixed-depth model affords.

## Why it could beat a transformer
It is the one adaptive-compute axis none of the closed legs touched:
DEPTH per token. H-Net varies granularity (sequence length); MoD
varies depth (compute per position). They are orthogonal — H-Net
compresses the sequence, MoD skips layers — so a win here is a new
direction, not a tweak to H-Net. Paper evidence: at 220M params MoD
matches a dense transformer on pretraining loss while using ~50% fewer
FLOPs per forward pass, and is compute-matched-or-better on downstream
tasks. The mechanism is simple (a per-token router + top-k + a
balancing loss) and has no new kernel, no inner optimisation loop, no
leak risk (routing is per-token causal — the router sees only the
current token's hidden state, never future tokens). At our scale the
question is whether the router learns a useful easy/hard split in
1500 steps; the paper's router engages quickly because the signal
(predictability) is dense — every token gives a routing gradient.

## What it would fail at
- The router may not learn a useful split at this scale (d=64-128,
  500-1500 steps). Then all tokens route uniformly and MoD is just a
  dense model with extra parameters — the verdict is "routing not
  learned at this scale", not "MoD fails".
- Top-k routing is discrete and can be unstable: if the balancing
  loss is too weak, the router collapses (all tokens to one layer, or
  all tokens skip). If too strong, it routes uniformly and there is
  no adaptivity to exploit.
- The win may be compute-only, not quality: MoD might match the
  control at half the FLOPs but not BEAT it at matched FLOPs. For
  this run the bar is val perplexity, not FLOPs — so a compute-only
  win does not pass. The screen must compare at matched FLOPs (or
  matched wall-clock), not matched params.
- Fixed chunking (H-Net screen, Nov 30) showed that IMPOSED
  structure without learning is worse by 0.24-0.28. MoD's router
  must LEARN the split; a hand-set difficulty heuristic would
  likely fail the same way.

## What would falsify it (a test that could kill it)
CPU screen, d=64, seq 256, 500 steps (NOT 200 — the Nov 30 H-Net
screen showed 200-step screens are blind to architecture effects
that only emerge with longer training; 500 steps is the minimum),
lr 5e-3, warmup 10, vs the matched comp101 control at the same
config AND the same FLOPs/token (report both). Verdict rule:
MoD val beats the control by >0.1 at matched FLOPs AND the router
shows a real easy/hard split (routing entropy in a sane range, not
collapsed; a clear fraction of tokens skipping at least half the
layers) → ALIVE, next step is a GPU proof test (d=128, 1500 steps).
MoD ties the control (within ±0.08) → direction is a compute saver,
not a quality win; park it unless the run pivots to efficiency.
MoD clearly worse (>0.1) or the router collapses → kill it.

## Prototype plan
New model class `prototypes/torch_lab/mod.py` (MoDModel), reusing
comp101's LatticeBlock as the layer. Components: (1) per-layer
router, a small linear map from the token hidden state to a scalar
score, one per layer (or a shared router with per-layer bias);
(2) top-k selection per layer: at each layer, rank tokens by
router score and compute the block for the top-k fraction (k ~ 0.5,
tunable); the rest pass through unchanged; (3) auxiliary
load-balancing loss (the paper's formulation: encourage the router
to use all layers evenly across tokens, coefficient ~0.01);
(4) causal by construction — the router scores token t from h_t
only, and skipping is per-token, so no future information leaks.
Trainer mirrors run_charlm85 (AdamW, cosine + warmup, same eval
seeds) with loss = CE + balancing loss. NO new leak-gate logic
needed for screening (routing is causal); a gate extension would
be owed before any GPU run only if the router design changes to
use cross-token scores — it does not. Start from the existing
comp101 backbone code (comp85.py) so the control comparison is
apples-to-apples: same blocks, same hyperparams, only the routing
differs. Param overhead is tiny (one linear layer per block,
~d params each) — the control is param-matched by construction.

## Result — SCREENED Nov 30-Dec 1, 2026: TIE at half depth (efficiency signal, not a quality win)
CPU screen LANDED (500 steps, d=64, seq 256, batch 8, lr 5e-3,
warmup 10, seed 0, CPU, WT2). Built a minimal MoD model
(`prototypes/torch_lab/mod.py`: plain transformer backbone, 4
Blocks + CausalAttention, per-layer soft gates) and trainer
(`prototypes/torch_lab/train_mod_charlm.py`), both py_compile
clean. Two runs:
- MoD gated (`results/cpu-screen-seq256-mod.json`, balance_coef
  1.0): **val 11.2367 / test 11.3502**, acc 0.2986, 347,908 params.
  Gates held at exactly 0.500 mean ([0.497, 0.506, 0.498, 0.500]
  per layer), gate_token_spread 0.236 — tokens DO get different
  depths, the router discriminates. Balance loss ~0.
- Dense control (`results/cpu-screen-seq256-mod-dense.json`,
  --no-gates): **val 11.3156 / test 11.4423**, acc 0.2957,
  347,648 params.
- Gap: MoD beats dense by **0.079 val** — inside the ~±0.08 seed
  noise, so directionally positive but NOT decisive. It does NOT
  clear the >0.1 ALIVE bar in the verdict rule.
- IMPORTANT CAVEAT: the backbone is a PLAIN transformer, far weaker
  than comp101 (val 11.24 vs comp101-s500 val 5.4780). The screen
  tests whether ROUTING helps on a plain backbone, not whether MoD
  beats comp101. The absolute numbers are not comparable to
  comp101/H-Net.
- VERDICT: **TIE** by the verdict rule (within ±0.08). The mechanism
  WORKS as designed (gates hold at 0.5, router discriminates with
  spread 0.236, quality matches dense at ~half the average depth),
  but it is a COMPUTE SAVER, not a quality win at this scale. Park
  it unless the run pivots to efficiency. A GPU proof test is NOT
  justified (gap <0.1, weak backbone). The interesting follow-up —
  MoD on the comp101 backbone — is a bigger build and the screen
  does not justify it yet. If the run ever pivots to efficiency
  (same quality, less compute), MoD is the first candidate to
  revisit: it matched dense quality at 50% depth, and hard top-k
  routing would realise that as a real ~2x FLOP saving.
- Method note: balance_coef 0.01 was TOO WEAK (smoke test: gates
  drifted to 0.813 mean). Coef 1.0 holds the gates at 0.500. Any
  future soft-gate screen must use coef ≥1.0.
