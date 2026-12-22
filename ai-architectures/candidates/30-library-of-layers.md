# Candidate 30 — Library of Layers (adaptively ordering layers at runtime)

## Name
Library of Layers (LoL)

## Core mechanism (in plain words)
Every model in this run executes its layers in the same
fixed order, every sequence, every task. Programmers
don't work like that: they chain the same reusable
primitives — a loop, a conditional, a lookup — in
different orders to implement different algorithms. LoL
gives the model a library of transformer blocks and a
router that picks which blocks to run, in which order,
for each input. One hyperparameter (library size) moves
the model between dense, depth-recurrent and
mixture-of-experts trade-offs. The paper's headline
observation is that the model uses DIFFERENT orderings
for different problems — distinct layer orders for
Sudoku vs mazes, different orders per language/script —
and that routing can be intervened on to force a
specific solution strategy. For this run, the bet is:
MQAR, parity and char-LM are different algorithms, and
a model that can order its primitives differently per
task beats a model with one fixed order for all of them.

## Why it could beat a transformer
- It is the newest paper in the run (2 Nov 2026) and the
  only candidate whose claim is about the COMPUTATIONAL
  GRAPH rather than the memory: Rahmani et al. show LoL
  is competitive with dense, depth-recurrent and MoE
  baselines when pretrained on text, and that it employs
  distinct layer orderings to implement different solution
  strategies on synthetic Sudoku and maze data
  (arXiv:2611.03526, submitted 2 Nov 2026; abstract read
  directly). Our probes are exactly that kind of
  synthetic algorithmic data — MQAR is a lookup
  algorithm, parity is an accumulation algorithm, copy
  is a sequencing algorithm — so if distinct orderings
  per task exist anywhere at toy scale, they exist here.
- It reuses everything already built. The library is our
  existing mixers (attention, DeltaNet, TTT, NSA) — no
  new memory primitive, no new optimizer. The only new
  part is the router, one linear layer. If it works, it
  works by composing mechanisms that individually
  plateaued (DeltaNet 12%, TTT 14% MQAR) into an order
  that does better than any fixed stack of them — which
  is a different claim from the three-pole stack
  (candidate 21, killed: stacking three mechanisms in a
  fixed order interfered). LoL's answer to that kill is:
  the problem was the fixed order, not the stacking.
- The router is also a diagnostic instrument even if the
  model loses: the order distribution per task tells us
  whether the run's tasks actually want different
  computation, which no other candidate measures.

## What it would fail at
- The router can collapse to one order for everything,
  in which case LoL is just a fixed stack with extra
  parameters — the same failure as MoR's router (28)
  and the skip-LM gate (2.8% skip rate). The order
  histogram below exists to catch this, and a collapsed
  router is a kill of the mechanism, not a shrug.
- Ordering mixers is not ordering blocks: our library
  entries are mixers, not full transformer blocks (see
  Prototype plan — labelled deviation). If the paper's
  effect needs full blocks (with their own MLPs) to
  show up, the toy will miss it and the kill will be
  about the toy, not the paper. Say so if it fails.
- The fixed-order control is a serious baseline: our
  best fixed stacks already reach 86.5% MQAR
  (trm_attn) and 3.27 ppl (ttt_delta_hybrid). LoL's
  library does not include TRM, so its ceiling on
  recall is below trm_attn's from the start — the
  falsifier is set against the fixed-order control
  made of the SAME mixers, not against trm_attn, for
  exactly that reason. A LoL that beats its own
  control but loses to trm_attn is a mechanism win
  and an architecture loss; report both.

## What would falsify it (a test that could kill it)
- MQAR (2000 steps): if LoL does not beat its
  fixed-order control (same 3 mixers in fixed
  attention -> delta -> TTT order, same params) by
  >= 5 points, kill it — routing bought nothing over
  the stack it routes. Absolute bar: MQAR >= 55%
  (near plain TRM's 56.7% — if adaptive ordering
  cannot even reach the recall specialist, it is not
  a recall architecture).
- Parity N=32 (1000 steps, chance 50%): if it does
  not beat chance clearly (bar: >60%), the
  "different order per algorithm" story fails on the
  algorithmic task — report it as such. If it clears
  60%, it is the first model in the run to learn
  parity. Secondary diagnostic: the order
  distribution on parity must DIFFER from the order
  distribution on MQAR (if the router picks the same
  order for both tasks, it is not implementing
  different strategies even if the number is good).
- Char-LM (1500 steps): if perplexity is worse than
  the fixed-order control's, routing hurts the LM
  pole — demote it even if MQAR passes.
- Router diagnostic: if one order is used on > 90%
  of sequences on every task, the router collapsed —
  report that as the mechanism failing.

## Prototype plan
- prototypes/torch_lab/models.py: `LoLLayer(nn.Module)`
  — new class. It does NOT subclass anything; it holds
  a ModuleList library and a router, and applies the
  top-3 mixers in router-chosen order.
- Exact specification:
  - Library (4 mixers, all already in models.py):
    0: CausalAttention(d) — the attention primitive
    1: DeltaLayer(d) — the delta-rule primitive
    2: TTTFastWeightLayer(d, chunk=16) — the
       fast-weight primitive
    3: NSALayer(d) — the sparse-selection primitive
    Each is used as a mixer: x = x + mixer(LN(x)),
    with ONE LayerNorm shared across the library
    (a single `self.ln = nn.LayerNorm(d)` applied
    before each mixer — this is the deviation from
    the paper, where each library block is a full
    transformer block with its own MLP and norms.
    Full blocks would make the library ~180k params
    and the comparison unmanageable; mixer-only
    keeps it ~105k. Labelled in the code comment.)
    After the 3 routed mixers, one shared MLP
    (Linear(d, 4d) -> GELU -> Linear(4d, d), the
    same shape as Block's MLP) is applied once:
    x = x + mlp(LN2(x)). So the layer is "3 routed
    mixers + 1 MLP", not "3 blocks".
  - Router: mean-pool the input over T (masked by
    nothing — all positions count; the router sees
    the whole sequence, which is correct for a
    per-sequence routing decision), then
    `self.router = nn.Linear(d, 4)` -> scores s
    (B, 4). Order = argsort(s, descending) (detached
    — the ordering decision itself has no gradient).
    Take the top 3 entries in that order. Gradient
    path (the MoD trick, same as candidate 28): each
    mixer's output is scaled by its softmax weight
    p_i = softmax(s)_i, i.e. x = x + p_i *
    mixer(LN(x)) — so the router weights are on the
    gradient path and the router can learn. Without
    this scaling the router never learns (hard routing
    has no gradient); this line is load-bearing.
  - Per-sequence routing, NOT per-token: the paper
    routes per input/instance, and per-token ordering
    would make the causal structure incoherent (a
    token's mixer order would differ from the tokens
    it attends to). One order per sequence, logged
    per task.
  - Diagnostics: `self.last_order_hist` = counts of
    the 24 possible orders over the last forward pass,
    reported as the top-3 orders with their fractions
    (e.g. [attn,delta,ttt]: 0.62). `self.last_router_
    entropy` = mean entropy of softmax(s) over the
    batch (high ~ log 4 = 1.39 means the router is
    undecided; low means confident — either is fine,
    but entropy ~1.39 AND one order dominating means
    the scores are noise and the argsort is arbitrary,
    which is a different failure from confident
    collapse — report which one it is).
- build_model entries:
  - `if name == "lol": return SequenceModel(vocab, d,
    [LoLLayer(d)], "lol")`
  - Fixed-order control (same file, same matrix):
    `if name == "lol_fixed": return SequenceModel(
    vocab, d, [LoLFixedLayer(d)], "lol_fixed")` where
    LoLFixedLayer is LoLLayer with the router
    replaced by the fixed order [0, 1, 2]
    (attention -> delta -> TTT) and uniform weights
    p_i = 1/3. Implement it as a flag on the same
    class (`LoLLayer(d, fixed_order=[0,1,2])`) so the
    control cannot drift from the model.
  - Expected params: mixers 16.4k (attn) + 8.3k
    (delta) + 8.3k (TTT) + 24.5k (NSA: q/k/v/o 16.4k
    + sum_k/sum_v 8.2k) ≈ 57.5k + shared MLP 33.1k +
    LNs ~0.5k + router 260 ≈ **~91k + embedding/head
    ~8.2k = ~99k params**. Param-matched with the
    transformer (108k) within tolerance. The control
    has the same count (router weights unused but
    present — say so; the 260 params do not decide
    anything).
- train.py diagnostics: add to the diagnostic loop:
  ```
  if hasattr(layer, "last_order_hist"):
      result["top_orders"] = layer.last_order_hist
      result["router_entropy"] = layer.last_router_entropy
  ```
  LoLLayer sits directly in `model.layers`, so the
  `layer` check catches it (like TRMLayer).
- Tasks, steps, LR: mqar 2000 (headline), parity 1000
  (headline), copy 1500, switch 2000, charlm 1500.
  Run lol AND lol_fixed on mqar, parity and charlm at
  minimum — the control is part of the candidate.
  LR 2e-3 (train.py default; all four library mixers
  trained at the default or safer in their own runs —
  DeltaNet is the exception, and it is one mixer of
  four here; if the run diverges, retry at 5e-4 once
  and say so, do not silently re-run the matrix).
  Batch 64, seed 0, d=64.
- Smoke test: 30 steps on mqar for both models.
  Criteria: finite loss, both `-s30.json` files exist,
  top_orders sums to 1.0, router_entropy finite.
  Cost: 3 mixers per layer (attn + delta + TTT; NSA is
  4th in the library but only top-3 run, so NSA runs
  only when routed in) — expect between DeltaNet and
  NSA timings (MQAR ~400-600s).

## Sources
- Rahmani, McLeish, Li, Lotfi, Frossard & Goldblum,
  "Library of Layers (LoL): Adaptively Ordering
  Transformer Layers at Runtime", arXiv:2611.03526,
  submitted 2 Nov 2026. Abstract read directly:
  single hyperparameter (library size) generalising
  dense / depth-recurrent / MoE trade-offs; competitive
  with all three baselines when pretrained on text;
  distinct layer orderings on Sudoku and mazes,
  intervenable routing, distinct orders per language
  and script, router probes distinguish safe/unsafe
  text with high AUROC.
- Skipped nearby Nov 2026 work, recorded here so it
  is not re-proposed as new: Best-of-Depth
  (arXiv:2611.04663, 3 Nov 2026) — training a looped
  transformer with the lowest-loss prediction along
  its trajectory; it is a training objective on TRM,
  not a new mechanism, and belongs as a future
  ablation of candidate 28 (MoR), not a standalone
  candidate. "Inside the Loop" (arXiv:2610.24135,
  NeurIPS 2026) — a mechanistic study of looped
  transformers, no new mechanism to build.
- The three-pole stack (candidate 21, killed:
  ttt_trm_attn 84.2% MQAR / 3.91 ppl / 40.2% switch,
  worse than its two-pole parents on all three) is
  the direct motivation: fixed-order stacking
  interfered; LoL tests whether the order was the
  problem.

## Result (fill in only after running it)
- Run on Kaggle, Nov 16 2026 (Cosmo, charlesblob account): lol chain CPU (4 runs, kernel arch-matrix13-lol) + full 8-run chain on GPU (2x Tesla T4, kernel arch-matrix13-lol-gpu, after Thomas verified the phone). Local matrix-13 resume skipped lol/lol_fixed by parent instruction, so no duplication.
- lol MQAR 2000: 16.8% CPU / 26.2% GPU vs lol_fixed 12.0% GPU — beats the fixed control but nowhere near the 55% bar. lol parity 48.3% both (chance; bar 60%). lol copy 94.1% CPU / 68.4% GPU (see divergence note). lol switch 10.8% CPU / 11.1% GPU. lol charlm 5.17 ppl GPU vs lol_fixed 3.41 ppl — the fixed order is much better on charlm; the router hurts.
- VERDICT: KILLED. Router ordering does not buy recall (MQAR far below TRM 86.5% and transformer 46.7%) and loses on charlm to its own fixed-order control.
- GPU/CPU divergence note: same seed, same code, different numbers (mqar 17 vs 26%, copy 94 vs 68%) — TF32 + nondeterministic CUDA reductions diverge the router's trajectory. GPU numbers are not drop-in comparable to the run's CPU table; close calls should be decided on CPU. Future GPU runs should set torch.backends.cuda.matmul.allow_tf32=False.
