# Candidate 209 — Causal MLP-Mixer: learned position mixing, no attention

> Design batch 208–209, Dec 13, 2026. Design only — nothing launched,
> 204 seed 1 undisturbed. Picked for screen-scale trainability after
> 205/206/207: token mixing is a direct learned linear map per
> position, so local structure is representable from step 0 with no
> attention pattern to discover and no state to learn to write.

## Hypothesis (one line)

Attention's content-based routing is not what char LM needs at this
scale — a fixed learned causal mixing matrix over positions
(MLP-Mixer token-mixing, triangular-masked) plus channel MLPs
matches or beats the H-Net control, because the useful mixing
pattern for characters is mostly positional (recent chars, word
boundaries at typical offsets), not content-addressed.

## Why this is different

- Not a mixer swap (closed): whole model, no attention anywhere,
  no recurrence, no chunking/router, not an H-Net variant.
- Not 182 (dilated conv): conv mixing is translation-invariant and
  local per layer; token-mixing here is position-specific and
  global in one layer (each position has its own learned weights
  over all past positions, low-rank factorised).
- Not 131/141 (Hyena/SSM): those mix with input-dependent or
  long-conv kernels shared across positions; this mixing is static
  and per-position — the opposite bet. If static positional mixing
  ties content-based mixing, that is a real finding about what
  attention was doing here.
- Known weakness named up front: position-specific weights do not
  extrapolate past trained seq length and waste params on absolute
  position. Screen/proof are fixed seq-256, so the claim is scoped
  to that; length generalisation is explicitly not claimed.

## Architecture sketch

6 Mixer blocks, d=128 screen (params near (e) arm's 875k, exact
count asserted, ±20%): each block = token-mixing MLP across
positions (shared across channels via transpose, hidden = seq/2,
low-rank enough to fit param budget — exact factorisation recorded
at impl), triangular causal mask applied to the mixing weights
(not to activations), residual + LayerNorm; then channel-mixing
MLP (128→512→128) per position, residual + LayerNorm. Learned
position embedding at input only. Tied head. Screen lr 5e-3,
warmup 10, batch 8. Proof: d=256, seq-256, batch 32, 1500 steps;
token-mixing sized for seq-256 only.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only, never bars).
- (b) causal MLP-Mixer primary.
- (c) uniform causal averaging ablation: token-mixing replaced by
  fixed uniform average over past positions, channel MLPs and
  params otherwise matched as close as construction allows
  (param delta recorded). DECISIVE: gap (c)−(b) > 0.2 at seq-256
  two-seed mean — if uniform averaging ties, learned positional
  mixing bought nothing.
- (d) shuffled-position ablation: trained (b) architecture but
  mixing-matrix rows permuted by a fixed random permutation
  (same weight statistics, wrong positions). Gap (d)−(b) > 0.05
  expected if the specific positional pattern is the mechanism
  (205 shuffled-ablation discipline).
- (e) standing matched H-Net control in-screen (875,120 params,
  anchors 6.2737/6.9980, smoke30 13.9129) — sets bars.
Diagnostics: mixing-weight mass by lag (is it local? boundary-
periodic?), bucket profile, per-block token-mixing norm.

## Screen / proof protocol

Protocol v2: batch 8, seq-64 × 800, seq-256 × 200, 409,600
chars/leg, arms a/b/c/d/e × seq64/256 × seeds 0/1 + smokes. Note
token-mixing matrices are seq-length-specific: seq-64 and seq-256
legs are separate builds (recorded; param counts differ by leg,
asserted per leg). Bars from (e) in-screen: bar = mean(e) − 0.5
both lengths (expected ~5.77/~6.50), never hardcoded. PASS = (b)
≤ both bars AND (c)−(b) > 0.2 seq-256. Near-miss (gap > 0.2,
worst miss ≤ 0.15) proof-eligible per Dec 7; gap > 0.2 miss > 0.15
LOCATED FINDING; gap ≤ 0.2 KILLED regardless of bars.

Proof only on PASS/near-miss: d=256, seq-256, batch 32, 1500
steps, WikiText-2, TF32 off, (c) + H-Net control in-proof; PASS =
beats both by ≥ 0.10 vs bar 3.713 reported; close within 0.15 →
second seed, no third; per-arm lr probe first.

Leak gate make-or-break: triangular mask on mixing weights is the
only causality mechanism — swap a future character, earlier
logits must not move at all; leaky variant (mask removed) must
FAIL. Mask asserted on the actual weight matrices at first batch
of every leg, not just in the builder. Gate failure voids run.

## Pre-train stability review (Dec 11 rule)

- Lr vs horizon: no recurrence, no softmax — main risk is mixing
  matrix spectral growth over 6 blocks (residual stream blow-up).
  Init token-mixing near identity/local-average so early model ≈
  channel-MLP on smoothed input; log mixing spectral norm proxy
  (max row norm) per block. Proof lr probe exact schedule shape,
  2.5e-3/5e-3 past 500 steps, val + train loss, (b)/(c) separate.
  16k unproven: probe past 2000 on 16k schedule before long run.
- State blow-up: none (no state); activation blow-up via stacked
  mixing is the path, LayerNorm + residual + clip 1.0 are the
  mitigations, clip fraction logged.
- Fail-fast: non-finite guard; grad probe (token-mixing and
  channel paths both receive gradient; masked weights receive
  exactly zero gradient — assert, since a mask leak in backward
  is the subtle failure); mask asserts above.

## Kill criteria (pre-registered)

- Leak gate failure unfixable without redesign → stop, no numbers.
- (c)−(b) ≤ 0.2 seq-256 → KILLED, learned positional mixing adds
  nothing over uniform averaging; MLP-Mixer axis closed.
- Gap > 0.2, worst bar miss > 0.15 → LOCATED FINDING, no proof.
- (d) ties (b) within 0.05 while (c) gap passes → mixing capacity
  matters, specific positions don't; smaller claim recorded.
- Proof fails both-controls-by-0.10 two-seed → KILLED.
  Divergence at both probe lrs → stop and report.

## Result (fill in only after running it)
