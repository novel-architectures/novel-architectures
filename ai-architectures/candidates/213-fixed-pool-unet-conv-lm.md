# Candidate 213 — Fixed-pool U-Net conv LM (hierarchy without a router)

> Design batch 212–213, Dec 14, 2026, after 211 LOCATED FINDING.
> Design only — nothing launched, 204 seed 1 undisturbed.
> H-Net's hierarchy is the standing winner but its learned
> router is one specific mechanism; 205–211 whole models with
> no hierarchy all missed the bars by a lot, and the best of
> them (208c) was pure local conv. This tests whether FIXED
> hierarchy (pool ×4, coarse conv stack, upsample, skip) on top
> of local conv is the missing ingredient, with no routing,
> no attention, no recurrence.

## Hypothesis (one line)

A two-level fixed-pool U-Net conv stack (fine causal conv →
causal pool ×4 → coarse causal conv stack → causal upsample →
skip add → fine conv) matches or beats the H-Net control at
screen scale, because hierarchy + local bias is the winning
combination and a fixed rate avoids router training cost.

## Why this is different

- Not H-Net (103/130/151): no learned chunking/router, fixed
  ×4 pooling, conv at both levels, whole model is conv.
- Not 208/210/212: adds the coarse level + skip; (c) ablation
  is exactly the flat conv stack, so hierarchy is measured.
- Not G211 (tapered width): width constant, length changes.

## Architecture sketch

d=128 screen (params near (e) 875,120, exact asserted ±20%):
2 fine blocks (full causal conv k3 dil 1,2 + MLP), causal
pool ×4 (mean over last ≤4 positions, strictly causal),
4 coarse blocks at seq/4 (full causal conv k3 dil 1,2,4,8,
RF at coarse level covering >256 fine chars), repeat-upsample
×4 (position t reads coarse index floor(t/4) — causal only if
pooling window for that index ends ≤ t; record exact indexing
at impl and leak-gate it), skip add from fine level, 2 fine
blocks, tied head, no positional embedding. Screen lr 5e-3,
warmup 10, batch 8. Proof d=256 seq-256 batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) U-Net primary.
- (c) flat decisive: same blocks all at fine level, no pool/
  upsample/skip, params matched. DECISIVE gap (c)−(b) > 0.2
  seq-256 — if flat ties, fixed hierarchy bought nothing.
- (d) no-skip ablation: hierarchy kept, skip add removed;
  gap > 0.05 expected if fine detail must bypass the pool.
- (e) standing H-Net control in-screen — bars mean(e)−0.5.
Diagnostics: coarse/fine activation norms, bucket profile.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) ≤ both bars AND
(c)−(b) > 0.2 seq-256; near-miss/located/kill branches as
212. Leak gate is make-or-break: pool/upsample indexing is
the causality risk — future-swap diff 0.0 b/c/d both seq,
leaky variant (centered pool) must FAIL. Proof only on
PASS/near-miss, lr probe first, no GPU while 204 owns Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; pool/upsample scale mismatch is the risk (log level
norms, first-batch assert finite + ratio bounded); pre-norm +
residual + clip 1.0, fail-fast, grad probe coarse-level grad
nonzero. Proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)−(b) ≤ 0.2 seq-256 → KILLED, fixed hierarchy adds
  nothing over flat conv at this scale.
- Gap > 0.2, worst miss > 0.15 → LOCATED FINDING, no proof.
- Leak gate failure unfixable → stop, no numbers.

## Result (fill in only after running it)
