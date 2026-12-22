# Candidate 216 — Conv + sliding-window attention (Conformer) LM

> Design batch 216–217, Dec 14, 2026, during 214 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 215 queued ahead of this.
> 205-213 lesson: dense local conv trains at screen scale;
> full attention flat arm is a seq256 seed lottery (~23).
> This interleaves the champion local conv with LOCAL
> attention only (window 16) — content addressing inside
> the horizon buckets say matters, no global attention.

## Hypothesis (one line)

Alternating dense k2 causal conv blocks and causal
sliding-window (w=16) attention blocks beats conv-only
matched shape by >0.2 at seq256 and approaches the H-Net
bars, because local content-based addressing adds what
fixed conv taps cannot, without full-attention's screen-
scale optimisation failure.

## Why this is different

- Not 141: SWA there rode on an SSM trunk and hurt vs
  SSM-only; here SWA alternates with the proven dense
  conv shape as whole model, no SSM/recurrence.
- Not flat transformer (a): attention is window-16 local
  only, half the blocks are conv; no global attention.
- Not 212/214 gated conv: no gating; addressing is the
  mechanism under test.

## Architecture sketch

d~128-168 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl): 6 blocks pre-LN alternating
conv/attention (3+3), conv = FULL causal k2 dil1 + GELU +
proj (208/214 plain shape), attention = causal sliding
window 16, 4 heads, RoPE or learned rel bias (record
exact), MLP thin if params need it, residual, no pos emb
outside attention bias, tied head. Screen lr 5e-3,
warmup 10, batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) conv+SWA primary.
- (c) conv-only decisive: attention blocks replaced by
  conv blocks, params matched. DECISIVE (c)-(b) > 0.2
  seq-256.
- (d) strided-window attention: same window size/params,
  keys at stride 8 (lags 0,8,...,120) instead of dense
  local; gap > 0.05 expected if dense locality matters.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: attention entropy + mean attended lag per
attention block (must stay < window, not collapse to
lag-0), buckets.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: conv causal padding + attention
mask (window + causal) asserted, future-swap diff 0.0
b/c/d both seq, unmasked-attention leaky must FAIL. Grad
probe: attention q/k/v grad nonzero every attention block,
RF lag100 nonzero via window stacking / lag300 exactly 0
(record exact RF at impl). Proof only on PASS/near-miss,
lr probe first, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; attention logit blow-up / entropy collapse is
the risk (log entropy + max logit per block, first-batch
assert finite); pre-norm + residual + clip 1.0, fail-fast,
grad probe as above. Proof/16k lr probes as standing
(probe past 2000 on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, local attention adds
  nothing over dense conv; conv+attention hybrid closed
  at screen scale.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
