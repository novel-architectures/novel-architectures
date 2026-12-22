# Candidate 215 — Grouped multi-scale causal conv LM

> Design batch 214–215, Dec 14, 2026, after 213 KILLED
> (fixed pool hierarchy bought +0.0139 seq256 over flat;
> no-skip collapsed to unigram — fine detail is everything,
> coarse level added nothing). Design only — nothing
> launched, 204 seed 1 undisturbed.
> 205-213 lesson: dense local conv trains, everything that
> removes fine detail or dilutes it (pooling, separable,
> mixer, decay state) loses. This keeps full fine detail
> and adds long range sideways: channel groups at different
> dilations in the SAME block, mixed by 1x1 every block.

## Hypothesis (one line)

Grouped causal conv with per-group dilations (1/4/16/64)
plus per-block 1x1 channel mixing beats uniform-dilation
grouped conv by >0.2 at seq256, because multi-scale
receptive fields in parallel give long range without
pooling away fine detail (213's failure mode).

## Why this is different

- Not 213: no pooling/upsample/skip, resolution never drops.
- Not 212/214: grouped conv, dilation varies across
  channels not depth; RF>128 in one block.
- Not 182 dilated trunk: parallel scales + 1x1 mixing,
  (e)-arm bars, decisive uniform ablation.

## Architecture sketch

d=128 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl; grouped conv is cheap so width/
MLP sized to match): 6 blocks pre-LN, channels split 4
groups, group g causal conv k3 dilation 1/4/16/64
(RF lag up to 128 in block 1), concat, 1x1 mix, GELU,
MLP, residual, no pos emb, tied head. Screen lr 5e-3,
warmup 10, batch 8. Proof d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) grouped multi-scale primary.
- (c) uniform decisive: same grouped conv, all groups
  dilation 4 (matched params/compute, RF lag 48 total).
  DECISIVE (c)-(b) > 0.2 seq-256 — if uniform ties,
  parallel scales bought nothing.
- (d) no-mix ablation: 1x1 mixing removed (groups never
  talk until head); gap > 0.05 expected if cross-scale
  mixing matters.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: per-group activation norms (dead-group check:
dil-64 group must carry gradient + norm), bucket profile.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding per group asserted
(left pad 2*dil), future-swap diff 0.0 b/c/d both seq,
centered leaky must FAIL. Grad probe: every group's conv
grad nonzero, RF lag100 nonzero / lag300 exactly 0.
Proof only on PASS/near-miss, lr probe first, no GPU
while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; dead dil-64 group / scale imbalance across
groups is the risk (log per-group norms, first-batch
assert finite + ratio bounded); pre-norm + residual +
clip 1.0, fail-fast. Proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, parallel scales add
  nothing over uniform grouped conv at this scale.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
