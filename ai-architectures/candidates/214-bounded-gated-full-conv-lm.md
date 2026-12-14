# Candidate 214 — Bounded-candidate gated full conv LM (208 revival)

> Design batch 214–215, Dec 14, 2026, after 213 KILLED
> (fixed hierarchy gap +0.0139 seq256; flat conv tied it).
> Design only — nothing launched, 204 seed 1 undisturbed.
> 212's lesson: GLU gating on dense conv is real (+0.36
> seq256) but raw value*sigmoid(gate) with dilation to RF64
> saturates gates and loses seq256 (7.4686 vs 208(c)
> 6.5175). What 208(c) had: tanh-bounded candidate, output
> gate, kernel-2 every layer, no dilation. This is that
> exact bounded form as the whole model, no pooling.

## Hypothesis (one line)

A tanh-bounded, output-gated full-conv stack (208 shape,
no recurrence/pooling) beats plain full conv by >0.2 at
seq256 and approaches the H-Net bars, because bounded
candidates keep gates unsaturated where 212's raw GLU
product saturated.

## Why this is different

- Not 212: candidate tanh-bounded, gate multiplies bounded
  output, k2 dilations all 1 (no RF chasing), 208 width.
- Not 208: no f-pooling recurrence (that was the drag,
  gap -0.7451); pure feedforward gated conv.
- Not 210: full dense conv, no depthwise-separable.

## Architecture sketch

d~140-168 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl): 6-8 blocks pre-LN, FULL causal
conv k2 dil 1 producing candidate+gate halves,
out = tanh(candidate) * sigmoid(gate), residual, no MLP
or thin MLP if params need it (record exact), no pos emb,
tied head. Gate bias +1. Screen lr 5e-3, warmup 10,
batch 8. Proof d=256 seq-256 batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) bounded gated primary.
- (c) plain full-conv decisive: gate removed, widened +
  GELU + proj, params matched. DECISIVE (c)-(b) > 0.2
  seq-256.
- (d) gate lag-16 shift; gap > 0.05 expected if gate
  alignment matters (212: +1.98).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: gate mean/saturation per block (must stay
below 212's 0.50-0.75), candidate saturation, buckets.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding future-swap diff
0.0 b/c/d both seq, centered/future-tap leaky must FAIL.
Proof only on PASS/near-miss, lr probe first, no GPU
while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; gate/candidate saturation is the risk (log both
per block, first-batch assert finite); pre-norm + residual
+ clip 1.0, fail-fast, grad probe gate grad nonzero every
block. Proof/16k lr probes as standing (probe past 2000
on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, bounded gating adds
  nothing over plain conv; gated-conv axis closed for good.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Implementation record (Dec 14, 2026 ~02:55 EST, before any screen leg)

Exact build within spec, recorded pre-leg, bars immovable:
6 blocks, d=168 (spec d~140-168, 6-8 blocks), pre-LN, FULL
causal conv k2 dilation 1 EVERY layer (208 shape, no RF
chasing; receptive field lag 6), conv -> 2d split candidate/
gate, out = tanh(candidate) * sigmoid(gate), residual, no
MLP, no pos emb, tied head, gate-half bias init +1. Params
(b)/(d) 875,448 (+0.04% vs (e) 875,120). (c) plain decisive:
gate removed, conv widened w=224 + GELU + 1x1 proj, same k2
dil1, params 875,784 (+336 vs (b), conservative). (d) gate
lag-16 shift, init bit-identical to (b) (gate path RF lag
22, diagnostic only). (a) flat 490,176 reference. (e) H-Net
in-screen sets bars mean(e)-0.5 both lengths (expected
5.7737/6.4980 from anchors 6.2737/6.9980). PASS = (b) <=
both bars AND decisive (c)-(b) > 0.2 seq256; gap>0.2 worst
miss <=0.15 proof-eligible near-miss; gap>0.2 miss>0.15
LOCATED FINDING no proof; gap<=0.2 KILLED, gated-conv axis
closed for good. (d)-(b) > 0.05 expected if gate alignment
matters (212: +1.98). Diagnostics: gate mean/saturation +
candidate |tanh| mean/saturation per block (gate sat must
stay below 212's 0.50-0.75 to support the bounded claim),
buckets, clip fraction. Leak gate: causal padding asserted,
future-swap diff 0.0 b/c/d both seq, future-tap leaky must
FAIL. Grad probe: gate grad nonzero every block, RF lag6
nonzero / lag7 exactly 0 for (b). Dec 11 stability review:
no state/recurrence, candidate bounded |tanh|<=1, gate in
(0,1), no blow-up path; saturation is the named risk, logged
per block, first-batch finite assert; pre-norm + residual +
clip 1.0 + fail-fast non-finite; screen lr 5e-3 warmup 10
batch 8 standing; proof only PASS/near-miss with per-arm lr
probe first and 16k probe past step 2000 on exact schedule
before any long run; no GPU while 204 owns Thomas Kaggle.
Screen protocol-v2: a/b/c/d/e x seq64(800)/seq256(200) x
seeds 0/1 + 3 smokes = 23 files, AWS CPU Elastic IP
13.185.180.253, ps-check before launch and before stop.

## Result (fill in only after running it)
