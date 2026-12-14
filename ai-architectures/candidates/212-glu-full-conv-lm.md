# Candidate 212 — GLU-gated FULL causal conv LM (208-shape revival)

> Design batch 212–213, Dec 14, 2026, after 211 LOCATED FINDING
> (gap +0.6872, bars missed by 3.24 — learned decay is real,
> the RWKV whole model is far too weak at screen scale).
> Design only — nothing launched, 204 seed 1 undisturbed.
> 210's lesson said any gated-conv revival must start from the
> 208 full-conv shape, not depthwise-separable: 208(c) conv-only
> was 6.0173/6.5175, the strongest non-H-Net arm of 205–211,
> while 210's separable stack was 7.4299/9.3450.

## Hypothesis (one line)

A GLU-gated stack of FULL (dense channel-mixing) dilated causal
convolutions at the 208 width/depth beats the 208(c) conv-only
arm and approaches the H-Net bars, because dense conv was the
only mixer that trained at screen scale in 205–211 and gating
alignment was real in 210 ((d)−(b) +0.3829) even though the
separable construction wasted it.

## Why this is different

- Not 210 (gated separable conv, KILLED): no depthwise conv, no
  thin MLP; every conv mixes all channels, 208(c) construction.
- Not 208 (QRNN): no recurrent pooling (that was the drag,
  gap −0.7451); gate is a GLU product, not f-pooling.
- Not 182 (dilated conv trunk): GLU gating + dilation schedule
  to RF>64 + (e)-arm bars; 182 had no gate and old protocol.

## Architecture sketch

6 blocks, d=168 (params ~875k near (e) 875,120, exact count
asserted ±20%): pre-LN, full causal conv k2 dilations
1,2,4,8,16,32 (RF 64) producing 2d, split value/gate,
out = value * sigmoid(gate), residual. No MLP (208 shape),
no positional embedding, tied head. Gate bias init +1.
Screen lr 5e-3, warmup 10, batch 8. Proof: d=256, seq-256,
batch 32, 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) GLU full-conv primary.
- (c) plain full-conv decisive: gate removed, conv widened +
  GELU + projection back, params matched (delta recorded).
  DECISIVE gap (c)−(b) > 0.2 seq-256.
- (d) gate lag-16 shift (210 discipline): same gate statistics,
  wrong positions; gap > 0.05 expected if alignment matters.
- (e) standing H-Net control in-screen — sets bars mean(e)−0.5.
Diagnostics: gate mean/saturation per block, bucket profile.

## Screen / proof protocol

Protocol v2: batch 8, seq64×800 / seq256×200, arms a/b/c/d/e ×
seq64/256 × seeds 0/1 + smokes = 23 files. PASS = (b) ≤ both
bars AND (c)−(b) > 0.2 seq-256. Near-miss gap>0.2 worst miss
≤0.15 proof-eligible; gap>0.2 miss>0.15 LOCATED; gap≤0.2
KILLED. Proof only on PASS/near-miss, lr probe first, no GPU
while 204 owns Thomas Kaggle. Leak gate: causal padding
future-swap diff 0.0 b/c/d both seq; centered leaky must FAIL.

## Pre-train stability review (Dec 11 rule)

No state/recurrence; gate saturation is the risk (log mean/
saturation per block); pre-norm + residual + clip 1.0,
fail-fast non-finite, grad probe gate grad nonzero every
block. Proof lr probe exact schedule shape before any proof;
16k unproven until probed past 2000 on that schedule.

## Kill criteria (pre-registered)

- (c)−(b) ≤ 0.2 seq-256 → KILLED, gating adds nothing on the
  full-conv shape; gated-conv axis closed for good.
- Gap > 0.2, worst miss > 0.15 → LOCATED FINDING, no proof.
- Leak gate failure unfixable → stop, no numbers.

## Pre-leg implementation record (Dec 14, 2026 ~01:57 EST, before any screen leg)

Exact build per spec, no correction needed: 6 blocks, d=168,
pre-LN, FULL (dense channel-mixing) causal conv kernel 2,
dilations 1,2,4,8,16,32 (receptive field 64), conv produces
2d=336 channels split value/gate, out = value * sigmoid(gate),
residual. No MLP (208 shape), no positional embedding, tied
head, vocab 1153. Gate-half conv bias init +1, value-half bias
0. Params (b)/(d) 875,448 (+328, +0.04% vs (e) 875,120).
(d) gate lag-16: gate source g[t-16], g[0] for t<16 (210
discipline; causal, same gate statistics, wrong positions);
construction/init bit-identical to (b) per seed.
(c) plain full-conv DECISIVE: gate removed, conv widened to
w=224 (d->224 kernel 2, same dilations), GELU, 1x1 projection
224->d back, residual, pre-LN, no MLP; params 875,784
(+336 vs (b), +0.04% — plain arm gets slightly MORE params,
conservative; +664 vs (e)). (c) shapes differ from (b) so init
cannot be bit-identical; same seed/data/lr/schedule.
(a) plain flat control 490,176 reference only. (e) standing
H-Net control 875,120 in-screen sets the bars.

Bars (pre-registered, not movable after results): bar =
mean(e)-0.5 at BOTH seq lengths, computed in-screen, never
hardcoded (expected 5.7737/6.4980 from (e) anchors
6.2737/6.9980). PASS = (b) <= both bars AND decisive gap
(c)-(b) > 0.2 at seq256 two-seed mean. Near-miss: gap > 0.2
and worst bar miss <= 0.15 -> proof-eligible. Gap > 0.2,
worst miss > 0.15 -> LOCATED FINDING, no proof. Gap <= 0.2
-> KILLED regardless of bars, gated-conv axis closed for
good. (d)-(b) > 0.05 expected if gate alignment matters
(diagnostic, not a verdict branch). Protocol v2: batch 8,
seq64x800 / seq256x200, 409,600 chars/leg, arms a/b/c/d/e x
seq64/256 x seeds 0/1 + 3 smokes = 23 files, lr 5e-3
warmup 10, cosine to 0.1x, AdamW wd 0.01, clip 1.0.

Stability review (Dec 11 rule, before launch): no
state/recurrence, so no state blow-up path; named risk is
gate saturation (sigmoid pinned kills value gradient) —
gate mean + saturation fraction per block logged in every
result JSON, gate bias +1 keeps gates mostly open at init
(approx plain conv, the known-good 208(c) start). Lr 5e-3 is
the standing screen schedule (warmup 10, cosine decay over
the 800/200-step horizon — not sustained peak); proof lr
probe on exact schedule shape owed before any GPU proof,
16k unproven until probed past 2000 on that schedule.
Pre-norm + residual, grad clip 1.0 with clip fraction
logged, fail-fast non-finite loss, first-batch assert gate
mean finite in (0,1). Grad probe must show gate-slice grad
nonzero every block before launch; leak gate causal-padding
future-swap diff exactly 0.0 for b/c/d at both seq lengths,
centered-conv leaky control must FAIL. Smokes: (a) 26.0342
and (e) 13.9129 must reproduce exact; (b) smoke recorded,
not tuned on. No GPU while 204 owns Thomas Kaggle; proof
only on PASS/near-miss, lr probe first, second seed if close.


## Result (fill in only after running it)
