# Candidate 210 — Gated causal conv LM: multiplicative local selection, no attention/recurrence

> Design batch 210–211, Dec 14, 2026, after 209 KILLED. Design
> only — nothing launched, 204 seed 1 undisturbed. Picked off the
> 208 lesson: strong local conv bias is what trains in 200-step
> seq-256 legs, and 208's plain conv-only arm (c) 6.0173/6.5175
> beat the H-Net control (e) at both lengths. The open question
> 208 left: does content-dependent gating add anything on top of
> that conv stack, or was QRNN pooling just the wrong gate?

## Hypothesis (one line)

Per-layer GLU-style multiplicative gating on a causal dilated conv
stack (Dauphin gated conv) beats both the plain conv stack and
the H-Net control at screen scale, because char LM's useful
selection is mostly local and content-dependent (which recent
chars matter depends on the chars), and a gate applied at every
layer gives that selection without attention's routing cost or a
recurrent state's optimisation drag (208).

## Why this is different

- Not 182 (dilated conv trunk): that was a conv branch/trunk
  beside an attention model, gate nearly off (0.004–0.084),
  mechanism never engaged. This is the whole model, gate is the
  only selection mechanism, and the decisive ablation removes it.
- Not 208 (QRNN): no recurrent pooling/state; gating is
  feed-forward per position. 208 showed pooling costs more than
  it returns; this tests gating without the state.
- Not 209 (MLP-Mixer): mixing is translation-invariant and local
  per layer (dilations stack to full receptive field), weights
  shared across positions — the opposite bet from per-position
  static mixing, which collapsed at seq-256.
- Not a mixer/FFN swap: no attention anywhere in the model.

## Architecture sketch

8 gated conv blocks, d=128 screen (params near (e) 875,120,
exact count asserted, ±20%): each block = causal depthwise-separable
or full conv kernel 5, dilation cycle 1,2,4,8,1,2,4,8 (receptive
field > 256), split into value/gate halves, out = value * sigmoid
(gate), 1x1 projection back to d, residual + pre-LayerNorm, then
channel MLP 128→384→128 GELU residual. Learned position embedding
at input only (or none — record at impl; conv is translation
invariant, position emb is a recorded choice, not tuned on
results). Tied head. Screen lr 5e-3, warmup 10, batch 8.
Proof: d=256, seq-256, batch 32, 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only, never bars).
- (b) gated causal conv primary.
- (c) plain conv ablation: gate half removed, value path widened
  to match params as close as construction allows (delta
  recorded) — the 208(c) shape. DECISIVE: gap (c)−(b) > 0.2 at
  seq-256 two-seed mean. If plain conv ties, gating bought
  nothing and the finding is just "conv stack", already known.
- (d) gate-shuffled ablation: gate activations permuted across
  positions by a fixed permutation before multiplying (same gate
  statistics, wrong positions; causal — permutation within past
  only, or gate taken from a fixed lag; impl records the causal
  construction and leak gate must PASS). Gap (d)−(b) > 0.05
  expected if content-position alignment is the mechanism.
- (e) standing matched H-Net control in-screen (875,120 params,
  anchors 6.2737/6.9980, smoke30 13.9129) — sets bars.
Diagnostics: gate mean/saturation per block, receptive-field
usage (gradient mass by lag), bucket profile.

## Screen / proof protocol

Protocol v2: batch 8, seq-64 × 800, seq-256 × 200, 409,600
chars/leg, arms a/b/c/d/e × seq64/256 × seeds 0/1 + smokes.
Bars from (e) in-screen: bar = mean(e) − 0.5 both lengths
(expected ~5.77/~6.50), never hardcoded. PASS = (b) ≤ both bars
AND (c)−(b) > 0.2 seq-256. Near-miss (gap > 0.2, worst miss
≤ 0.15) proof-eligible per Dec 7; gap > 0.2 miss > 0.15 LOCATED
FINDING; gap ≤ 0.2 KILLED regardless of bars. Note the bar is
hard here by construction: 208(c) already sits at 6.5175
seq-256, so PASS needs (b) ≤ ~6.50 with a >0.2 gate gap, i.e.
(b) ≲ 6.32 if (c) reproduces — that is the claim being tested,
not a reason to soften bars after the fact.

Proof only on PASS/near-miss: d=256, seq-256, batch 32, 1500
steps, WikiText-2, TF32 off, (c) + H-Net control in-proof; PASS =
beats both by ≥ 0.10 vs bar 3.713 reported; close within 0.15 →
second seed, no third; per-arm lr probe first. No GPU launch
while 204 owns Thomas Kaggle.

Leak gate make-or-break: causal padding on every conv is the only
causality mechanism — swap a future character, earlier logits
must not move at all; leaky variant (centered padding) must
FAIL. Gate failure voids run.

## Pre-train stability review (Dec 11 rule)

- Lr vs horizon: no recurrence/softmax; risk is gate saturation
  (sigmoid pinned 0/1 kills value-path gradient) and stacked-conv
  activation growth. Init gate bias positive (~+1, gates mostly
  open early ≈ plain conv, the known-good 208(c) start), log
  gate saturation fraction per block. Proof lr probe exact
  schedule shape, 2.5e-3/5e-3 past 500 steps, (b)/(c) separate.
  16k unproven: probe past 2000 on 16k schedule before long run.
- State blow-up: none (no state); pre-norm + residual + clip 1.0,
  clip fraction logged.
- Fail-fast: non-finite guard; grad probe (value, gate, channel
  paths all receive gradient; gate grad nonzero is the
  mechanism-engaged check, 182's failure mode).

## Kill criteria (pre-registered)

- Leak gate failure unfixable without redesign → stop, no numbers.
- (c)−(b) ≤ 0.2 seq-256 → KILLED, gating adds nothing over plain
  conv; gated-conv axis closed (plain-conv finding stands from 208).
- Gap > 0.2, worst bar miss > 0.15 → LOCATED FINDING, no proof.
- (d) ties (b) within 0.05 while (c) gap passes → gate capacity
  matters, content alignment doesn't; smaller claim recorded.
- Proof fails both-controls-by-0.10 two-seed → KILLED.
  Divergence at both probe lrs → stop and report.

## Result (fill in only after running it)

## Pre-leg implementation record (Dec 14, 2026 ~00:45 EST, before any screen leg)

Impl: prototypes/torch_lab/gatedconv210.py +
train_gated210_charlm.py + leak_210.py + probe_210_grad.py +
scripts/cpu-screen/run-210-screen.sh. Corrections to sketch,
recorded before results (209 precedent — sketch params/RF did
not satisfy the spec's own constraints):
- Channel MLP 128->160->128, not 384: MLP384 puts the model
  ~+38% over (e) 875,120, outside the spec's +-20% band.
  d=128, 8 blocks, depthwise-separable conv (spec-allowed):
  pre-LN, 1x1 expand 128->256, depthwise causal k5, split
  value/gate 128/128, value*sigmoid(gate), 1x1 proj to 128,
  residual, pre-LN MLP160 GELU residual. No position embedding.
- Dilations 1,2,4,8,16,32,4,8 (RF 301): sketch cycle
  1,2,4,8,1,2,4,8 has RF 121, not >256 as claimed.
- Gate bias +1 placed on the depthwise-conv bias (post-conv);
  on the expand bias it washes out through the dw weight sum
  (local probe caught gate mean ~0.50; fixed, mean 0.726).
- Params: (a) 490,176; (b) gated 890,496 (+1.8% vs (e));
  (c) plain gate-removed value widened h=194 GELU 891,120
  (+624/+0.07% vs (b), plain gets slightly more, conservative);
  (d) gate lag-16 shift 890,496, init bit-identical to (b);
  (e) H-Net 875,120. (d) construction: gate g[t-16], g[0] for
  t<16 — causal, same statistics, wrong positions.
- Bars/branches copied from spec, not movable: bar = mean(e)-0.5
  both lengths (expected ~5.77/~6.50, never hardcoded);
  PASS = (b) <= both bars AND (c)-(b) > 0.2 seq256 two-seed mean;
  gap > 0.2 + worst miss <= 0.15 = proof-eligible near-miss
  (Dec 7); gap > 0.2 + miss > 0.15 = LOCATED FINDING;
  gap <= 0.2 = KILLED regardless of bars, gated-conv axis closed;
  (d) ties (b) within 0.05 while gap passes = capacity-only
  smaller claim. Proof only on PASS/near-miss, lr probe first,
  no GPU launch while 204 owns Thomas Kaggle.
- Stability (Dec 11): no state; gate saturation logged per block
  (init sat 0.0, mean 0.726); pre-norm+residual+clip 1.0, clip
  fraction logged; fail-fast non-finite; proof lr probe owed
  (2.5e-3/5e-3 past 500 steps, (b)/(c) separate; 16k probe past
  2000 before any long run).
- Local verification: leak PASS worst diff 0.000e+00 gated/plain/
  gateshift seq64 AND seq256, centered leaky FAILS 0.6266/0.6003;
  probe PASS (gate grad nonzero every block b/d, value/dw nonzero,
  last-pos grad lag200 2.25e-03, fixed-batch 5-step 7.0817->5.3914);
  smoke30 seq64 seed0 (a) 26.0342 EXACT anchor, (b) 24.7126
  reproduced exact on rerun; (e) anchor 13.9129 asserted on
  instance before legs.

## Result — KILLED Dec 14, 2026 ~01:06 EST

Screen DONE 01:06 EST, collected 23/23, params/steps exact,
finite, smokes a 26.0342 / b 24.7126 / e 13.9129 exact,
(e) anchors 6.2737/6.9980 exact. Bars 5.7737/6.4980.
Two-seed means val ppl: (a) 13.2643/23.2712, (b) gated
7.4299/9.3450, (c) plain 7.4292/9.3850, (d) gate-shift
7.7394/9.7278, (e) 6.2737/6.9980. Decisive gap (c)-(b)
seq256 +0.0400 (needed >0.2), seq64 -0.0006 — KILLED per
pre-registered branch regardless of bars (worst miss +2.8470),
no proof, gated-conv axis closed. (d)-(b) +0.3829 seq256 /
+0.3096 seq64: gate content-alignment is real but worth only
~0.04 over plain conv — gating selects, it just doesn't buy
enough. Gate mean fell 0.726 init to 0.22-0.52 (seq64, sat
0.14-0.52) / 0.47-0.60 (seq256); clip fraction (b) 0.039/0.085.
Honest shape note: this depthwise-separable + MLP160 stack
(7.43/9.35) trains far worse than 208's full-conv k2 d140
stack ((c) 6.0173/6.5175) at matched params — separable conv
is the weak construction at screen scale, and no rescue rerun
is owed (kill branch governs; a full-conv gated variant would
be a new candidate needing its own spec). Instance ps-clean,
stopped ~01:07 EST verified, EIP 13.185.180.253 still
associated (~21 min up, ~$0.24; cumulative ~$102.5/$200 est).
211 left queued. 204 untouched.
