# Candidate 208 — Quasi-RNN: parallel conv gates + minimal recurrent pooling

> Design batch 208–209, Dec 13, 2026. Design only — nothing launched,
> 204 seed 1 undisturbed. 205/206/207 all auto-killed because the
> build could not train inside a 200-step seq-256 leg; this shape is
> picked specifically for fast screen-scale training: strong local
> conv bias plus a real recurrent state, no attention, no chunking.

## Hypothesis (one line)

A QRNN (Bradbury et al.) — causal convolutions compute all gates in
parallel, then a cheap elementwise recurrent pooling carries state
across positions — learns char structure as fast as the H-Net
control at screen scale because locality and state are both present
from step 0, without attention, routing, or hierarchy.

## Why this is different

- Not 182 (dilated conv trunk, killed): 182 had no state at all —
  context only through conv receptive field. Here the f-pooling
  recurrence `h_t = f_t * h_{t-1} + (1-f_t) * z_t` is an unbounded
  state; the conv-only ablation below is exactly the 182-like arm,
  so the screen measures what the state adds.
- Not a mixer swap (closed in every position): this is the whole
  model, not a component inside H-Net or a transformer trunk.
- Not 205 (linear automaton): gates are input-dependent sigmoid
  forget/input from convs over learned features, with nonlinear
  candidate z — 205's failure was linear recurrence underfitting;
  QRNN pooling is the nonlinear gated version with a deep stack.
- Char-level QRNNs were historically strong (char PTB) precisely
  because conv gates capture local morphology in parallel.

Honest counter: elementwise pooling has no content-based addressing
— long-range recall is weak (MQAR would likely fail). The claim is
WikiText val at screen/proof scale, where the run's bucket
diagnostics say most value is local (~100-char horizon, 172).

## Architecture sketch

Stack of 6 QRNN layers, d=128 at screen (tune width so params land
near the (e) arm's 875k, exact count asserted, ±20% rule), kernel
width 2 causal conv per layer producing z (tanh), f (sigmoid forget),
o (sigmoid output gate); f-pooling recurrence per layer; residual
connections between layers; tied embedding/head, vocab as standing
char set. Screen lr 5e-3 all arms (standing), warmup 10, batch 8.
Proof: d=256, 6 layers, seq-256, batch 32, 1500 steps.

## Ablation that proves the mechanism

Arms (all same construction/init per seed where applicable):
- (a) plain flat control d64 8L MLP256 (490,176; expected
  ~13.26/~23.27 — reference only, never sets bars).
- (b) QRNN primary.
- (c) conv-only ablation: pooling removed (h_t = z_t, f forced
  irrelevant), identical convs/params. DECISIVE: gap (c)-(b) must
  exceed 0.2 ppl at seq-256 two-seed mean — if conv alone ties,
  the recurrent state bought nothing and 182's closure stands.
- (d) f clamped constant (learned scalar per channel, not
  input-dependent): tests whether input-dependent forgetting is
  the mechanism vs a fixed decay (205's shuffled-alpha lesson in
  gated form). Gap (d)-(b) > 0.05 expected if gating matters.
- (e) standing matched H-Net control in-screen
  (`train_hnet_charlm.py --stages 2 --d 64`, 875,120 params,
  anchors 6.2737/6.9980, smoke30 13.9129 asserted) — sets bars.
Diagnostics: mean f per layer (effective horizon 1/(1-f)), bucket
profile, grad norm through pooling vs conv path.

## Screen / proof protocol

Protocol v2 tokens-matched: batch 8, seq-64 × 800 steps, seq-256 ×
200 steps, 409,600 chars/leg, arms a/b/c/d/e × seq64/256 × seeds
0/1 + smokes. Bars from (e) in-screen, never hardcoded:
seq-256 bar = mean(e) seq256 − 0.5 (expected ~6.50), seq-64 bar =
mean(e) seq64 − 0.5 (expected ~5.77). PASS = (b) ≤ both bars AND
(c)−(b) > 0.2 at seq-256. Dec 7 near-miss: gap > 0.2 but worst bar
miss ≤ 0.15 = proof-eligible (recorded, driver decides); gap > 0.2
but miss > 0.15 = LOCATED FINDING, no proof; gap ≤ 0.2 = KILLED
regardless of bars. Beating (a) alone is not a pass.

Proof (only on PASS/near-miss): d=256 sizes above, seq-256, batch
32, 1500 steps, WikiText-2, TF32 off, (c) ablation and H-Net
control in the same proof; PASS = beats both by ≥ 0.10 val,
reported vs H-Net bar 3.713; close within 0.15 gets second seed,
no third. Per-arm lr probe before any GPU leg (below).

Leak gate before any number is believed: swap a future character,
logits at earlier positions must not move (causal conv padding +
pooling direction are the suspects); leaky variant (centered conv
padding) must FAIL the same check. Any gate failure voids the run.

## Pre-train stability review (Dec 11 rule)

- Lr vs horizon: pooling recurrence gradient scales with product of
  f over time — f near 1 early = long gradient paths, f near 0 =
  no state. Init f bias so initial horizon ~16-64 chars (bias
  +2..+4 on f conv), recorded. Proof lr probe on exact 1500-step
  schedule shape, legs 2.5e-3/5e-3 stopped past 500 steps, picked
  on val AND train loss; (b) and (c) probed separately (fair
  scoring). 16k horizon unproven — probe past step 2000 on the 16k
  schedule before any long run (204 precedent); sustained f→1
  state saturation is the named blow-up path, watched via mean-f
  diagnostic.
- State blow-up: h is convex combination of tanh z, bounded by 1
  in magnitude — no state explosion path by construction. NaN risk
  is conv/optimizer only.
- Grad clip 1.0 trainer-side; log clip fraction per arm.
- Fail-fast: non-finite loss guard; grad probe confirming pooling
  path and f-gate both receive gradient (dead-component lesson);
  assert f in (0,1), h bounded, on first batch of every leg.

## Kill criteria (pre-registered)

- Leak gate failure unfixable without redesign → stop, no numbers.
- Screen (c)−(b) ≤ 0.2 at seq-256 → KILLED, state adds nothing
  over conv; QRNN axis closed, 182 closure extended.
- Gap > 0.2, worst bar miss > 0.15 → LOCATED FINDING, no proof.
- (d) ties (b) within 0.05 while (c) gap passes → mechanism is
  fixed-decay pooling, not gating; recorded as the smaller claim,
  proof only if bars also pass.
- Proof fails to beat both controls by 0.10 two-seed mean →
  KILLED. Divergence at both probe lrs → stop and report.

## Implementation record (Dec 13, 2026 ~22:56 EST, before any screen leg)

No bar correction needed: spec already sets bars from in-screen
(e), mean(e)-0.5 both lengths, PASS=(b)<=both bars AND
(c)-(b)>0.2 seq256, near-miss (gap>0.2, worst miss<=0.15) /
located (gap>0.2, miss>0.15) / kill (gap<=0.2) branches as
written above — not movable after results. Impl choices within
spec, recorded pre-leg: width d=140 (spec sketch d=128, "tune
width so params land near (e) 875k") = 872,340 params (-0.3% vs
(e) 875,120); 6 layers, kernel-2 causal conv, pre-norm +
residual, tied head, no positional embedding; f-conv bias init
graded 2.0/2.3/2.6/2.9/3.2/3.5 by layer (spec +2..+4; measured
init mean f 0.869..0.967, horizons ~7.6..29.9 chars); arms
b/c/d identical construction/init/params per seed ((d)'s
per-channel f scalar exists in all arms; (c) keeps o gate,
h_t=z_t). Local verification: leak gate future-swap PASS 0.0
(b/c/d/a), centered-conv leaky FAILS 0.8202; grad probe PASS
(z/f/o grads nonzero all layers in (b), f-slice exactly 0 in
(c)/(d), f_const grad nonzero in (d), last-position loss grad
at T-20 nonzero (b) 0.142 / exactly 0 (c)); smoke30 seq64
seed0: (a) 26.0342 exact anchor, (b) 24.0882 reproducible
exact on rerun, (c) 16.2670 — pooling trains slower than
conv-only at smoke scale, recorded honestly, f-bias NOT tuned
on smoke val. Dec 11 stability review: lr 5e-3 screen standing
(warmup 10, cosine to 0.1x, horizon 800/200 steps); state
bounded |h|<=1 convex combination, no blow-up path; f in (0,1)
asserted first batch; grad clip 1.0 + clip fraction logged;
fail-fast non-finite guard; proof lr probe (2.5e-3/5e-3, (b)
and (c) separately) owed before any GPU leg, 16k probe past
step 2000 before any long run. Screen: protocol-v2, arms
a/b/c/d/e x seq64(800)/seq256(200) x seeds 0/1 + 3 smokes =
23 files, fire-and-forget AWS CPU Elastic IP 13.185.180.253.

## Result (fill in only after running it)
