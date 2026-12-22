# Candidate 211 — RWKV/WKV LM: linear attention with token-shift, whole model

> Design batch 210–211, Dec 14, 2026, after 209 KILLED. Design
> only — nothing launched, 204 seed 1 undisturbed. Second shape
> picked off the 205–209 lessons: it must train in a 200-step
> seq-256 leg, so it needs strong local bias from step 0 — WKV's
> token-shift (each position mixes in the previous token before
> q/k/v) is exactly that, and the decay-weighted linear-attention
> state gives long range without softmax routing.

## Hypothesis (one line)

A whole-model RWKV-style stack (token-shift + per-channel learned
decay WKV linear attention + channel-mix FFN, no softmax
attention, no chunking/router) matches or beats the H-Net
control at screen scale, because decay-weighted content addressing
plus a hard local shift is the right inductive bias for char LM
and trains fast where static mixing (209) and permutation
objectives (207) never engaged.

## Why this is different

- Not 143/145/149 (xLSTM/HGRN2/GatedDeltaNet): those were mixer
  swaps inside or beside H-Net. This is the whole model, no
  H-Net anywhere, and WKV's bonus/decay form + token-shift has
  not been run in this programme (grep-verified Dec 14).
- Not 131/141 (Hyena/SSM hybrid): no long-conv kernel, no SWA
  hybrid; the state is a decayed key-value accumulator read by
  receptance, closer to linear attention than to SSM convolution.
- Not 205 (MPS automaton): state update is input-dependent
  through k/v and the read is content-addressed (r·k), not a
  fixed-coefficient linear recurrence; 205's shuffled ablation
  failure mode is explicitly re-tested here via (d).
- Not 208 (QRNN): pooling there was a per-channel scalar forget
  on a conv output; here the state stores keyed values, so
  content can be retrieved, not just averaged forward.

## Architecture sketch

6 RWKV blocks, d=128 screen (params near (e) 875,120, exact
count asserted, ±20%): each block = time-mix (token-shift mix
mu_r/mu_k/mu_v per channel, r/k/v projections, WKV with learned
per-channel decay w and current-token bonus u, output projection,
residual + pre-LayerNorm) then channel-mix (token-shift, squared-
ReLU FFN 128→512→128 with receptance gate, residual + pre-LN).
Learned position embedding at input only (or none — record at
impl). Tied head. Screen lr 5e-3, warmup 10, batch 8.
Proof: d=256, seq-256, batch 32, 1500 steps. WKV computed in
parallel form at screen scale (seq ≤ 256, log-space stable
formulation asserted against recurrent form on a probe batch).

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only, never bars).
- (b) RWKV/WKV primary.
- (c) uniform-decay ablation: per-channel learned decay replaced
  by a single fixed decay (recorded value, e.g. the init mean)
  shared by all channels, params otherwise matched (delta
  recorded). DECISIVE: gap (c)−(b) > 0.2 at seq-256 two-seed
  mean — if one fixed timescale ties, learned multi-timescale
  decay bought nothing.
- (d) shuffled-decay ablation: learned decay vector permuted
  across channels by a fixed permutation in forward (same decay
  statistics, wrong channels; 205 shuffled discipline). Gap
  (d)−(b) > 0.05 expected if channel-timescale assignment is
  the mechanism.
- (e) standing matched H-Net control in-screen (875,120 params,
  anchors 6.2737/6.9980, smoke30 13.9129) — sets bars.
Diagnostics: learned decay half-life distribution per block,
token-shift mix values, bucket profile, state-norm growth.

## Screen / proof protocol

Protocol v2: batch 8, seq-64 × 800, seq-256 × 200, 409,600
chars/leg, arms a/b/c/d/e × seq64/256 × seeds 0/1 + smokes.
Bars from (e) in-screen: bar = mean(e) − 0.5 both lengths
(expected ~5.77/~6.50), never hardcoded. PASS = (b) ≤ both bars
AND (c)−(b) > 0.2 seq-256. Near-miss (gap > 0.2, worst miss
≤ 0.15) proof-eligible per Dec 7; gap > 0.2 miss > 0.15 LOCATED
FINDING; gap ≤ 0.2 KILLED regardless of bars.

Proof only on PASS/near-miss: d=256, seq-256, batch 32, 1500
steps, WikiText-2, TF32 off, (c) + H-Net control in-proof; PASS =
beats both by ≥ 0.10 vs bar 3.713 reported; close within 0.15 →
second seed, no third; per-arm lr probe first. No GPU launch
while 204 owns Thomas Kaggle.

Leak gate make-or-break: WKV parallel form + token-shift are the
causality mechanisms — swap a future character, earlier logits
must not move at all; leaky variant (decay mask removed /
bidirectional WKV) must FAIL. Parallel-vs-recurrent equivalence
asserted on probe batch. Gate failure voids run.

## Pre-train stability review (Dec 11 rule)

- Lr vs horizon: WKV denominator/state can blow up if decays go
  to ~1 with large k (204 sustained-peak lesson applies to any
  stateful form). Init decays to a spread of half-lives
  (~2–128 chars by channel, recorded), clamp decay parameter
  range in forward (recorded bounds), log state norm + max
  decay per block, fail-fast non-finite guard. Proof lr probe
  exact schedule shape, 2.5e-3/5e-3 past 500 steps, (b)/(c)
  separate. 16k unproven: probe past 2000 on 16k schedule
  before any long run (state accumulation is the risk).
- State blow-up: decay clamp + pre-norm + residual + clip 1.0,
  clip fraction logged.
- Fail-fast: grad probe (r/k/v, decay, bonus, token-shift paths
  all receive gradient; decay grad nonzero is the
  mechanism-engaged check).

## Kill criteria (pre-registered)

- Leak gate failure unfixable without redesign → stop, no numbers.
- (c)−(b) ≤ 0.2 seq-256 → KILLED, learned decay adds nothing over
  fixed timescale; RWKV/WKV axis closed at this scale.
- Gap > 0.2, worst bar miss > 0.15 → LOCATED FINDING, no proof.
- (d) ties (b) within 0.05 while (c) gap passes → decay spread
  matters, channel assignment doesn't; smaller claim recorded.
- Proof fails both-controls-by-0.10 two-seed → KILLED.
  Divergence at both probe lrs → stop and report.

## Pre-leg implementation record (Dec 14, 2026 ~01:14 EST, before any screen leg)

Implemented per spec with one recorded correction: spec sketch
6 blocks x channel-FFN 512 = 1,441,920 params (+65% vs (e)
875,120, outside its own +-20% band) -> 5 blocks, d=128,
channel-FFN 256, params b/c/d all 897,280 (+2.5% vs (e)).
Token-shift mu_r/mu_k/mu_v (time) + mu_r/mu_k (channel),
mu=sigmoid(mu_raw) init 0.5, shift zero-padded at t=0. WKV:
wkv_t = [sum_{i<t} exp(k_i-(t-i)w)v_i + exp(u+k_t)v_t] /
[sum_{i<t} exp(k_i-(t-i)w) + exp(u+k_t)], chunkwise-parallel
(chunk 32, scaled cumulative-sum intra-chunk + log-scaled state
carry, exact) with recurrent form asserted equal in leak gate.
Decay w = 0.001+0.7*sigmoid(w_raw) in (0.001,0.701), half-life
(~1,~693); init half-lives log-spaced 2..128 per channel,
permuted per block. Bonus u init 0. No positional embedding
(spec allowed none; shift+decay carry position). Tied head,
pre-LN, squared-ReLU channel FFN with receptance gate.
(c) uniform decay: single fixed w=ln2/16=0.04332 (half-life 16,
geometric-mean/median of init spread) all channels/blocks;
decay params present but unused (640 dead), params identical.
(d) shuffled decay: fixed per-block channel permutation in
forward, init bit-identical to (b); note channels can adapt to
the permutation during training, so a (d) tie is a live
possibility and reads as the spec's smaller claim, not a bug.
(a) dense 490,176 reference only. (e) H-Net 875,120 in-screen.

Bars (pre-registered, not movable): bar = mean(e)-0.5 both
lengths (expected ~5.7737/~6.4980 from anchors 6.2737/6.9980,
computed in-screen, never hardcoded). PASS = (b) <= both bars
AND decisive gap (c)-(b) > 0.2 at seq256 two-seed mean.
Near-miss: gap > 0.2 and worst bar miss <= 0.15 -> proof-
eligible (Dec 7). Gap > 0.2, worst miss > 0.15 -> LOCATED
FINDING, no proof. Gap <= 0.2 -> KILLED regardless of bars,
RWKV/WKV axis closed at this scale. (d) tie within 0.05 while
gap passes -> decay spread matters, channel assignment does
not (smaller claim). Protocol v2: batch 8, seq64x800 /
seq256x200, 409,600 chars/leg, arms a/b/c/d/e x seq64/256 x
seeds 0/1 + 3 smokes = 23 files, lr 5e-3 warmup 10.

Stability review (Dec 11 rule, before launch): lr 5e-3 cosine
to 0.1x over the leg horizon (800/200 steps) is the standing
screen schedule every recent candidate used; proof lr probe
(2.5e-3/5e-3 exact schedule shape past 500 steps, (b)/(c)
separate) owed before any GPU proof, 16k probe past 2000 owed
before any long run — state accumulation at sustained peak lr
is the 204 failure mode and is unproven here. State blow-up
paths: decay hard-bounded w<=0.701 (no w->0 runaway state;
min half-life ~1) and w>=0.001 (max half-life ~693, state
cannot integrate unboundedly); WKV denominator is a sum of
positive exponentials, computed with deterministic per-channel chunk scaling +
log-scaled state carry (a data-dependent chunk-max scale was
rejected: it leaks ~1e-7 through float rounding in the
future-swap gate), so exp(k) overflow needs k>~88, far outside
any trained range here and caught by fail-fast if reached; wkv output is a convex-ish weighted average of v, so
its norm is bounded by max |v| regardless of state size.
Pre-norm + residual, grad clip 1.0 with clip fraction logged,
fail-fast non-finite loss, first-batch assert half-lives in
[1,700] and wkv norms finite, decay/mu/wkv-norm diagnostics
per block in every result JSON. Grad probe must show decay
grad nonzero every block for (b)/(d) and exactly zero for (c)
before launch; leak gate future-swap diff 0.0 b/c/d both seq,
bidirectional leaky control must FAIL, parallel=recurrent
asserted. Smokes: (a) 26.0342 and (e) 13.9129 must reproduce
exact; (b) smoke recorded, not tuned on.

## Result (fill in only after running it)
