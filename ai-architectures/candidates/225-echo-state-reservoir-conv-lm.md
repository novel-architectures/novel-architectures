# Candidate 225 — Fixed echo-state reservoir branch + conv trunk LM

> Design batch 224–225, Dec 14, 2026, during 218 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 219/220/221/222/223/224 queued ahead of this.
> Evidence: learned recurrent state keeps failing at
> screen scale (208 pooling drag, 211 RWKV located-not-
> proof, 132/139/145 state lines closed) while dense
> local conv trains. 225 tests whether long memory needs
> learning at all: a FIXED random reservoir (echo state)
> supplying multi-timescale features to a trained trunk.

## Hypothesis (one line)

A frozen random reservoir (spectral radius <1, leak
rates spread log-uniform) read out by a trained linear
layer mid-stack on a dense k2 conv trunk beats the same
trunk widened to matched params by >0.2 at seq256,
because untrained multi-timescale dynamics give long-
range features learned state cannot find in 200-800 steps.

## Why this is different

- Not RWKV/QRNN/HGRN2: reservoir weights never train;
  no decay learning, no gates, no pooling state update
  in the trained graph (state is a fixed linear filter
  bank over trunk activations).
- Not 217 product-key / 138 MoE: no retrieval, no
  routing, no capacity table; readout is dense linear.
- Not 215 multiscale conv: timescales are exponential
  decays (IIR, unbounded lag), not finite dilated taps.

## Architecture sketch

d~128-144 screen (params near (e) 875,120 counting
readout + trunk, reservoir frozen buffers excluded from
trainable count but recorded, exact asserted at impl):
4-5 dense k2 dil1 conv blocks pre-LN, reservoir branch
after block 2: state s_t = (1-a)*s_{t-1} + a*tanh(W_in h_t
+ W_res s_{t-1}), W_res fixed sparse random scaled to
spectral radius 0.9, per-unit leak a log-uniform
0.01-1, reservoir width ~512; trained readout 512->d,
residual add with learned scalar gate init small; tied
head, no pos emb. Parallel scan or chunked recurrence
recorded at impl (must equal recurrent form, asserted).
Screen lr 5e-3, warmup 10, batch 8. Proof d=256
seq-256 batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) frozen-reservoir primary.
- (c) no-reservoir decisive: branch removed, trunk
  widened to matched trainable params. DECISIVE
  (c)-(b) > 0.2 seq-256.
- (d) shuffled-reservoir: reservoir state units permuted
  in time per sequence (same feature statistics, wrong
  temporal alignment; causal by construction recorded
  at impl — permute within past only or use lag-16
  state); gap > 0.05 expected if aligned dynamics are
  the mechanism.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: readout weight norm by leak-rate bucket
(which timescales get used), state RMS/saturation,
gate scalar, buckets, clip fraction. Readout norm ~0 =
branch ignored, recorded as mechanism failure.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: state update uses h_t and past
state only asserted, future-swap diff 0.0 b/c/d both seq,
leaky control (state seeded from full-sequence mean)
must FAIL. Grad probe: readout + gate grad nonzero,
reservoir grad exactly None/0 (frozen asserted), trunk
grad through branch nonzero. Proof only on PASS/
near-miss, lr probe first, no GPU while 204 owns
Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

Frozen reservoir is contractive by construction
(spectral radius 0.9, tanh bounded, leak <=1) — state
cannot blow up; risk is readout/gate scale at lr 5e-3
swamping the trunk early: gate init small, log state
RMS + readout norm, first-batch assert finite, pre-LN +
residual + clip 1.0, fail-fast. Proof/16k lr probes as
standing (probe past 2000 on exact schedule before any
16k; reservoir width/spectral radius at proof recorded).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, untrained reservoir
  dynamics add nothing over widened conv; fixed-feature
  memory axis closed.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
