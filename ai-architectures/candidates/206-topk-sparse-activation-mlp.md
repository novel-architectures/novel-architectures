# Candidate 206 — Top-k sparse-activation MLP: wide but mostly silent feed-forward layers

> Design batch 205–207, Dec 13, 2026. Design only — nothing launched,
> 204 seed 1 undisturbed, no GPU/AWS work. Screen-scale H-Net variants
> have converged (201b empty), so this is a different shape: a flat
> transformer whose feed-forward layers are much wider than dense but
> only a small top-k slice of neurons fires per character.

## Hypothesis (one line)

Dense MLPs force every character context through the same neurons, so
unrelated contexts interfere in superposition; a much wider MLP where
only the top-k most-activated neurons fire per position gives contexts
nearly disjoint subnetworks — capacity without interference — and
beats a param-matched dense transformer at the same active compute.

## Why this is different

The run has closed MoE (138: experts specialise and still lose —
capacity is not the screen-scale bottleneck) and routing generally
(151). This is not MoE and has no router:

- One MLP matrix per layer, not a set of expert networks. There is no
  learned routing decision, no capacity factor, no token dropping, no
  load-balancing across experts. Selection is by activation magnitude
  inside a single layer — the neurons that fire are the ones the
  input itself drives hardest.
- The claim is not "more capacity" (138 killed that). The claim is
  *less interference at the same parameter count*: params are spent
  on width that stays silent for most inputs, so two different
  contexts update mostly disjoint weights. 138's experts were whole
  sub-networks chosen by a router; here sparsity is at neuron level,
  chosen by the activation, in every layer.
- It is not ACT/halting (137, closed), not a mixer swap (131/167,
  closed), not hyper-connections (146/152/157, closed). Attention is
  plain causal attention, unchanged. The only change from the flat
  control is what the MLP does with its width.

Honest counter-evidence, named first: 138 says capacity was not the
bottleneck at screen scale, and 161 says depth beats width at matched
params. This design spends params on width and gives up depth to pay
for it (see sizes), so both lessons predict it loses. The reason to
run it anyway: neither lesson tested width-with-sparsity. 161's wide
arm was dense-wide — every neuron firing for every input, maximum
interference. If interference is the real cost of width, sparse-wide
is the arm that separates the two explanations, and the wide-dense
ablation below measures exactly that. This is also the shape with
the clearest scaling story if it wins: width is nearly free at
inference when only k neurons fire (with a gather implementation),
so a win here compounds with scale in a way H-Net tweaks do not.

## Architecture sketch (implementable in the existing trainer style)

Flat pre-norm transformer, plain causal attention, RoPE or learned
positions exactly as the control arm uses — the control and candidate
must differ only in the MLP. New flag in the flat-model trainer path
(`prototypes/torch_lab/models.py` SequenceModel family), no H-Net
code touched.

- Dense control MLP: width 4d, GELU.
- Sparse MLP: width 8d, pre-activations computed for all neurons,
  keep top-k by magnitude per position, zero the rest, then GELU on
  the survivors (selection before nonlinearity, so k is exact).
  k = d/2, i.e. 1/16 of neurons fire; active MLP compute per
  position is below the dense control's, params are above it — depth
  is reduced to param-match (below).
- Small usage-entropy regulariser (coefficient 1e-3) on the empirical
  firing distribution to fight dead neurons; dead fraction reported
  every run. No periodic reinit (breaks resume exactness).
- Naive implementation computes all pre-activations (no FLOP saving
  claimed at this scale); the claim is about quality per parameter,
  and s/step is reported against the 2.5× screen cost bound.

Sizes. Screen (d=64): control 8 layers, MLP 256. Sparse: 5 layers,
MLP 512, k=32. Per-layer params: control ≈ attn 16k + MLP 33k;
sparse ≈ attn 16k + MLP 66k; totals ≈ 395k vs ≈ 410k before
embeddings — inside ±20%, exact counts asserted in the launch spec.
Proof (d=128): control 8 layers, MLP 512; sparse 5 layers, MLP
1024, k=64; totals ≈ 1.57M vs ≈ 1.64M before embeddings, same
accounting rule (param delta over +20% defers the verdict).

## Ablation that proves the mechanism

1. **Wide-dense ablation (the decisive one):** identical 5-layer
   width-8d network, top-k removed, every neuron fires. Same params,
   more active compute. If sparse does not beat wide-dense, sparsity
   buys nothing and width was the whole story — kill. Gap must
   exceed 0.2 ppl at screen scale to call the mechanism engaged
   (128 lesson).
2. **Random-k ablation:** same k, mask chosen uniformly at random per
   position instead of by magnitude. If random-k ties top-k, the
   selection is not doing the work — kill.
3. **k sweep as diagnostic only** (k = d/4, d, 2d on the screen
   winner): the hypothesis predicts an interior optimum; monotone
   improvement toward dense falsifies it.
4. Diagnostics: dead-neuron fraction per layer (kill threshold
   below), mean pairwise overlap of firing sets between positions
   (the interference claim, measured directly — overlap should be
   far below the dense arm's trivial 1.0 and below random-k's
   chance level for similar contexts), firing-set overlap for
   same-character vs different-character contexts.

## Screen / proof protocol

Screen (protocol v2, tokens-matched): batch 8, seq-64 × 800 steps,
seq-256 × 200 steps, 409,600 chars/leg, control re-measured
in-screen. Arms: (a) dense 8-layer control, (b) sparse 5-layer,
(c) wide-dense 5-layer ablation, (d) random-k ablation. Screen PASS
= standing bars (seq-256 ≤ 6.46; seq-64 ≤ re-measured (a) mean −
0.5) AND (b) beats (c) by > 0.2. Beating the bar while tying (c) is
a width finding, not this candidate passing — recorded as such.

Unlike 205, this shape is screen-shaped (its mechanism acts at every
step, no long-horizon emergence story), so the screen is a real
gate: no screen PASS, no proof. Thomas's Dec 7 proof-scale rule is
not invoked here; invoking it for everything would make it mean
nothing.

Proof (only on screen PASS): d=128 sizes above, seq-256, batch 32,
1500 steps, WikiText-2, TF32 off, dense control arm in the same
proof. PASS = beats matched control by ≥ 0.10 val ppl, reported
against the H-Net 1500-step bar 3.713. Close call within 0.15 gets
a second seed; no third seed. Leak gate: future-character swap must
not move earlier logits (top-k is per-position, so causality is
structural; gate runs anyway).

## Pre-train stability review (Dec 11 rule)

- **Lr vs horizon:** top-k masking makes gradients sparse — each
  neuron trains only on positions where it fires, so effective
  per-neuron step count is ~k/width of the dense arm's. That argues
  for a *higher* lr than dense, but higher lr also churns which
  neurons win the top-k, which can destabilise selection early.
  Lr probe on the exact proof schedule shape, legs 2.5e-3 / 5e-3 /
  1e-2 stopped past 500 steps of the 1500 schedule, picked on val
  AND train loss (202 lesson: short probes pick too hot; the probe
  must use the real schedule shape and read train loss too). The
  dense control arm gets its own probe — same lr for both would be
  the unfair-fixed-lr failure (Nov 26 rule).
- **State blow-up:** no recurrence, so no state path. The blow-up
  path is activation magnitude: top-k by magnitude selects the
  largest pre-activations, a positive-feedback loop that can grow
  winner weights without bound. Mitigation: pre-norm (already in
  the design), GELU after selection, log max |pre-activation| per
  layer in diagnostics; alarm if it grows monotone across the probe.
- **Grad clip:** 1.0 trainer-side; log pre-clip norm and clip-fire
  rate per arm.
- **Fail-fast guards:** non-finite loss guard; dead-fraction check
  at step 100 of every leg — if > 50% of neurons have never fired,
  stop the leg and record it as a mechanism failure, not a number
  (137 lesson: a unit that never switches on must be caught in the
  first run, not after the batch). Grad probe on first run: confirm
  gradient reaches non-firing neurons only via the regulariser and
  firing neurons at full magnitude (128 dead-component lesson).
- **Unproven-horizon risk:** dead fraction can creep up over long
  training as winners entrench. Any 16k scale-up probes past step
  2000 on the 16k schedule and re-checks dead fraction there before
  committing (204 precedent).

## Kill criteria (pre-registered)

- Screen: (b) fails either bar, or (b)−(c) gap ≤ 0.2, or random-k
  ties top-k within 0.05 → KILLED, sparse-activation axis closed at
  this scale, no proof.
- Dead fraction > 50% in any layer at screen end despite the
  regulariser → KILLED as implemented; do not rescue with reinit
  tricks in the same candidate.
- Proof: fails to beat matched dense control by 0.10 on the
  two-seed mean (second seed only if close) → KILLED; the
  interference hypothesis is recorded as measured-and-wrong at
  proof scale, with overlap diagnostics attached.
- Divergence at all probe lrs → stop and report, no invented lr.

## Result (fill in only after running it)
