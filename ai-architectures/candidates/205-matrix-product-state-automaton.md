# Candidate 205 — Matrix-product-state automaton: the whole model is one learned state machine

> Design batch 205–207, Dec 13, 2026. Design only — nothing launched,
> 204 seed 1 undisturbed, no GPU/AWS work. Written after 201b came back
> empty: screen-scale H-Net variants have converged, so this batch is
> three genuinely different shapes, none of them an H-Net tweak and
> none on a closed axis. Thomas's Dec 7 rule applies: a big idea may
> test at proof scale even if it does not win small.

## Hypothesis (one line)

A language model does not need layers, attention, or chunking at all:
one fixed-size state vector, updated by a character-dependent matrix
(the matrix-product-state / weighted-automaton form), plus a deep
readout, can match or beat a flat transformer at matched budget
because the state is forced to be a sufficient statistic of the past
instead of a pile of per-position features.

## Why this is different

Every candidate in the 130–204 run kept some version of the same
skeleton: per-position representations, mixed by something (attention,
SSM, convolution, TTT state, HGRN2), in stacked layers, optionally
chunked. The mixer axis closed (131, 167) because swapping the mixer
inside that skeleton stopped mattering. This candidate removes the
skeleton. There are no per-position representations to mix. There is
one state per sequence, it evolves by matrix multiplication, and the
only nonlinearity in the recurrence is renormalisation. Depth lives
only in the readout head.

It is not a closed axis in disguise:

- Not an SSM/HGRN/GDN mixer swap: those are diagonal (or near-diagonal)
  recurrences inside a layered trunk. Here the transition is a full
  matrix, there is no trunk, and the state is the whole model.
- Not fast-weight write / TTT (closed): nothing is written into weights
  by a gradient or delta rule. The transition matrices are ordinary
  learned parameters, selected by the input character.
- Not external memory / retrieval (closed): no table, no lookup of
  past text. The past exists only inside the state vector.
- Not a looped transformer (closed): no block is re-applied; the
  recurrence is over time, not depth.

Prior art, honestly: matrix product states are a known tensor-network
language model form, and weighted automata are old. What has not been
tested in this run is the form at proof scale against our own bars,
with a modern deep readout and multi-head states. The honest prior is
that a purely linear recurrence underfits character text — that is
exactly what the ablation and the screen floor below are for. The
upside if it works is large: inference is O(1) memory and O(D^2) per
character with no KV cache, and the model class scales by bond
dimension, a knob this run has never turned.

## Architecture sketch (implementable in the existing trainer style)

New module `prototypes/torch_lab/mps.py`, new trainer entry modelled on
`train_diffusion106_charlm.py` (the precedent for a non-H-Net shape
using the same data pipeline, `masked_ce`, result JSON, and leak
gates). WikiText-2 char vocab is 1153, so a learned core matrix per
character is too many parameters; the transition is built from a
learned basis instead:

- H heads, each with state `h` of dimension D (bond dimension).
- Each head owns R basis matrices `B_r` (D×D), ordinary parameters.
- Character embedding `e_x` (dim 64) feeds a small MLP producing
  coefficients `alpha_r(x)` per head, softmax-normalised over r.
- Transition: `M_x = sum_r alpha_r(x) * B_r`, then
  `h <- h @ M_x`, then renormalise `h` to unit norm and keep the
  log-norm as one extra scalar feature per head (so magnitude
  information is not thrown away, and the state cannot blow up or
  vanish silently).
- Readout: concat head states + log-norm features → MLP (3 hidden
  layers, GELU, residual) → vocab logits. This is where depth lives.
- No positional encoding: order is entirely in the recurrence. No
  attention, no convolution, no chunking, no router.

Sizes. Screen: H=4, D=64, R=16 (basis params 4·16·64² ≈ 262k),
readout input 260, total ≈ 1.0M params. Proof: H=6, D=96, R=24
(basis ≈ 1.33M), readout input 582, total ≈ 2.5M params — inside
±20% of a param-matched flat control arm run in the same proof
(param delta over +20% defers the verdict, standing rule).

Implementation notes: the scan is a Python loop over seq steps with
batched matvec (batch·H, D) @ (batch·H, D, D); use `torch.compile`
on the step function. Report s/step against the 2.5× screen cost
bound; if the loop busts the bound, that is reported, not hidden,
and chunkwise associative scan is a follow-up, not a silent change.

## Ablation that proves the mechanism

Engagement must be shown, not assumed (128 lesson: engage AND beat
the bar; either alone is a kill).

1. **Uniform-alpha ablation:** `alpha_r = 1/R` for every character —
   the transition no longer depends on the input. If the mechanism
   is real, val must get worse by > 0.2 ppl at screen scale. If it
   ties, the state machine is not reading its input and the
   candidate is dead regardless of the headline number.
2. **Shuffled-alpha ablation:** coefficients permuted across
   characters (same distribution, wrong character). Must also hurt
   by > 0.2. This separates "input-dependent" from "correctly
   input-dependent".
3. **R=1 ablation:** one basis matrix per head. Prices the basis
   expansion itself.
4. Diagnostics every run: state effective rank per head (143 lesson —
   watch for rank collapse toward 1), alpha entropy (is selection
   actually selective, or uniform in disguise), log-norm feature
   range, grad norm of basis matrices on the first run (128
   dead-component lesson: check gradients engage immediately).

## Screen / proof protocol

Screen (protocol v2, tokens-matched): batch 8, seq-64 × 800 steps
and seq-256 × 200 steps, 409,600 chars/leg, control re-measured in
the same screen. Arms: (a) flat transformer control, (b) 205,
(c) uniform-alpha ablation, (d) shuffled-alpha ablation. Bars as
standing: seq-256 ≤ 6.46 and seq-64 ≤ re-measured (a) mean − 0.5
for a screen PASS.

Per Thomas's Dec 7 rule the screen is a floor test here, not a gate:
a linear automaton is exactly the kind of idea that can look weak at
200 steps and come alive with training length (204's own lesson:
length paid where width did not). Pre-registered floor: if (b) is
worse than (a) by more than 1.0 ppl at seq-256, OR either ablation
gap is ≤ 0.2, kill without proof — do not burn proof budget on a
state machine that is not reading its input. If (b) is within 1.0
of (a) and both ablation gaps exceed 0.2, it is proof-eligible even
without a screen PASS.

Proof: d-equivalent size above, seq-256, batch 32, 1500 steps,
WikiText-2, TF32 off, flat param-matched control arm in the same
proof. PASS = beats the matched control by ≥ 0.10 val ppl, reported
against the H-Net 1500-step bar 3.713 as well. Close call (within
0.15 of the decisive gap) gets a second seed before closing; no
third seed. Leak gate before any number is called a result: swap a
future character, logits at earlier positions must not move
(causality is structural here, but the gate runs anyway — standing
rule).

## Pre-train stability review (Dec 11 rule)

- **Lr vs horizon:** the recurrence multiplies a matrix 256 times per
  sequence; gradient through that product is the blow-up/vanish path.
  Lr probe on the exact proof schedule shape (not a shortened
  cosine — 204 lesson), legs 1e-3 / 2.5e-3, stopped past the risk
  point (≥ 500 steps of the 1500 schedule), picked on val AND train
  loss together. Do not start at 5e-3: that lr is proven for the
  H-Net skeleton, not for a 256-deep matrix product.
- **State blow-up:** renormalisation every step bounds the state by
  construction; the risk moves to the basis matrices' spectral norm
  drifting > 1 so gradients explode through the product even though
  the state stays unit-norm. Mitigation: Frobenius-normalise each
  `B_r` in the forward pass with a learned per-matrix scale
  initialised at 1.0, orthogonal init for `B_r`, log spectral-norm
  estimate per head in diagnostics.
- **Grad clip:** 1.0, trainer-side, as standing. Log pre-clip grad
  norm; if clipping fires on > 10% of steps in the probe, the lr is
  too hot regardless of val.
- **Fail-fast guards:** non-finite loss guard on; assert state norm
  finite and log-norm feature inside a sane band every 50 steps;
  alpha entropy floor alarm (entropy near log R = selection never
  engaged, the 137 halting-unit failure shape).
- **Unproven-horizon risk:** stability at 1500 steps does not prove
  stability at 16k. If this ever scales, probe past step 2000 on the
  16k schedule first, exactly as 204's lr probe did.

## Kill criteria (pre-registered)

- Screen: (b) worse than control by > 1.0 at seq-256, or either
  ablation gap ≤ 0.2 → KILLED, axis closed, no proof.
- Proof: fails to beat matched control by 0.10 on the two-seed mean
  (second seed only if close) → KILLED as a transformer-beater;
  record state rank / alpha entropy so the closure is a measurement,
  not an opinion.
- Any divergence at both probe lrs → stop and report; do not invent
  a third lr on the fly (204 precedent).
- State rank collapses below 2 in all heads and stays there → the
  bond dimension is not being used; kill even if ppl is respectable,
  because the scaling story is gone.

## Result (fill in only after running it)
