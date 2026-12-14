# Candidate 223 — ISTA sparse-coding layer on dense conv trunk LM

> Design batch 222–223, Dec 14, 2026, during 217 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 218/219/220/221/222 queued ahead of this.
> Evidence: 206 top-k sparse MLP activation collapsed
> (flat arms seed-lottery, gap -1.7) — hard top-k on a
> feedforward hidden is dead. 223 is the principled other
> sparsity shape: unrolled ISTA inference of a sparse code
> over an overcomplete learned dictionary, with lateral
> inhibition (W^T W term) and soft shrinkage, so sparsity
> is the solution of an optimization problem per position,
> not a hard activation cut.

## Hypothesis (one line)

An unrolled-ISTA sparse-coding layer (8 shrinkage steps
over an overcomplete dictionary) mid-stack on a dense k2
conv trunk beats a 1-step (pure linear dictionary) layer
at matched params by >0.2 at seq256, because iterative
sparse inference with lateral inhibition extracts
compositional features a single linear pass cannot.

## Why this is different

- Not 206 top-k MLP: no hard top-k, no feedforward
  widening; code is inferred by iterated shrinkage with
  dictionary Gram-matrix inhibition, threshold learned.
- Not 217 product-key memory: dictionary atoms are basis
  vectors for reconstructing the hidden, code is dense-
  gradient soft-thresholded, nothing is retrieved by
  addressing.
- Not 144/124 iteration: iteration is inside one layer's
  inference (fixed step count, shared dictionary), not
  recurrent depth over the whole model or latent thought.

## Architecture sketch

d~128-144 screen (params near (e) 875,120 counting
dictionary, exact asserted ±20%, recorded at impl): 5
dense k2 dil1 conv blocks pre-LN (208/217 shape) + 1 ISTA
layer mid-stack: pre-LN, dictionary W (d x m, m~512
atoms, columns normalized in forward or by penalty —
record exact), code z0=0, 8 steps z = shrink(z + eta *
W^T (u - W z), eta*lambda) with learned eta/lambda
(scalars or per-atom, recorded), output proj W z (or
separate proj m->d, recorded), residual; tied head, no
pos emb. Screen lr 5e-3, warmup 10, batch 8. Proof d=256
seq-256 batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) conv + ISTA-8 sparse-coding primary.
- (c) 1-step decisive: identical dictionary/params/init,
  single shrinkage step (linear-ish dictionary read, no
  iterative inference). DECISIVE (c)-(b) > 0.2 seq-256.
  (Compute differs 8x in this layer only; recorded —
  verdict is about inference depth, params matched.)
- (d) shuffled-dictionary ISTA: dictionary columns
  permuted against output proj (same statistics, wrong
  atoms); gap > 0.05 expected if learned atoms matter.
  If output uses W itself, permute code coordinates
  between inference and readout instead — record exact.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: code sparsity (frac |z|>eps), reconstruction
residual ||u - Wz||/||u||, atom usage coverage, learned
eta/lambda, buckets. Code collapsing dense (sparsity
~0) or all-zero recorded as mechanism failure, not tuned
away mid-screen.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: ISTA layer is per-position
(current hidden only) asserted, future-swap diff 0.0 b/c/d
both seq, leaky control (ISTA input pooled over full
sequence) must FAIL. Grad probe: dictionary + eta/lambda
grad nonzero, code grad flows through all 8 steps
(assert grad at step-1 code nonzero via hook or
recompute), shuffled arm init bit-identical to (b).
Proof only on PASS/near-miss, lr probe first, no GPU
while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; ISTA step size eta above 1/L (L = top eigenvalue
of W^T W) diverges inside the layer — bound eta by
sigmoid reparam or clamp, log eta + code norm per step,
first-batch assert code finite and non-exploding across
8 steps; dictionary column norms logged (collapse to few
atoms = dead dictionary); pre-LN + residual + clip 1.0,
fail-fast. Proof/16k lr probes as standing (probe past
2000 on exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, iterative sparse
  inference adds nothing over 1-step dictionary read;
  sparse-coding axis closed alongside 206.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
