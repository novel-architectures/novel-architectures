# Candidate 105 — Tiny Recursive Model (TRM) char-LM: iterative latent refinement

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — 105 is the next free number after 104. Design doc:
> Jolicoeur-Martineau, arXiv:2510.04871 (Less is More: Recursive
> Reasoning with Tiny Networks, Oct 2025). Written Nov 30, 2026 as
> part of the post-H-Net architecture search.
>
> NOT the same as candidate 12 (Recurrent Looped Transformer / RLT).
> RLT feeds a recurrent state ACROSS TOKENS (the decoder's final
> hidden state is fed back into the next token's computation) — it is
> a state-tracking mechanism for parity/S5-style tasks. TRM iterates
> on a LATENT state WITHIN a single prediction (the same small network
> is applied K times to refine a latent representation before the
> output is read) — it is an iterative-refinement mechanism, a
> different axis (compute via iteration depth, not recurrence across
> the sequence). RLT's independent LM evaluation tied a transformer
> (3.8845 vs 3.8841 nats) and cost ~20x GPU-hours; TRM's claim is
> different (small model, big reasoning gains via iteration) and
> untested on language modelling at our scale.

## Name
Tiny Recursive Model (TRM) — iterative latent refinement before prediction

## Core mechanism (in plain words)
Every model in this run does ONE forward pass per token: read the
context, predict, done. TRM does K forward passes. It takes the
context, produces a latent state, then feeds that state back through
the SAME small network K times, refining it each iteration, and only
then reads out the prediction. The network is tiny (few layers, few
params) — the compute comes from iterating, not from width. Training
uses deep supervision: the loss is applied at EVERY iteration (not
just the last), so each pass learns to improve on the previous one.
At test time you can run MORE iterations than training (K_test > K_train)
and the model keeps refining — "think longer" is a dial, not a
retrain. The latent state is the model's working memory: it holds a
partial answer and improves it, the way a person re-reads a hard
sentence before answering.

## Why it could beat a transformer
It is a genuinely different scaling axis: compute via ITERATION, not
parameters or sequence length. H-Net scales by compressing the
sequence; comp101 scales by width/depth; TRM scales by thinking
longer on the same small network. For language, the intuition is
that hard predictions (after a rare word, at a clause boundary,
where the next char depends on a long-range dependency) benefit from
extra refinement passes, while easy predictions converge in 1-2
iterations. Paper evidence is striking at reasoning scale: a 7M-param
TRM beat much larger models on ARC-AGI (45% vs ~0-5% for direct
models of similar size) by iterating, and it did so with two orders
of magnitude fewer parameters than the models it beat. The mechanism
is simple (one small network + a loop + deep supervision), has no
new kernel, and is causal by construction (the latent recursion
happens per position, using only past context). If iteration helps
language modelling the way it helps ARC, the payoff is a model that
is small AND smart — exactly the "cheaper AI" direction Thomas wants.

## What it would fail at
- Iteration may not help LANGUAGE the way it helps ARC. ARC puzzles
  have a single right answer that benefits from search; language
  modelling is probabilistic — the next char is often genuinely
  uncertain, and no amount of refinement resolves that. If the
  signal is mostly "the answer is uncertain", extra iterations add
  compute without reducing loss. Then TRM ties the control and the
  verdict is "iteration does not help LM at this scale".
- Deep supervision can fight the recursion: if the loss at iteration
  1 already pushes the model to predict, later iterations may have
  nothing left to refine (the model "answers early" and then idles).
  The paper's fix is a specific loss weighting (later iterations
  weighted more); getting this wrong collapses TRM to a single-pass
  model with extra compute.
- K is a new hyperparameter with no clear default at our scale. Too
  few iterations (K=1-2) and it is just a small model; too many
  (K=8+) and training is slow and unstable (gradients through many
  unrolled steps). The screen must try K=3 as the default and treat
  K as a tunable, not a fixed constant.
- The 200-step CPU screen is blind to architecture effects (Nov 30
  H-Net finding); TRM's iteration benefit, if any, needs enough
  steps for the router... (no router — for the refinement loop) to
  learn a useful iteration pattern. 500 steps minimum.

## What would falsify it (a test that could kill it)
CPU screen, d=64, seq 256, 500 steps, K=3 iterations, deep
supervision (loss at each iteration, later iterations weighted more),
lr 5e-3, warmup 10, vs the matched comp101 control at the same
config AND the same total FLOPs (TRM at K=3 does ~3x the forward
passes of a single-pass model, so the control must be compute-matched
— either a wider control or 3x the steps; report both comparisons).
Verdict rule: TRM val beats the control by >0.1 at matched FLOPs
AND later iterations measurably improve over iteration 1 (the
refinement is real, not decorative — check the per-iteration loss
decreasing) → ALIVE, next step is a GPU proof test (d=128, 1500
steps, K=3). TRM ties the control (within ±0.08) → iteration does
not help LM at this scale; park it. TRM clearly worse (>0.1) or
the per-iteration loss does not decrease → kill it.

## Prototype plan
New model class `prototypes/torch_lab/trm.py` (TRMModel). Components:
(1) a small backbone — reuse comp101's LatticeBlock stack but SMALL
(2-3 blocks, d=64) as the iterated network; (2) a latent state z,
initialised from the context (the backbone's output on the input);
(3) the recursion: z_{k+1} = backbone(z_k, context), K times, with
the SAME weights each iteration (weight-tied, so params stay small);
(4) deep supervision: a shared LM head reads z_k at each iteration
and the loss is the weighted sum over k (weights increasing with k,
e.g. 0.5, 0.75, 1.0 for K=3); (5) causal by construction — the
backbone is causal (comp101's lattice + TTT are causal) and the
latent recursion happens per position using only past context, so
no future information leaks. Trainer mirrors run_charlm85 (AdamW,
cosine + warmup, same eval seeds) with the deep-supervision loss.
NO new leak-gate logic needed for screening (causality is inherited
from the backbone); a gate extension would be owed before any GPU
run only if the recursion design changes to use cross-position
latent sharing — it does not. Param count is SMALL by design (the
backbone is 2-3 blocks, weight-tied) — the control comparison must
be FLOPs-matched, not param-matched, because TRM trades params for
iterations.

## Result (fill in only after running it)
NOT YET RUN. Screen design is specified above (d=64, seq 256,
500 steps, K=3, vs comp101 control at matched FLOPs). GPU proof
test would be d=128, 1500 steps, seq 256, batch 32, WT2, lr 5e-3,
warmup 100, K=3, only if the screen is ALIVE by the verdict rule.
