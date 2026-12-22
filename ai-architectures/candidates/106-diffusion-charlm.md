# Candidate 106 — Diffusion char-LM: iterative denoising (parallel, revisable generation)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — 106 is the next free number after 105. Design doc:
> LLaDA (Nie et al., arXiv:2502.09992), SEDD (Lou et al.,
> arXiv:2410.16883), Dream (Cai et al., 2025). Written Nov 30, 2026
> as part of the post-H-Net architecture search.

## Name
Diffusion char-LM — mask-based iterative denoising

## Core mechanism (in plain words)
Every model in this run predicts left-to-right, one char at a time,
and can never revise an earlier prediction. A diffusion LM does the
opposite: it starts from a fully masked sequence and iteratively
denoises it. Training: take a real text span, mask a random subset
of chars, and train the model to predict the masked chars from the
unmasked ones (bidirectional context — it sees both sides). Inference:
start with everything masked, predict all positions at once, keep the
most confident predictions, re-mask the rest, and repeat until the
whole span is filled. The model can "see" the whole word while
predicting each char, and it can fix an early mistake in a later
denoising round — two things an autoregressive model cannot do. The
number of denoising rounds is a dial (more rounds = more refinement),
like TRM's iteration count but over the SEQUENCE rather than a latent
state.

## Why it could beat a transformer
It is the most paradigmatically different direction in this search:
PARALLEL and REVISABLE generation, not sequential and irrevocable.
For a char-LM this matters more than for a token-LM, because chars
form words — and predicting a char is much easier when you can see
the rest of the word (bidirectional context) than when you only see
the left half. An autoregressive model predicting the "a" in "cat"
sees only "c"; a diffusion model sees "c_t" and knows the word is
almost certainly "cat". That bidirectional advantage should show up
as better predictions on morphologically structured text. Paper
evidence: LLaDA (8B) matches a strong autoregressive LLaMA on
benchmarks and beats it on some reasoning tasks; SEDD shows diffusion
can match autoregressive perplexity at small scale with the right
schedule. The mechanism needs no new kernel (it is a masked-prediction
objective on a bidirectional backbone) and the training signal is
dense (every masked position gives a gradient).

## What it would fail at
- Diffusion LMs are known to LAG autoregressive models on raw
  perplexity, especially at small scale. The mask-prediction
  objective is less sample-efficient (each training example only
  supervises the masked positions, not all positions), so it may
  need more steps to reach the same quality. At 500-1500 steps the
  screen may show diffusion behind simply because it has seen fewer
  effective training signals — the verdict must account for this
  (compare at matched FLOPs AND matched steps, report both).
- The comparison metric is tricky: diffusion does not produce a
  left-to-right perplexity directly. The screen must use a fair
  metric (masked-token accuracy — see below), not raw perplexity,
  and the control must be trained the same way (masked comp101),
  otherwise the comparison is apples-to-oranges.
- Inference is slower (multiple denoising rounds vs one pass). For
  this run the bar is val perplexity / accuracy, not speed — but a
  model that is better only at 10x the inference cost is a weaker
  win than one that is better at the same cost. Report the
  rounds/accuracy trade-off explicitly.
- The bidirectional backbone breaks the causal structure the run's
  leak gate checks. A diffusion model is NOT causal (it reads future
  context by design) — so the standard causal leak gate does NOT
  apply, and a new evaluation protocol is needed (the model must be
  evaluated on held-out text it has never seen, with the masking
  applied at eval time, so it cannot memorise). This is a real
  methodological cost: the run's existing gates assume causality.

## What would falsify it (a test that could kill it)
CPU screen, d=64, seq 256, 500 steps, mask rate ~0.3 (random masks),
lr 5e-3, warmup 10. Metric: MASKED-TOKEN ACCURACY (fraction of
masked chars predicted correctly), NOT perplexity. Control: a
MASKED comp101 (same backbone, same mask rate, same steps, trained
with the same mask-prediction objective) — this isolates the
architecture (diffusion iterative refinement vs single-pass) from
the objective (both models do mask prediction). Verdict rule:
diffusion masked-accuracy beats masked-comp101 by >0.05 AND the
accuracy improves across denoising rounds (round 2 better than
round 1 — the iteration is real, not decorative) → ALIVE, next
step is a GPU proof test (d=128, 1500 steps, mask rate 0.3).
Diffusion ties masked-comp101 (within ±0.02 accuracy) → the
bidirectional advantage does not materialise at this scale; park
it. Diffusion clearly worse (>0.05) or accuracy does not improve
across rounds → kill it. NOTE: this screen does NOT compare
diffusion to autoregressive comp101 on perplexity — that comparison
is not meaningful. If diffusion is ALIVE on masked accuracy, the
GPU proof test must ALSO include a perplexity comparison via a
proper estimator (e.g. the diffusion ELBO or a left-to-right
scoring pass) before any claim about beating H-Net.

## Prototype plan
New model class `prototypes/torch_lab/diffusion.py` (DiffusionLM),
reusing comp101's LatticeBlock as the backbone BUT with the
causality removed (bidirectional attention / bidirectional SSM —
the blocks must see both directions, which means a new mixer or a
bidirectional variant of the lattice). Components: (1) a
bidirectional backbone (the main engineering work — adapt
LatticeBlock to be non-causal, or use a simple bidirectional
transformer block for the screen); (2) a mask schedule (random
mask rate ~0.3, uniform over positions); (3) a denoising head
(shared LM head, predicts masked chars); (4) an iterative
inference loop (predict all masked positions, keep the top-k most
confident, re-mask the rest, repeat for R rounds, R=3-5).
Trainer is NEW (not run_charlm85 — the objective is mask
prediction, not next-char) but mirrors its structure (AdamW,
cosine + warmup, same eval seeds). CAUSALITY NOTE: this model is
deliberately NON-causal (it reads future context by design) — the
run's causal leak gate does NOT apply, and the eval must use
held-out text with fresh masks so the model cannot memorise. A
separate "no-memorisation" check is owed before any GPU run
(verify that accuracy on held-out text with fresh masks is well
below accuracy on training text with the same masks — if they are
equal, the model is memorising, not generalising).

## Result (fill in only after running it)
NOT YET RUN. Screen design is specified above (d=64, seq 256,
500 steps, mask rate 0.3, masked-accuracy vs masked-comp101
control). This is the HIGHEST-RISK of the three new candidates
(new objective, new backbone direction, new eval protocol) and
the most different paradigm — screen it LAST, after MoD (104)
and TRM (105). GPU proof test would be d=128, 1500 steps, seq
256, batch 32, WT2, lr 5e-3, warmup 100, mask rate 0.3, only
if the screen is ALIVE by the verdict rule AND the
no-memorisation check passes.
