# Candidate 102 — Hard-Token Microfitting (eval-only test-time adaptation on the LM leg, on the tokens the model gets wrong)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — the list ends at 97 (98–101 are the other phase-20
> candidates). Check the REPO list before claiming, per phase 19's
> collision lesson. This is the phase-20 researcher's second pick: it
> is eval-only, local CPU, and it is the one test-time-adaptation idea
> left standing after 77's kill.

## Name
Hard-Token Microfitting (freeze 85; at eval, run K small gradient
steps on a low-rank adapter using only the current chunk's own
highest-loss tokens, then score that chunk with the adapted adapter)

## Core mechanism (in plain words)
77 is dead, and its autopsy is the whole premise. 77 adapted on the
row's store associations and moved nothing (K=3 ≈ K=0, adapter norm
~1e-5): the inner loss was already 0.129 mean — the frozen base
already predicted the store's values, so there was almost no gradient
signal for the adapter to follow. The lesson is not "adaptation
doesn't work" but "adapt on what the model gets WRONG".

Microfitting (Ryan et al. 2026, arXiv:2611.20258) trains each
per-document adapter on synthetic questions targeted at DEMONSTRATED
base-model shortcomings — 38.2% relative improvement on open-book
enterprise Q&A — and that targeting is precisely what 77 lacked: 77
adapted on associations the base already knew. TTT-Consolidate (Wu et
al. 2026, arXiv:2611.02104) adapts on reasoning trajectories, +20 pts
on math/STEM. Both adapt on the task's own hard data, not on its easy
data.

This candidate moves the adaptation to the LM leg, where the
shortcomings are measurable per token. Take frozen 85 (d=128, the
WT2 crown holder, val ppl 2.26). At eval, for each WT2 chunk (T=128):
(1) run the frozen model and record per-token loss; (2) pick the
hardest tokens — top ~25% by loss, i.e. the tokens the model predicts
worst; (3) run K=3 small gradient steps on a low-rank adapter (rank 4
on the LM head's input projection, zero-init so K=0 IS the base model
exactly) using ONLY those hard tokens' next-token loss as the inner
loss; (4) score the chunk with the adapted adapter; (5) discard the
adapter. Each chunk gets its own adaptation; nothing carries across
chunks; the adapter never sees the eval tokens' targets except through
the inner loss on the chunk itself — which is the same self-supervised
setup TTT uses (the chunk's own text is the training data, as in
next-token prediction), so there is no label leak: the loss is computed
on tokens the model has already read in the chunk, and the scored
positions are the chunk's tokens scored with the adapted weights.

Why this is different from 77, stated so there is no confusion: 77
adapted on MQAR store associations (a lookup the base already solved,
inner loss ~0.13, no signal); this adapts on LM hard tokens (a loss
the base demonstrably does NOT solve — mean per-token loss at val ppl
2.26 is ~0.82 nats, and the top quartile is far higher, so the signal
is large by construction). 77's domain was recall; this one's is
language modelling. 77's inner loss was association CE; this one's is
hard-token-weighted next-token CE. The two could compose (77's adapter
on recall + this one on LM) — that is a follow-up, not this candidate.

## Why it could beat a transformer
- It attacks the exact failure mode 77 proved: an uninformative inner
  loss. Hard tokens are informative BY SELECTION — the top-quartile
  tokens are the ones where the frozen model's predictions are worst,
  so the gradient signal is large by construction, and the adapter-norm
  diagnostic (which killed 77) should show movement orders of
  magnitude above 77's 1e-5. If the norm is still ~0, the idea is dead
  on its own diagnosis and the verdict says so.
- The literature is the freshest in the phase and the numbers are
  large, and this time the transfer is tight: Microfitting's
  per-document adapter IS a per-chunk adapter with a different
  document, and its targeting principle (train on demonstrated
  shortcomings) is implemented literally here as hard-token selection.
  TTT-Consolidate's +20 pts says test-time training on the task's own
  data buys large gains where frozen weights plateau — and WT2 val ppl
  2.26 at d=128 IS a frozen-weight plateau (97 showed more training
  does not move it at scale; more adaptation at eval is the remaining
  axis).
- It is eval-only and CPU-decidable by construction. The adapter is
  rank 4 on one projection (~1k params); K=3 SGD steps per chunk on
  ~32 hard tokens is a handful of tiny matmuls; the eval is a few
  hundred chunks. No training, no Kaggle, no new trainer — the eval
  harness is `train_comp85_charlm.py`'s eval path plus the adaptation
  loop.
- The falsifier separates a real win from a lucky base model four
  ways at once, reusing 77's design (which was sound — only its inner
  loss was empty): the K=0 ablation MUST reproduce the base (val ppl
  2.26); the K=3 headline must beat it; the random-token control must
  NOT beat it (adapt on random tokens, same count — if that also
  helps, the gain is from extra gradient steps, not from targeting);
  and the all-token control must NOT beat the hard-token headline by
  as much (adapt on all tokens — if that matches hard-token, the
  targeting adds nothing and the verdict is weakened to "adaptation
  helps, targeting doesn't").

## What it would fail at
- The hard tokens could be intrinsically unpredictable (names,
  numbers, rare words) rather than learnable structure. Fitting an
  adapter to them may just memorise noise in the chunk and distort
  the predictions for the easy tokens. The guard is the per-token
  breakdown: report val ppl on hard tokens vs easy tokens separately
  with K=3 — if hard-token ppl falls but easy-token ppl rises by
  more, the adaptation trades the guard for load, and the verdict is
  a WEAKENED PASS at best.
- The inner loss could still be uninformative in the adapter's
  directions. The hard tokens have high loss, but the adapter is
  rank 4 on one projection — the directions that would fix those
  tokens may not lie in that subspace. The adapter-norm diagnostic
  catches this: report mean ||ΔW|| after K steps — if it is ~1e-5
  as in 77, the adaptation did nothing and the headline cannot pass
  on adaptation, whatever it says.
- The per-chunk cost could dominate. K=3 steps × ~hundreds of eval
  chunks is ~1k adaptation episodes — each tiny, but Python overhead
  could exceed the budget if implemented naively. The prototype plan
  requires the batched implementation (stacked per-chunk adapters);
  if the smoke shows the eval taking > 10x the base eval, fix the
  batching, do not burn the headline.
- The random-token control could pass. If adapting on RANDOM tokens
  also improves val ppl, the gain is not from targeting — it is from
  the extra gradient steps perturbing the adapter in a generally
  useful direction (or an eval bug). The control is mandatory:
  random-token adaptation must score ≈ K=0, or the mechanism claim
  is dead even if the headline passes.

## What would falsify it (a test that could kill it)
- Headline (mandatory): on FROZEN 85 d=128 (seed 0 — the model is
  not retrained, only the adapter moves at eval), WT2 val eval with
  K=3 adaptation steps on the top-25% hardest tokens per chunk:
  val ppl < 2.264 (85's d=128 number). All of: K=0 reproduces 2.264
  (within 0.02), K=3 beats it by >= 0.05 ppl (a real, not noise,
  improvement — the eval has hundreds of chunks, so 0.05 is above
  eval noise), and the improvement comes from the hard tokens (hard
  token ppl falls, easy token ppl does not rise by more than the hard
  gain). If K=3 ≈ K=0 (within 0.02), the adaptation is decoration —
  KILLED on its own diagnosis, as 77 was.
- Random-token control (mandatory, report it): the same eval with
  K=3 steps on RANDOMLY chosen tokens (same count, 25%). Val ppl
  must stay within ±0.02 of K=0. If random-token adaptation also
  improves, the gain is not from targeting — KILLED as a mechanism,
  whatever the headline says.
- All-token control (mandatory, report it): K=3 on ALL tokens in the
  chunk. If all-token matches hard-token (within 0.02), targeting
  adds nothing — WEAKENED PASS ("adaptation helps, targeting
  doesn't"). If all-token is worse than hard-token, targeting is
  load-bearing — the clean PASS shape.
- Adapter-norm diagnostic (mandatory, report it): mean ||ΔW|| after
  K=3 steps. Must be non-trivial (> 1e-3) and larger than 77's 1e-5
  by at least an order of magnitude. If ||ΔW|| ≈ 1e-5, the inner loss
  moved nothing and the headline cannot be attributed to adaptation.
- K-sweep (mandatory, report it): K ∈ {0, 1, 3, 5}. Val ppl must be
  non-increasing in K up to 3. If K=1 > K=3 > K=5 in the wrong
  direction (adaptation helps once then hurts), the inner loop
  overfits the chunk and the K=3 headline is a tuning artefact —
  WEAKENED PASS at best.
- Verdict rule (stated up front): headline passing AND K=0
  reproducing the base AND random-token control flat AND adapter
  norm non-trivial AND hard-token beating all-token = clean PASS
  (test-time adaptation on the model's own shortcomings buys LM
  perplexity — the first test-time-compute win in the run). Headline
  passing but random-token also improving = KILLED as a mechanism.
  Headline passing with K=3 ≈ K=0 = KILLED on its own diagnosis.
  Hard-token ≈ all-token = WEAKENED PASS. Both failing = KILLED.
- Joint / MQAR secondaries: NOT run — this candidate is LM-leg only
  by design. If the headline passes, the follow-up is the same
  adapter on the joint legs (rcopy/MQAR hard steps), not part of
  this falsifier.

## Prototype plan
- Model: frozen 85 d=128, loaded from the existing checkpoint/trainer
  (`train_comp85_charlm.py` lineage, seed 0). The adapter is rank-4
  LoRA-style on the LM head's input projection: ΔW = AB with A (d ×
  4) zero-init, B (4 × d) small-random-init, so ΔW = 0 at K=0. Total
  adapter params ~1k. Created fresh per eval chunk (stacked
  per-chunk: (B, d, 4) and (B, 4, d)) and discarded after the chunk
  is scored.
- Inner loop (eval only): for each chunk, run the frozen model, rank
  tokens by per-token loss, take the top 25%; inner loss = CE on
  those tokens only, through the adapted projection; SGD lr 0.05,
  K=3 steps, no momentum, no weight decay. Then score the chunk
  with the adapted projection. The scored positions' targets are
  never used to select WHICH tokens are hard beyond the frozen
  model's own loss ranking — the selection uses the model's
  predictions, not the answers.
- Trainer: no training. The eval harness is the charlm eval path
  plus the adaptation loop, with flags `--adapt-k {0,1,3,5}` and
  `--adapt-tokens {hard,random,all}`. New diagnostics in the result
  JSON: val ppl and hard/easy-token ppl for each K, mean ||ΔW||,
  random-token and all-token val ppl, and eval wall time. Results
  `torch-comp102-*.json`.
- Smoke test: WT2 val eval on a 50-chunk subsample with K ∈ {0, 3}
  on hard tokens. Criteria: K=0 reproduces the base val ppl on the
  subsample (within 0.02 — the adapter at zero must be exactly the
  base model), K=3 finite loss and ||ΔW|| > 1e-3, and eval wall time
  ≤ 5x the base eval (the batching check).
- Headline: full WT2 val eval at K=3 hard, then K=0, then K ∈ {1,5},
  then the random-token and all-token controls — local CPU, ~1–1.5 h
  total including the build. No Kaggle: the base model is frozen and
  the adaptation is tiny.
- Cost control: local CPU only. Claim the job in comms/tasks.md
  before building. Smoke first, headlines after the smoke clears,
  one eval at a time (box rule).

## Sources
- Ryan et al. 2026, Microfitting, arXiv:2611.20258 (abstract
  re-read this session): per-document adapter trained on synthetic
  questions targeting demonstrated shortcomings; 38.2% relative
  improvement on enterprise Q&A (DeepSeek V4 Flash). The targeting
  principle transferred here.
- Wu et al. 2026, TTT-Consolidate, arXiv:2611.02104 (cited from
  phase 19): test-time training on reasoning trajectories, up to +20
  pts on math/STEM benchmarks.
- Candidate 77 (Transductive Store Adaptation): KILLED (matrix 25)
  — K=3 ≈ K=0, adapter norm 1.2e-05–6.6e-05, inner loss already
  0.129. The diagnosis this candidate is built to avoid, and the
  control design (K=0 reproduction, random-pair control, adapter
  norm, K-sweep) it reuses.
- Candidate 85: WT2 val ppl 2.264 at d=128 — the frozen base and the
  bar.
- Li et al. 2026, dLoop, arXiv:2611.26275 (abstract read): extra
  loops help slow/unstable trajectories most — supports adapting
  where the model struggles.

## Result (fill in only after running it)
