# Candidate 12 — Recurrent Looped Transformer (cross-token feedback)

## Name
Recurrent Looped Transformer (RLT)

## Core mechanism (in plain words)
Split the layers into a parallel causal encoder and a recurrent
decoder. After each token, the decoder's final hidden state is fed
back — through a learned gate — into the *next* token's computation,
alongside that token's fresh encoder representation. So the
recurrent path grows with sequence length (after t tokens it has
crossed t x L blocks) while the per-token cost stays fixed. Three
memories coexist: the encoder's global KV (read by cross-attention),
a per-layer sliding-window cache, and the recurrent state itself.

## Why it could beat a transformer
- This is the single most relevant paper to our run's biggest open
  wound: **nobody learned parity**. RLT was built for exactly that.
  Trained on strings of at most 40 bits, two RLT splits reach 100%
  parity accuracy at 256 bits in every seed, while the matched
  transformer stays at chance (50.07%). On swap-based S5 permutation
  tracking at eight times the training length it reaches 97%
  final-state accuracy vs under 1% for the transformer, and up to
  93% vs 33% on modular arithmetic beyond training lengths.
  (Zhang, Feng & Qin, Sep 2026, arXiv:2610.07591 — tech report,
  not peer-reviewed.)
- The ablation is clean: removing the feedback drops parity and
  swap-based S5 to chance at every split. The mechanism is the
  result, not a side effect.
- It is also the most direct test of our new "switch" probe: a
  recurrent state that carries across tokens should adapt when the
  rule changes mid-sequence, where a fixed-depth transformer has
  to re-derive everything from the context window.
- Cheap to prototype at toy scale: it is a transformer with a
  feedback wire, no new kernel, no inner optimisation loop.

## What it would fail at
- The paper's own numbers are uneven: standard permutation
  tracking and long addition remain unsuccessful, and modular
  arithmetic deteriorates at longer lengths. It is a
  state-tracking specialist, not a general win.
- An independent evaluation (Empero AI, Sep 2026) found RLT ties
  a parameter-matched transformer on language modelling at 50M
  params (3.8845 vs 3.8841 nats validation loss), was the worst
  of three models at 140M, and needed about 20x the GPU-hours.
  A small-scale independent replication got only 60.8% parity
  at 4x training length. So the parity headline may not survive
  downscaling to our ~100k-param toy, and the LM cost is bad.
- The paper's comparisons also change attention structure,
  parameter count and compute at once, so the feedback is not
  perfectly isolated.

## What would falsify it (a test that could kill it)
- Parity length-generalisation: train on lengths up to 16, test
  at 32/48/64. If RLT is at chance beyond training length like
  every model so far, kill it — the headline did not survive toy
  scale.
- Char-LM: if its perplexity is worse than the plain transformer
  by a wide margin at matched params, it is a parity trick, not
  an architecture. Demote to a parity-only curiosity.
- Switch probe: if it adapts no faster than the transformer
  after a mid-sequence rule change, the cross-token state is not
  buying adaptivity either.

## Prototype plan
- prototypes/torch_lab/models.py: RLTLayer. d=64. Encoder: 1
  causal transformer layer; decoder: 1 transformer layer whose
  input is a learned gate merging the encoder output for token t
  with the decoder's final hidden state from token t-1 (feedback
  scale initialised small, e.g. 0.1, as in the paper). Keep the
  sliding-window cache the paper uses, or drop it for v1 and note
  the omission.
- Tasks first: parity (train <=16, test to 64) and parity at
  fixed length 32 — the falsifier. Then MQAR, copy-with-delay,
  switch probe, char-LM if parity shows anything.
- Watch for: training instability from the feedback loop
  (gradient through the recurrent path — use truncated BPTT over
  the sequence, which is just normal backprop through time here
  since the sequence is short), and feedback gate collapsing to
  zero (log its mean value; if it goes to ~0 the model has
  turned the feedback off).

## Sources
- Zhang, Feng & Qin, "Recurrent Looped Transformer", Sep 12 2026
  (rev. Oct 5 2026), arXiv:2610.07591. Code:
  github.com/yifanzhang-pro/recurrent-looped-tranformer
  (repo name spelled as published).
- Independent check: Empero AI, "Does Recurrence Pay…", Sep 2026,
  summarised at flowtivity.ai/blog/recurrent-looped-transformer-debunked/
- Related: Geiping et al. 2025, "Scaling up Test-Time Compute with
  Latent Reasoning: A Recurrent Depth Approach" (Huginn, 3.5B,
  ~800B tokens; ARC-Easy 49.1% at r=4 to 69.9% at r=32) — the
  looped-depth cousin that loops *within* a token instead of
  across tokens. Huginn is the within-token version; RLT is the
  across-token version. Do not confuse them.

## Result (fill in only after running it)

**Phase 3, matrix 7 (Sun Nov 15, 2026, d=64, seed 0, all numbers from
`results/*.json`). 15 runs, all finished, nothing diverged, nothing
crashed. RLT is 84–92k params depending on task (vs transformer
~108k).**

### Parity (length 32, 1000 steps, chance 50%)
- RLT **48.6%** (`torch-rlt-parity.json`, eval loss 0.69, 1028s).
  Feedback scale ended at **0.138** — barely above its 0.1 init.
  On the one task where the feedback mattered, the model left it
  almost entirely off.

### Parity length-generalisation (train ≤16, 1500 steps)
- RLT: len 16 **51.9%**, 24 **52.0%**, 32 **48.6%**, 48 **47.5%**,
  64 **48.4%** (`parity-gen-rlt.json`). These are identical to
  four decimals to the transformer and SCM numbers from phase 1 —
  the model predicts a constant class, so accuracy is just the
  base rate of the same eval batches. Nothing learned, nothing
  to generalise.

### MQAR (8 pairs, 2000 steps, chance 1.6%)
- RLT **12.2%** (`torch-rlt-mqar.json`, eval loss 3.16, 187s).
  Feedback scale 0.743 — the model *did* turn the feedback up
  here, and still scored like plain DeltaNet (12.0%).

### Copy (length 16, delay 32, 1500 steps)
- RLT **72.9%** (`torch-rlt-copy.json`, 328s). Feedback scale
  **0.953** — nearly fully on. Its best relative result: second
  only to TRM (84.0%) and the transformer (80.3%) among all
  models tested, and far ahead of DeltaNet (47.5%) and ttt_hybrid
  (19.9%).

### Switch probe (rule change mid-query, 2000 steps)
- RLT **11.0%** (`torch-rlt-switch.json`, eval loss 3.26).
  Feedback scale 0.782. Better than every other recurrent model
  (all under 9%) but nowhere near the transformer (48.6%).

### Char-LM (Tiny Shakespeare, 1500 steps)
- RLT **5.74 perplexity, 48.4% next-char accuracy**
  (`torch-rlt-charlm.json`, 684s). Feedback scale 0.426. Better
  than the transformer (9.96) and DeltaNet (7.35), behind the TTT
  hybrids (3.27–4.16).

### Verdict: KILLED as a parity / state-tracking architecture
The falsifier fired cleanly: at chance on parity at fixed length
(48.6%) and at chance at every length in generalisation, with
numbers identical to the constant-class baselines. The paper's
headline — 100% parity at 256 bits from ≤40-bit training — did
not survive toy scale, and the mechanism check explains why: the
feedback scale stayed at 0.138 on parity, so the model never
learned to use the feedback where it mattered. The feedback is
real — it grows to 0.95 on copy, 0.78 on switch, 0.74 on MQAR —
but it buys exact-copy skill (72.9%) and decent LM (5.74 ppl),
not algorithmic generalisation. Demoted from parity candidate to
a mid-tier copy/LM variant; not a transformer-beater on any task.
