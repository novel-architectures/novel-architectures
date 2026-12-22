# Crazy-scaling search — Nov 23, 2026

Research only. No build, no launch, no repo claims.

**The problem.** Best clean causal is 3.725 val (d=192) = 1.897 bpc. Target
2.0 ppl = 1.00 bpc. Gap 0.90 bpc. Mechanism swaps so far move ~0.05–0.3 ppl
at matched scale. The scale ladder (rung 1, 20M) is the evidenced route to
2.0 but is quota-blocked until the Nov 28 refresh. Thomas's ask: find
something that improves *dramatically* when scaled — superlinear /
exponential-rate gains — not another incremental tweak.

**Method.** arXiv (abstracts read and verified) + OpenAlex (citation
counts). Every number below is paper-reported unless labelled "estimate".
bpc = log2(ppl) throughout.

---

## Ranked shortlist

### 1. kNN-LM — retrieval over the training corpus (TOP PICK)

**Paper.** Khandelwal et al., "Generalization through Memorization:
Nearest Neighbor Language Models", arXiv:1911.00172 (2019).
https://arxiv.org/abs/1911.00172 — OpenAlex cited_by 1177.

**The mechanism.** Freeze the neural LM. Build a datastore of (context
embedding → next token) pairs from the training corpus. At eval, retrieve
the k nearest training contexts in hidden-state space and linearly
interpolate the kNN distribution with the neural distribution. No
additional training.

**Scaling evidence (verified).** On WikiText-103, word-level ppl
18.65 → **15.79** (−2.9 points, no training) with neighbours drawn from
the original training set. The scaling axis is **datastore size, not
parameters**: quality keeps improving as the corpus grows, and the paper
frames this explicitly as "efficiently scaling up to larger training
sets". A follow-up (He et al., "Efficient Nearest Neighbor Language
Models", EMNLP 2021, cited_by 152) confirms the effect holds with a
cheaper datastore.

**Why it could break the 3.7 wall.** Our base model is weak (1.90 bpc)
and our corpus is huge (WT-103 train = 540M chars). A character n-gram /
kNN distribution on Wikipedia is roughly ~1.3–1.5 bpc (estimate). Even a
crude interpolation of 1.90 with ~1.4 lands ~1.5–1.6 bpc = **2.8–3.0 ppl**
— the only candidate in this survey with a plausible sub-3.0 shot at
1.2M params *without training a bigger model*. And unlike every
recurrence swap, the gain grows with a resource we already have (corpus),
not with a mechanism that has to learn in 1500 steps.

**Risks (honest).** It is a wrapper, not a better parametric model — it
does not improve the model itself. Gains saturate at the n-gram ceiling
(~1.3–1.5 bpc); it will not reach 1.00 bpc alone. Needs the datastore at
eval time (memory/latency). The 2.8–3.0 figure is an estimate, not a
measurement — the proof test is the measurement.

**Scale-up path.** RETRO (Borgeaud et al., arXiv:2112.04426, cited_by
957): 25× fewer parameters than GPT-3 / Jurassic-1 for comparable Pile
performance, with a 2-trillion-token retrieval database. Same idea,
bigger: chunked cross-attention over retrieved passages. Multi-day build
(retriever + cross-attention), and at 1.2M the frozen retriever dwarfs
the model — so RETRO is the *later* version of this candidate, not a
separate pick. kNN-LM first, RETRO only if kNN-LM's curve is steep.

### 2. Focus — adaptive IIR filters (the craziest published small-scale number)

**Paper.** Lutati et al., "Focus Your Attention (with Adaptive IIR
Filters)", arXiv:2305.14952 (2023).
https://arxiv.org/abs/2305.14952 — OpenAlex cited_by 13.

**The mechanism.** Second-order IIR filters whose coefficients are
generated per time-bin by a hypernetwork from previous chunks (causal),
applied as a global convolution before local attention. Generalises
diagonal SSMs; under-damped (oscillatory) filters are stable and more
expressive than EMA. Sub-quadratic in sequence length.

**Scaling evidence (verified from the paper's own tables).** enwik8:
**Focus 22M → 0.94 bpc**, matching GPT-2 1542M (0.94) and beating
Transformer-XL 277M (0.99) and MEGA 39M (1.02). Text8: Focus 22M →
0.98, again = GPT-2 1542M. The ablation is the smoking gun: Focus-H
(same model, *non-adaptive* IIR filters) scores 1.06 bpc at 21M — the
adaptivity alone is worth **0.12 bpc**. Associative recall: **100%
accuracy at every length up to 64K** (transformer not feasible past 8K)
— directly relevant to our MQAR failure (11.9%).

**Why it could break the wall.** A 22M model matching a 1.5B model is a
~70× parameter-efficiency gap — the single most "crazy" scaling
datapoint in this survey, and 22M is exactly the scale leg's rung-1
size. If the effect transfers to WT2-char, rung 1 with Focus could
plausibly land near 1.0 bpc instead of the ~1.10–1.20 the brief
estimates for a plain transformer.

**Risks (honest).** No public code found (per the design brief) — a
1–2 day reimplementation from the paper (hypernetwork + chunked FFT +
stability constraints). The proof test is high-variance: like MARCH's
routing, the adaptive filters may not engage in 1500 steps at d=128, so
a 1500-step proof could show ~3.9 (no gain) even if the mechanism is
great at 22M/full training. Judge it on the scale leg, not the proof
test alone. Cited only 13 times — niche, not widely reproduced.

### 3. Fine-grained MoE — conditional compute (the canonical steep scaler)

**Papers.** Krajewski et al., "Scaling Laws for Fine-Grained Mixture of
Experts", arXiv:2402.07871 (2024). Mehta et al., "MoE-MLA-RoPE",
arXiv:2508.01261 (2025). https://arxiv.org/abs/2402.07871,
https://arxiv.org/abs/2508.01261 — OpenAlex cited_by 4 (workshop
paper, treat the second with caution).

**The mechanism.** Replace the MLP with many small experts + 1 shared
expert, top-k routing. Quality scales with *total* parameters while
FLOPs stay ~fixed — the steepest verified scaling axis in the
literature.

**Scaling evidence (verified).** Krajewski et al.: MoE consistently
outperforms dense transformers, and "the efficiency gap between dense
and MoE models **widens as we scale up** the model size and training
budget". MoE-MLA-RoPE at 17–202M: **−6.9% validation loss** vs a vanilla
transformer at 53.9M params with 42% fewer active parameters per forward
pass; FLOP-matched, **11.1% improvement**.

**Why it could break the wall.** It is the only candidate whose
*advantage grows with scale by construction*. At rung 1 (20M) and rung 2
(100M) the MoE gap should be larger than at 1.2M. It stacks with the
scale ladder instead of competing with it.

**Risks (honest).** Already flagged in the goated research (B4): at
1.2M/12M chars each micro-expert starves and the router likely
collapses — gate on d≥256. The −6.9% number is from a BabyLM workshop
paper, author-reported, low citations. A 1500-step proof test at d=128
may show nothing; the honest test is at d=512 on the scale leg.

### 4. Hyperloop — looped transformers + hyper-connections

**Paper.** Zeitoun et al., "Hyperloop Transformers", arXiv:2604.21254
(2026). https://arxiv.org/abs/2604.21254 — OpenAlex cited_by 27.

**The mechanism.** Reuse transformer layers across depth (loop the
middle block), augmented with hyper-connections (matrix-valued residual
streams) applied once per loop. More compute per parameter.

**Scaling evidence (verified).** **135.7M Hyperloop → ppl 14.40 vs
238M vanilla transformer → 14.65** — ~43% fewer parameters for *better*
ppl. Abstract: matches depth-matched transformers with ~50% fewer
parameters. A related 2026 result (Multi-Branch Transformer,
arXiv:2611.19800): standard transformers need up to **1.26× the training
compute** to match branched models — same direction, smaller effect.

**Why it could break the wall.** Parameter efficiency is the binding
constraint at our scale: if a 1.2M Hyperloop behaves like a ~2M vanilla
model, that is a free ~0.05–0.1 bpc at fixed size, and the effect should
compound with the scale ladder.

**Risks (honest).** The goated research already flagged the caveat: a
2026 DeepSeek audit found late hyper-connection mixers near-identity
(+1.9% if removed) vs early mixers (+41%) — much of the benefit is
early-layer routing, which our lattice may already provide. Looping is
also untested in our harness; the loop count is a new hyperparameter.

### 5. Longhorn — closed-form online associative recall

**Paper.** Liu et al., "Longhorn: State Space Models are Amortized
Online Learners", arXiv:2407.14207 (2024).
https://arxiv.org/abs/2407.14207 — OpenAlex cited_by 62.

**The mechanism.** Derives the SSM update from an online-learning
objective; the update is the closed-form solution to online associative
recall — no gradient step, unlike DeltaNet's delta rule.

**Scaling evidence (verified).** **1.8× sample efficiency vs Mamba**,
and extrapolates to contexts **16× longer** than training.

**Why it could break the wall.** It is the one online-learning
recurrence that is *not* a gradient delta rule, so it may not share
DeltaNet's failure mode — and 1.8× sample efficiency is the largest
efficiency multiplier in this survey outside Focus.

**Risks (honest).** Still a fixed-state linear recurrence — same
Jelassi bound as the killed DeltaNet family, so the ceiling is the same;
it is "better constants, same ceiling" until proven otherwise. No
transformer-beating perplexity numbers at small scale; all gains are vs
Mamba, not vs a transformer. Ranked last for that reason.

---

## Ruled out (checked, with evidence)

- **Dynamic evaluation / test-time gradient adaptation on slow
  weights.** Saka 2026, arXiv:2610.33025 (verified abstract): hybrid
  Gated-DeltaNet models gain **<1% at every learning rate** — "the
  linear-attention blocks already perform the adaptation". Our TTT
  already adapts at test time, so dynamic eval duplicates it. Softmax
  models gain 5–8%, but that is not our family. Dead end for us.
- **Grokking / emergence / phase transitions.** Searched; no
  language-model perplexity evidence. Grokking is an algorithmic-task
  phenomenon (long training, sudden generalisation); loss-vs-scale is
  smooth power-law (the brief's α ≈ 0.036). Not a lever.
- **Test-time compute (agents, best-of-N, parallel teams).**
  arXiv:2611.09798 and neighbours (Nov 2026): reasoning-task phenomenon
  with a verifier, not next-token perplexity. No ppl application.
- **Modern Hopfield networks** (Ramsauer et al., arXiv:2008.02217).
  Exponential storage capacity in dimension is proven — for *storage*,
  not for LM loss. The update rule *is* attention, and there is no LM
  perplexity evidence. Theory only, not a candidate.
- **Killed list respected.** Diffusion LMs, H-Net, Mamba-3, RWKV-7,
  Muir, Titans/ATLAS, BPE, FineWeb-Edu, distillation — none reopened:
  nothing found in this search gives a new reason to revisit any of
  them. (MARCH and Griffin are already in flight and are not part of
  this search.)

## Related but not a new candidate

- **TTT context scaling** (Sun et al., arXiv:2407.04620, verified):
  "TTT-Linear and TTT-MLP can keep reducing perplexity by conditioning
  on more tokens, while Mamba cannot after 16k context." Supports the
  seq-512 scale leg; not a new mechanism.

---

## Proof-test design — top pick (kNN-LM)

**Base model (frozen, no retraining).** comp101 d=128 trained on WT-103
(candidate 93, val 4.161) — the kNN-LM setup uses neighbours from the
model's own training set, so base and datastore must share the corpus.

**Datastore.** WT-103 train articles only (540M chars; the loader
already separates train/val/test — verify before building; val/test must
never enter the datastore, since WT-103 and WT2 share val/test sets).

**Variant A — n-gram retrieval (cheap, half a day, do first).** Exact
8-gram context → next-char counts in a hash map built from WT-103 train
(CPU, no GPU). Interpolate p = (1−λ)·p_neural + λ·p_ngram, λ swept
0.1–0.5 on val. Measure val ppl at datastore sizes 100k / 1M / 10M /
100M n-gram entries — the slope of ppl vs datastore size is the
deliverable: a steep slope is the "crazy scaling" signal.

**Variant B — true kNN (1–2 days, only if A is promising).** Keys =
last-layer hidden states from a forward pass over a WT-103 train
subsample (start 2M positions), values = next char; ANN/brute-force
search in batches on GPU, k=1024, interpolate as in the paper.

**Bars (same as all proof tests).** Beat 3.828 to scale; sub-3.0 is a
breakthrough; kill if interpolated ppl is worse than the base model or
the datastore-size curve is flat. Report val/test ppl **and** bpc, plus
the ppl-vs-datastore-size curve.

**Leak discipline.** Datastore train-only (above). `leak-check.py`
Stage 1 still applies to the base model; the retrieval path reads only
past training contexts, never the eval sequence's future. No eval-time
gradient steps.

**Compute.** Variant A is eval-only (no training run) and fits the
remaining quota easily; Variant B needs one forward pass over a
subsample for the datastore. Both fit before the Nov 28 refresh.

**Effort.** A: half a day. B: 1–2 days. No new kernels; FAISS optional
(brute-force torch cdist in batches works for a 2M-entry proof).

---

## Bottom line

The steepest *verified* scaling axis available to this programme is not
another recurrence — it is **retrieval**: quality that grows with corpus
size while parameters stay fixed (kNN-LM, −2.9 WT-103 word-ppl points
with zero training), with the craziest single datapoint being **Focus
(22M = GPT-2 1.5B on enwik8)**. The honest expectation is still that no
single mechanism bends 3.7 to 2.0 at 1.2M; the bet is that kNN-LM's
datastore curve (or Focus at 20M) is steep enough to stack with the
scale ladder and move the crossing down to where we can afford it.
