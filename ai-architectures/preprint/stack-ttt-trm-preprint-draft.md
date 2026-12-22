# DRAFT — Preprint: A Discrete-Action Stack with Test-Time Training on a Recurrent Backbone

**Status:** Second draft, revised November 21, 2026 against the Candidate 97 result and the phase-20 width-independence diagnosis. Not submitted. Do not send to labs or post anywhere until Thomas approves it and the open checks at the end are cleared.

**Authors:** Thomas Dowden Jr. — author list and affiliations to confirm. Andrew (Cosmortis collaborator — see open checks) contributed candidates and second-seed checks through the shared repo; whether he is a co-author is Thomas's call.

**How to read the numbers in this paper.** Every perplexity in this paper is a **character-level perplexity**: the models predict one character at a time, not one word at a time. WikiText-2 uses a 1,153-character vocabulary and WikiText-103 a 5,008-character vocabulary. Character-level perplexity of ~2.3 is normal at this scale; it is not comparable to word-level perplexity, where 50–100 is typical. We also report bits per character (bpc), derived from the validation loss as loss / ln 2, so readers can compare against any tokenization. All perplexities are validation unless labelled test.

---

## Title

A Discrete-Action Stack with Test-Time Training on a Recurrent Backbone Beats Transformers on Exact Recall and Language Modeling at Small Scale

## Abstract

Transformers are weak at exact memory: recalling lists verbatim, copying sequences exactly, and tracking nested structure. We combine three ingredients — a discrete-action stack memory, test-time training (TTT), and a TRM-style recurrent backbone — in one model, Candidate 85. At about 1M parameters it beats a same-width transformer on character-level language modeling: WikiText-2 validation perplexity 2.26 (1.18 bits/char) vs 8.85, and WikiText-103 2.28 vs 9.13, holding across two seeds. It also clears exact-memory tests the transformer fails: 89.8–91.8% recall on MQAR, ~100% reverse-copy, 100% parity. Within-model ablations show the stack is load-bearing: zeroing the stack read raises perplexity 3.7x–7.2x depending on the run. The advantage does not survive a 50x scale-up: at 98.6M parameters the same model scores 3.51 after 12,000 steps, far short of the 1.81 bar set by its smaller version, and one of its two stack layers goes dead. We trace this to a capacity cliff, not steps alone: every mechanism-capacity knob in the model is width-independent, so the memory devices that won at small scale are the same size at 99M. This is small-scale work and we report the failure as a central result, not a footnote.

## 1. Introduction

The transformer is the default architecture for language models, and for good reason. It is simple, parallel, and scales. But it has a known weak spot: exact memory. Ask it to recall a long list of key-value pairs verbatim, copy a sequence in reverse, or track nested structure, and its accuracy drops sharply. On our MQAR recall test, a transformer scores about 47%. That is not a small gap. It is the difference between a model that remembers and one that guesses.

Memory is not a side quest. Language is full of exact structure: matching brackets, quoted text, lists, references back to something said ten sentences ago. A model that cannot do exact recall is working around its own architecture.

We attack this directly. Our model, Candidate 85, has three parts:

1. **A discrete-action stack.** A real stack memory — push, pop, no-op — with the action chosen by a small controller. The actions are discrete in the sense that the model must commit to one action per step, but they are trained through a temperature-annealed softmax (Section 3), nearly hard at evaluation, not by a gradient-free discrete rule. A fully hard argmax variant was tried and failed (Section 3.1), which is itself informative.
2. **Test-time training (TTT).** The model keeps learning a little while it reads, updating a small fast-weight memory as it goes, instead of freezing everything at the end of training.
3. **A TRM-style recurrent backbone.** The model revises its representation over a few recurrent loops instead of one forward pass.

Each part existed before. The combination is new, as far as a prior-art check (November 20, 2026) could establish: no published work combines a discrete-action stack with test-time training and a TRM backbone, with matched-width wins over a transformer on WikiText. The general claim that stacks help language modeling is not new — Yogatama et al. (2018) showed it for soft stacks against LSTMs, and StackTrans (2025) for soft stacks inside transformers at 360M+ — and we cite both and do not claim that part. Our claim is the specific combination, at small scale, with mechanistic ablation evidence. The MQAR test is credited to Arora et al. (Zoology, 2023); we use it, we did not invent it.

Our headline claim is narrow and we keep it that way: at toy scale, about 1M parameters on WikiText-2 (2M on WikiText-103, where the larger vocabulary adds embedding parameters), this combination beats a same-width transformer on both exact-memory tasks and real English text. Whether it holds at real scale is an open question, and the paper is honest about that — Section 6 reports a failed scale-up in full.

## 2. Related work

Stack-augmented neural networks go back to Joulin & Mikolov (2015), Grefenstette et al. (2015), and Graves et al. (2014, 2016), and to Yogatama et al. (2018) for language modeling. Most of those stacks are soft: the model blends push, pop, and no-op into a weighted average, which means it can pass a test without ever learning a real stack circuit. Our stack is a discrete-action stack trained by temperature annealing (Section 3), and we test it with falsifiers designed to catch exactly that kind of cheating. The literature has already warned that stack RNNs often use the stack as unstructured memory rather than learning a stack strategy (Hao et al., 2018) — a warning our own scale-up confirms (Section 6). A provably stable neural stack operator exists in theory (Stogin et al., 2020) but has no language-modeling result.

Closer to our design, StackTrans (Zhang et al., 2025) puts a differentiable (soft) stack inside a transformer LM, beats transformers, and scales from 360M to 7B parameters — but it has no TTT, no TRM backbone, and no exact-memory test suite. Pushdown Layers (Murty et al., 2023) track estimated parse depth to modulate attention, but need silver constituency parses as supervision and are not a memory the model reads and writes. DuSell & Cotterell (2025) test stack-augmented models on hierarchical-syntax tasks only, with no LM perplexity at matched parameters.

Test-time training (Sun et al., 2023, 2024) lets a model update a fast-weight hidden state as it reads new input. Titans (Behrouz et al., 2024) pairs a test-time neural memory with attention, but the memory is a learned gating module, not a stack. SR-TTT (Swamynathan, 2026) adds a loss-gated attention cache to rescue exact recall. None of these combine TTT with a stack.

TRM (Jolicoeur-Martineau, 2025) is a tiny recursive model that revises its answer over deep recursion and beats large models on puzzles (ARC-AGI, Sudoku, mazes) — but it does no language modeling and has no stack or TTT. We borrow its recurrence as a backbone, not its task suite.

Transformers remain the baseline throughout. Every comparison in this paper is against a transformer trained at the same width on the same data. One honesty note on "matched": at the same width d=128, Candidate 85 has 1,025,450 parameters on WikiText-2 against the transformer's 693,121 — about 1.5x, because the stack and TTT machinery adds parameters. On WikiText-103 the gap is smaller (2,016,185 vs 1,683,856). We report exact counts in Section 5 so the reader can judge whether the wins are about architecture or size.

## 3. Method

Candidate 85 is the model we report. It has three columns feeding one language-modeling head: a recall column (two-hop associative reads plus one TTT fast-weight layer), a stack column (the discrete-action stack plus two scalar counters), and a parity column. The LM head reads the sum of the layer-normalized recall and stack columns. The counter/parity and reverse-copy heads exist in the architecture but are unused for language modeling; only the plain LM cross-entropy is trained on real text.

### 3.1 The stack: discrete actions trained by temperature annealing

At each step a small controller (a linear layer from the hidden state plus the pushed vector and counter features, hidden size 32) outputs logits for three actions: push, pop, no-op. The action weights are

> a = softmax(controller logits / τ),

and the stack updates as a convex combination of the three shifted stacks:

> S ← a_push · pushed + a_pop · popped + a_noop · S.

The temperature τ anneals from 1.0 to 0.1 over training on a cosine schedule, and evaluation uses τ = 0.1, so the action distribution is nearly one-hot at test time — the model must commit — but training stays differentiable throughout. There is no straight-through estimator and no REINFORCE. This is the sense in which the stack is "discrete-action" rather than soft: at evaluation the controller commits to one action, and the action-entropy diagnostic (mean entropy of the three-way softmax, max ln 3 ≈ 1.10 nats) measures how far it is from hedging. A fully hard variant — argmax action as a detached one-hot, no gradient through the choice — was tried as Candidate 79 and failed: the controller learned only 2 of 3 actions. So the annealed version is what we report, and its limits are part of the story.

Reading is peeking at the top of the stack (a 16-dimensional vector), not attending over the past. The stack holds at most 32 items. Two scalar counters run alongside it; parity is read through a periodic feature (cos(π·c₁) = (−1)^c₁), so small drift does not flip the answer.

### 3.2 Test-time training: a fast-weight layer with a slow state

The TTT layer is a linear fast weight W of size dk × dv = 32 × 32, updated once per 16-token chunk by a single analytic gradient step on the reconstruction loss ‖Wᵀk − v‖² over the chunk, where k and v are learned projections of the input. The inner-loop learning rate is itself a learned parameter (initialized at 0.1). After each chunk, the fast weight is consolidated into a slow delta-rule state (slow ← 0.9·slow + 0.1·W) and re-anchored halfway toward it (W ← 0.5·W + 0.5·slow). Reads come from the fast weight. The inner loop is differentiable (create_graph), so outer training learns a good inner learning rate, and it runs identically at test time — this is genuine test-time adaptation, not a training-only trick. Note the sizes: dk = dv = 32 and the chunk is 16 tokens at every model width. That fixed size is load-bearing for Section 6.

### 3.3 Backbone: TRM-style recurrence

The recall column's TRM layer revises its representation over r = 3 recurrent loops during training. The model is otherwise a single forward pass over the sequence (context window T = 128 characters). Hidden width d = 128 for the headline models, d = 192 for Candidate 88, d = 1536 for the scale-up runs.

### 3.4 Training recipe

All small models use the same recipe: AdamW, learning rate 2e-3, cosine schedule, batch 64, context 128 characters, 1,500 steps (3,000 for Candidates 88, 94, and the 99 probe; 12,000 for Candidate 97). No warmup. Character-level cross-entropy only, no auxiliary losses. The 99M runs kept this recipe unchanged — same learning rate, same batch — which matters for Section 6: the recipe was tuned at ~1M parameters and carried over untouched.

### 3.5 What does not scale with width

Every mechanism-capacity knob in Candidate 85 is width-independent, verified in the code: the TTT fast weight is 32×32 (1,024 parameters) at d = 64 and at d = 1536 alike; the stack controller's hidden size is 32; push_dim is 16; max_depth is 32; the chunk is 16 tokens. At d = 1536 the model is a ~99M-parameter trunk wrapped around the same toy-scale mechanisms that won at d = 128. Keep this in mind for Section 6.

## 4. Experiments

### 4.1 Exact-memory tasks

We test on three synthetic tasks, each with falsifiers that check the model is really doing the work and not exploiting a shortcut:

- **MQAR (multi-query associative recall):** recall values for keys seen earlier in a long list. Headline result is the 8-pair case; we also report a sweep to 64 pairs. The transformer baseline is about 47%.
- **Reverse-copy:** copy a sequence back in reverse, exactly.
- **Parity:** track parity over a sequence, at lengths 16, 32, and 64.

We also ran a falsifier study (Phase 19) that found the 128-pair recall test is mostly measuring the test, not the model: when keys collide with different values, no model can know which answer is right, so the ceiling is about 45%. We report recall at lengths where the test is fair, and we say so plainly.

### 4.2 Real text

- **WikiText-2:** small real-English corpus, the standard probe for whether a toy model generalizes past synthetic tasks. 10,929,707 training characters, 1,145,909 validation characters, 1,153-character vocabulary.
- **WikiText-103:** the larger step up, used for the preprint's main language-modeling numbers. 540,095,683 training characters, 5,008-character vocabulary.

Both are character-level. We report validation perplexity as the headline number and test perplexity alongside it wherever it was measured.

### 4.3 Baselines and ablations

Baselines are a same-width transformer and a TRM+TTT model without the stack, trained on the same data with the same recipe. Two different comparisons must not be confused:

- **Within-model ablation (the "stack is load-bearing" number):** the same Candidate 85 weights, evaluated with the stack read replaced by zeros. This is what the 3.7x–7.2x figures mean.
- **Cross-model comparison (the "beats TRM+TTT" number):** Candidate 85 against the separate TRM+TTT model, which has no stack by design. On WikiText-2 that gap is 2.26 vs 2.86 — a 1.26x difference, not an ablation. The two numbers answer different questions, and an earlier draft mixed them up.

## 5. Results

### 5.1 Exact memory

| Model | Width / seed | MQAR recall | Reverse-copy | Parity (16/32/64) |
|---|---|---|---|---|
| Transformer | d=64, 2000 steps | 46.7% | 80.3% | ~48.6% (chance) |
| Candidate 85 (seed 1) | d=64, 2000 steps | 89.8% | 100% | 100% |
| Candidate 85 (seed 2) | d=64, 2000 steps | 91.7% | 100% | 100% |
| Candidate 88 (bigger 85) | d=192, seed 1 | 90.7% | 100% | 100% |
| Candidate 93 (85 on WT-103) | d=128, seed 1 | 91.8% | 99.9% | 100% |

Candidate 93's joint guard is the cleanest single result: recall 91.8%, copy 99.9%, parity 100%, falsifier passed. Candidate 85 holds across both seeds, which is what makes us trust it: seed 1 at 89.8% recall, seed 2 at 91.7%, copy and parity at 100% both times.

For context, earlier candidates in the same family show the same pattern: Candidate 68-joint passed all three at once (89.2% recall, 99.3% copy, 100% parity) but only from one random start, and Candidate 81 passed at 91.7% recall with 100% copy and parity. Candidate 85 is the one that holds across seeds.

Notes on the transformer row: MQAR 46.7% is the run's established 2000-step baseline, used as the guard bar throughout (source result file to be re-located before submission — see open checks). Reverse-copy 80.3% and parity 48.6% are from standalone transformer runs at 1500 and 1000 steps, d=64; parity by length sits at 47.5–52.0%, i.e. chance.

### 5.2 Real text: WikiText-2 (character-level)

| Model | Params | Val ppl | Test ppl | Bits/char (val) |
|---|---|---|---|---|
| Transformer | 693,121 | 8.85 | 8.95 | 3.15 |
| TRM+TTT (no stack) | 643,458 | 2.86 | 2.94 | 1.52 |
| Candidate 85 | 1,025,450 | 2.26 | 2.34 | 1.18 |
| Candidate 88 (bigger 85) | 2,019,818 | 1.81 | 1.86 | 0.86 |

Lower is better. Candidate 85 predicts real English about 4x better than the same-width transformer by perplexity (3.15 → 1.18 bits per character), and Candidate 88, the bigger version of 85, improves on that again at 1.81. Note that 88 changed size and steps together (d=192, 3,000 steps, vs 85's d=128, 1,500 steps), so its improvement over 85 is confounded — see Section 6.

Within-model stack ablations on WikiText-2: zeroing the stack read in Candidate 85 raises validation perplexity from 2.26 to 10.03 (4.4x); in Candidate 88, from 1.81 to 7.63 (4.2x). That is the sense in which the stack is load-bearing on real text, not just on synthetic tasks. The cross-model gap to TRM+TTT (2.26 vs 2.86) is a different, smaller number and is not an ablation — see Section 4.3.

### 5.3 Real text: WikiText-103 (character-level)

| Model | Params | Val ppl | Test ppl | Bits/char (val) |
|---|---|---|---|---|
| Transformer (Candidate 91) | 1,683,856 | 9.13 | 9.22 | 3.19 |
| TRM+TTT (Candidate 92) | 1,634,193 | 2.76 | 2.81 | 1.47 |
| Candidate 85 (Candidate 93) | 2,016,185 | 2.28 | 2.31 | 1.19 |

Second-seed re-runs confirm the win: on seed 1, Candidate 85 scores 2.25 (test 2.27) against TRM+TTT's 3.01 (test 3.05); on seed 0 it was 2.28 against 2.76. Candidate 85 wins on both seeds. Its within-model stack ablation on WikiText-103 raises validation perplexity from 2.28 to 8.54 (3.7x; seed 1: 2.25 → 7.69, 3.4x).

## 6. Scaling: what happened at 99M parameters

Candidate 94 scaled Candidate 85 up to d=1536, about 98.6M parameters, roughly 50x the 2M model (96x the 1M WikiText-2 model). It finished on November 20, 2026 at validation perplexity 3.93 (test 4.08), against a 1.81 bar. It failed — worse than the smaller models, and worse than TRM+TTT at small scale.

The first hypothesis was undertraining: 94 got 3,000 training steps, the same budget as the 2M models, which works out to about 48x less training data per parameter. So Candidate 97 ran the same 99M model for 12,000 steps instead of 3,000, about 8.3 hours on a Tesla T4, changing only the step count. It finished on November 21, 2026 at validation perplexity 3.51 (test 3.66), against the same 1.81 bar. It failed too. Four times the training moved perplexity from 3.93 to 3.51. That slope is the key number: in log space it implies roughly 3000x more steps would be needed to reach 1.81. Steps alone cannot close the gap. Undertraining was part of the story, not the whole story, and we no longer present it as the explanation.

Two other things are true at 99M, and both point the same way. First, the scale curve is non-monotonic: 2.26 at d=128, 1.81 at d=192, then 3.93/3.51 at d=1536. Undertraining worsens smoothly; a cliff like this is the signature of a capacity limit being hit. Second, one of the two stack layers is dead at this size: in Candidate 97, layer 0 has mean depth 0.0 and a push rate of 0.023 (it pops more than it pushes and never accumulates), while layer 1 carries the stack at mean depth 15.03. The same failure appeared in Candidate 94 (layer 0 mean depth 0.014). The surviving stack is still load-bearing — zeroing it in Candidate 97 raises perplexity from 3.51 to 25.44 (7.2x) — but the mechanism is halved.

Our leading hypothesis, stated as a hypothesis, is a **capacity cliff**: the mechanisms that won at small scale do not grow with the model (Section 3.5). The TTT fast weight is 1,024 parameters inside a 99M-parameter model; the stack controller's hidden layer is 32 wide; the stack read is a 16-dimensional vector projected up into a 1536-dimensional trunk. At d=128 those mechanisms are large relative to the trunk; at d=1536 they are a rounding error, and the trunk cannot compensate because the memory devices are capped. The layer-0 death fits the same story: its 16-dimensional read in a 1536-dimensional trunk is too small a signal for the loss to keep alive, so its controller drifts to no-op/pop.

Two honest caveats. First, the 1.81 bar itself is confounded: Candidate 88 changed size and steps together (d=192, 3,000 steps) against 85's d=128 and 1,500 steps, so the d=128 → d=192 improvement mixes two changes. Second, there is still no matched ~99M transformer baseline in this run, so "Candidate 85 fails at scale" and "everything fails at scale under this recipe" are not yet separated. A recipe retune at 99M (Candidate 100) is the control for the second caveat.

The planned test of the capacity-cliff hypothesis is Candidate 99 (mechanism-width scaling: fast-weight dimensions, controller width, and push dimension scaled with d), not yet run. Its falsifier is fixed in advance: a d=192 probe must beat 88's 1.81 under 88's exact recipe, and a d=1536 run must beat 97's 3.51 and revive layer-0 mean depth above 2.0. If it fails, the hypothesis is wrong and the failure is elsewhere. We do not claim the hypothesis as a result.

So Section 6 says it plainly: the scaling claim stays at small scale until a width-scaled run, a retuned run, or a matched 99M transformer baseline shows otherwise.

## 7. Limitations

- **Scale.** The main results are at about 1M parameters on WikiText-2 (2M on WikiText-103). That is toy scale. Nothing here proves the advantage holds at 100M or 1B parameters, and the 99M attempt failed. That is exactly what the grant plan is for.
- **The scale failure is unexplained, not just unrun.** Candidate 97 killed the steps-alone story. The capacity-cliff hypothesis in Section 6 is untested until Candidate 99 runs.
- **Width-independent mechanisms.** The TTT fast weight, stack controller, push dimension, and chunk size are all fixed while the trunk grows 12x. Any scale claim has to fix that first.
- **No matched 99M baseline.** Without a ~99M transformer trained under the same recipe, the scale-up failure cannot be attributed to this architecture specifically.
- **Training recipe.** The recipe was tuned for small models and carried unchanged to 99M. The 99M failure shows the recipe does not transfer unchanged, and the fix first tried (more steps, Candidate 97) did not close the gap.
- **One dead stack layer at 99M.** Worth investigating before any bigger run, since a stack that partly dies at scale is a real risk.
- **Character-level only.** All language-modeling numbers are character-level perplexity on WikiText. We do not report word-level or subword perplexity, and the models have not been tested on standard word-level benchmarks.
- **Parameter counts are same-width, not equal.** At d=128 Candidate 85 has ~1.5x the transformer's parameters on WikiText-2. The wins are real, but they are not wins at exactly equal parameter count.
- **MQAR at 128 pairs.** The test itself caps out around 45% there because of key collisions, so we do not report 128-pair recall as a model result.
- **Single lab, small team.** This work was done by a high-school student and a collaborator with shared compute, not a lab. The results are real, but independent replication is welcome and we will share code and configs.

## 8. Future work

If the preprint lands a sponsor and compute: first, run the tests that decide the scale question — Candidate 99 (mechanism-width scaling) and Candidate 100 (recipe retune at 99M with a matched ~99M transformer baseline). Then scale the same model to 50M, 100M, then 1B parameters on FineWeb, testing whether the advantage holds at each step, with the training recipe re-tuned at each size. Investigate the dead stack layer at 99M. Test longer contexts, where exact memory should matter most. The adaptation line also has one surviving idea: eval-only adaptation on the LM leg, on the chunk's own hard tokens only (Candidate 102), after the read-side adaptation line was closed.

## 9. Conclusion

A discrete-action stack plus test-time training on a recurrent backbone beats a same-width transformer on exact recall and on real English, at small scale, across two seeds, with within-model ablations proving the stack does the work. The 99M scale-up failed twice — at 3.93 after 3,000 steps and at 3.51 after 12,000 steps, against a 1.81 bar — so undertraining alone does not explain it, and the leading hypothesis is a capacity cliff in the width-independent mechanisms. We publish this as a preprint to put the combination on the record, including the failure, and to find collaborators and compute to test it at real scale.

## References

- Yogatama, D., Miao, Y., Melis, G., Ling, W., Kuncoro, A., Dyer, C., & Blunsom, P. (2018). Memory architectures in recurrent neural network language models. ICLR 2018. https://openreview.net/pdf/8218b6c1408de91e74934504ce1e4e756ff68024.pdf
- Joulin, A., & Mikolov, T. (2015). Inferring algorithmic patterns with stack-augmented recurrent nets. NeurIPS 2015. arXiv:1503.01007.
- Grefenstette, E., Hermann, K. M., Suleyman, M., & Blunsom, P. (2015). Learning to transduce with unbounded memory. NeurIPS 2015. arXiv:1506.02516.
- Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing Machines. arXiv:1410.5401. [Verify before submission.]
- Graves, A., Wayne, G., Reynolds, M., et al. (2016). Hybrid computing using a neural network with dynamic external memory. Nature, 538, 471–476. [Verify before submission.]
- Hao, Y., et al. (2018). Context-free transductions with neural stacks. arXiv:1809.02836.
- Stogin, J., et al. (2020). A provably stable neural network Turing machine. arXiv:2006.03651.
- Murty, S., Sharma, P., Andreas, J., & Manning, C. D. (2023). Pushdown layers: Encoding recursive structure in transformer language models. arXiv:2310.19089.
- DuSell, B., & Cotterell, R. (2025). Bearing syntactic fruit with stack-augmented neural networks. arXiv:2511.03547.
- Zhang, et al. (2025). StackTrans: From large language model to large pushdown automata model. arXiv:2507.15343.
- Sun, Y., et al. (2023). Learning to (learn at test time): RNNs with expressive hidden states. arXiv:2310.13807.
- Sun, Y., et al. (2024). Learning to (learn at test time): RNNs with expressive hidden states. arXiv:2407.04620.
- Behrouz, A., Zhong, P., & Mirrokni, V. (2024). Titans: Learning to memorize at test time. arXiv:2501.00663.
- Swamynathan, S. (2026). SR-TTT: Surprisal-aware residual test-time training. arXiv:2603.06642.
- Jolicoeur-Martineau, A. (2025). Less is more: Recursive reasoning with tiny networks (TRM). arXiv:2510.04871.
- Arora, S., et al. (2023). Zoology: Measuring and improving recall in efficient language models (MQAR). arXiv:2312.04927.
- Chen, et al. (2020). NeSS: Neural stack... [Full citation to verify before submission — arXiv:2008.06662 per the prior-art check.]

## Appendix A. Candidate lineage (internal)

| Candidate | What it is | Key result |
|---|---|---|
| 68-joint | Stack + joint tasks | 89.2% recall, 99.3% copy, 100% parity; seed 1 only |
| 81 | Stack family | MQAR 91.7%, copy/parity 100%; WikiText-2 4.69 |
| 85 | The paper's model | WT-2 2.26, WT-103 2.28, joint guard 89.8–91.8% recall across seeds |
| 88 | Bigger 85 | WT-2 1.81, joint 90.7% recall, 100% copy/parity |
| 93 | 85 on WT-103 | WT-103 2.28, joint 91.8% recall, 99.9% copy, 100% parity |
| 94 | 85 at 99M, 3k steps | 3.93 val / 4.08 test, failed bar; undertrained per parameter |
| 97 | 85 at 99M, 12k steps | 3.51 val / 3.66 test, failed bar; 4x steps only bought 3.93 → 3.51; layer 0 dead |

---

## Open checks before this draft goes anywhere (not part of the paper)

1. **Candidate 97 result — DONE, filled in Section 6 on November 21, 2026.** 3.51 val / 3.66 test against the 1.81 bar: failed. Thomas was told the moment it landed.
2. **WikiText-2 number for Candidate 85: 2.26 vs 2.35 — RESOLVED November 21, 2026.** 2.26 is validation perplexity, 2.34 (rounded to 2.35 in the earlier note) is test perplexity, both from results/torch-comp85-charlm-d128-wt2.json. The paper now reports both.
3. **WikiText-103 test perplexity for Candidate 93 — DONE.** Seed 0: test 2.31 (val 2.28); seed 1: test 2.27 (val 2.25). From results/torch-comp85-charlm-d128-wt103.json and torch-comp85-charlm-d128-seed1-wt103.json.
4. **Full citations.** Most references now carry arXiv IDs from the Nov 20 prior-art check. Still to verify before submission: Graves et al. 2014 (arXiv:1410.5401) and 2016 (Nature 538), and the full NeSS citation. Yogatama, Arora/Zoology, StackTrans, Sun (TTT), TRM are verified from the prior-art check.
5. **Author list.** Confirm whether Andrew is a co-author and what affiliation to list. Thomas handles the arXiv account, endorsement, and submission himself.
6. **Endorsement.** Needs a sponsoring lab respondent who is arXiv-published in cs.LG/cs.CL. Lab shortlist is ready (Manning, Andreas, Ré, Yu Sun); nothing goes to any lab until the preprint is live.
7. **Re-run the prior-art check right before submitting,** per the agreed plan.
8. **Transformer MQAR baseline 46.7% — source result file not located.** The figure is the run's established 2000-step baseline, used as the guard bar in Matrices 18/21/31, but no matching result JSON was found on November 21, 2026 (nearest files: d=128/2000 steps at 64.9%, d=64/6000 steps at 58.2%). Locate the source file or re-run the baseline before submission.
9. **Candidate 52 lineage row dropped** in this revision: its numbers (90.4% / 91.9%) could not be traced to a result JSON on November 21, 2026. Do not re-add without a source file.
10. **Candidate 99 (mechanism-width scaling) not yet run.** Section 6 states its falsifier as a planned test only. Do not present it as a result.
11. **Bits-per-character figures are derived** from validation loss (loss / ln 2), not independently measured. Spot-check before submission.
