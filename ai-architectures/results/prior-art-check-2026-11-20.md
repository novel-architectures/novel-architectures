# Prior-art / novelty check — 2026-11-20

Question: has anyone already published what Candidate 85 is?
Checked against: arXiv (exact-phrase searches + direct ID reads), OpenAlex,
and targeted web searches. Searches run 2026-11-20 ~09:55–10:10 EST.

Our claims under check (from results/verification-2026-11-20.md):
- 85 = hard/discrete pushdown stack (81) + test-time training (TTT/FastWeight-style
  inner-loop updates) on a TRM-style recurrent backbone.
- At matched params (~693k, d=100–128) beats a small transformer on WikiText-2
  char-LM (val ppl ~2.35 vs ~8.85) and WikiText-103 (2.28 vs 9.13).
- Passes exact-memory tests the transformer fails: MQAR ~90% (transformer ~47%),
  reverse-copy ~100%, parity 100% at 16/32/64.
- Ablations: stack-kill craters ppl 3–6x; read/stack/register ablations each kill
  only their own exact test (double dissociation).

## Verdict: NOVEL as a combination — not already done

No published work found combines (a) a hard/discrete stack, (b) test-time
training, and (c) a TRM-style recurrent backbone, and none makes the
matched-parameter win over a transformer on WikiText with the joint
MQAR + reverse-copy + parity test suite. Every individual ingredient is
published, and one of our claims in its *general* form is already covered
(see "Already covered" below) — the writeup must cite the priors and frame
the contribution as the combination plus the mechanistic ablation evidence.

## Closest prior works

1. **StackTrans: From Large Language Model to Large Pushdown Automata Model**
   — Zhang, Li, Li, Zhang, Dong, Li, Xu, Jin (2025), arXiv:2507.15343.
   https://arxiv.org/abs/2507.15343
   Closest overall: stacks inside a transformer LM, beats transformers, scaled
   360M–7B, StackTrans-360M beats 2–3x larger open LLMs.
   Differs: stack is *differentiable/soft* (learned push/pop weights over hidden
   states), not a hard discrete stack; no TTT; no TRM backbone; no MQAR /
   copy / parity tests; 360M+ scale, not ~1M params.

2. **Memory Architectures in Recurrent Neural Network Language Models**
   — Yogatama, Miao, Melis, Ling, Kuncoro, Dyer, Blunsom (ICLR 2018).
   https://openreview.net/pdf/8218b6c1408de91e74934504ce1e4e756ff68024.pdf
   Closest prior for the "stack helps LM perplexity" claim: stack-augmented
   RNN LMs beat LSTM and attention-augmented LSTM at comparable parameter
   counts on Penn Treebank and WikiText-2 (word-level).
   Differs: *continuous (soft)* stack; RNN backbone, no transformer baseline;
   word-level, larger models; no TTT; no exact-memory tests. This is the one
   prior that covers our headline claim in general form — cite it and do not
   claim "stacks improve LMs" as new.

3. **Pushdown Layers: Encoding Recursive Structure in Transformer Language Models**
   — Murty, Sharma, Andreas, Manning (2023), arXiv:2310.19089.
   https://arxiv.org/abs/2310.19089
   A stack tape tracks estimated parse depth and softly modulates attention;
   3–5x more sample-efficient syntactic generalization; GPT-2-medium finetuned
   on auto-parsed WikiText-103 improves GLUE.
   Differs: stack is a *soft attention modulation*, not a memory the model
   reads/writes; needs silver constituency parses as supervision; no TTT;
   no hard stack; no exact-memory tests.

4. **Bearing Syntactic Fruit with Stack-Augmented Neural Networks**
   — DuSell & Cotterell (2025), arXiv:2511.03547.
   https://arxiv.org/abs/2511.03547
   Transformer/RNN/LSTM augmented with two stack styles (one nondeterministic);
   first stack models to generalize human-like on hierarchical-syntax tasks
   trained only on surface forms.
   Differs: synthetic hierarchical-generalization tasks only; no LM perplexity
   at matched params, no WikiText, no TTT, no MQAR/copy/parity.

5. **Learning to (Learn at Test Time): RNNs with Expressive Hidden States**
   — Sun et al. (2024), arXiv:2407.04620 (and Sun et al. 2023, arXiv:2310.13807).
   https://arxiv.org/abs/2407.04620
   The TTT original: hidden state is itself a model updated by self-supervised
   learning at test time; TTT-Linear/MLP at 125M–1.3B vs Transformer and Mamba.
   Differs: no stack of any kind; the TTT memory is a fast-weight MLP/linear
   model, not a pushdown store; large scale, long-context perplexity only.

6. **Titans: Learning to Memorize at Test Time** — Behrouz, Zhong, Mirrokni
   (2024), arXiv:2501.00663. https://arxiv.org/abs/2501.00663
   Closest TTT hybrid: a neural long-term memory module that memorizes at test
   time alongside attention (short-term memory); beats Transformers and linear
   RNNs on LM, reasoning, genomics, time series; 2M+ context needle tests.
   Differs: memory is a learned neural module with gating, not a stack; no
   discrete push/pop; no TRM backbone; no MQAR/copy/parity joint suite;
   100M+ scale.

7. **Less is More: Recursive Reasoning with Tiny Networks (TRM)**
   — Jolicoeur-Martineau (2025), arXiv:2510.04871.
   https://arxiv.org/abs/2510.04871
   The TRM backbone we build on: single tiny network, deep recursion,
   7M params, beats LLMs on ARC-AGI-1 (45%), Sudoku, mazes.
   Differs: puzzle/reasoning tasks only; no stack, no TTT, no language
   modeling, no transformer comparison on WikiText.

8. **SR-TTT: Surprisal-Aware Residual Test-Time Training** — Swamynathan (2026),
   arXiv:2603.06642. https://arxiv.org/abs/2603.06642
   TTT backbone + loss-gated sparse residual attention cache to rescue exact
   recall in infinite-context models.
   Differs: the second memory is exact *attention*, not a stack; no discrete
   stack; vision/long-context focus, not a small matched-param LM claim.

Related but further away: Stogin et al. (2020, arXiv:2006.03651) neural
pushdown automata — theory only, stability proofs, no LM experiments;
Hao et al. (2018, arXiv:1809.02836) stack RNNs on synthetic reversal/Dyck/XOR
tasks; "Zoology" (Arora et al. 2023, arXiv:2312.04927) — the MQAR benchmark
itself, not a competing model; cite it as the benchmark source.

## Already covered — claims to reframe, not claim as new

- **"A stack improves language-model perplexity over a comparable baseline."**
  Covered in general form by Yogatama et al. 2018 (vs LSTM, word-level
  WikiText-2) and by StackTrans 2025 (vs transformer, 360M+). Our specific
  instance — hard discrete stack, char-level, ~693k params, vs a transformer,
  2.35 vs 8.85 val ppl — is not published, but the writeup must cite both
  and present ours as a small-scale, hard-stack, transformer-beating instance,
  not the discovery that stacks help LMs.
- **The MQAR task itself** is Arora et al.'s (Zoology, 2023). We use it; we
  did not invent it. Cite it.

## Not found anywhere (our novel claims)

- Hard/discrete pushdown stack + TTT fast-weight memory + TRM-style recurrence
  in a single model. Two targeted searches ("discrete stack test-time
  training hybrid", "test-time training stack memory hybrid") returned no
  such combination; all TTT hybrids found pair TTT with attention, not a stack.
- A matched-parameter win over a transformer on WikiText-2/103 at ~1M params
  with a joint exact-memory suite (MQAR ~90%, reverse-copy ~100%, parity 100%).
- The double-dissociation ablation evidence: read/stack/register ablations
  each moving only their own exact test to chance.

## Caveats for the writeup

- Search method: arXiv exact-phrase search (newest first), OpenAlex phrase
  search, and web search. Exact-phrase search can miss papers that describe
  the same idea in different words; a full-text / Semantic Scholar sweep
  before submission would strengthen this.
- The field moves fast: StackTrans is July 2025, DuSell & Cotterell Nov 2025,
  SR-TTT March 2026. Re-run this check close to submission time.
- Our numbers are toy-scale (1500–3000 steps, ~1–2M params, char-level
  WikiText). StackTrans already shows stacks help at 360M–7B, which supports
  the direction but also means the scale-up is where the claim becomes
  load-bearing — and where prior art is densest.
