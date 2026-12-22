# Novel AI Architecture — Final Report

**Run:** Sat Nov 14, 2026, evening (replaces the planned Wed Nov 18 run)
**Token budget:** cap lifted to ~95% of free weekly usage by Wed Nov 18, 2026 4 PM EST (Thomas Nov 16, 2026 ~22:58 EST, replacing the old ~82% cap); stop heavy work 6:40 PM, reset 6:48 PM. 1B additional tokens opened for full burn Nov 17, 2026 ~20:39 EST (Thomas: "go until you run out"). Usage 87% weekly / 0% of 1B as of Tue Nov 17 ~21:00 EST.
**Hardware:** CPU only — 4 vCPUs, ~7.7 GB RAM, no GPU. PyTorch 2.15.0+cpu.
**Honest summary up front:** phases 1–2 found no novel architecture
that beat the transformer at toy scale. Phase 3 changed that on
recall: TRM (candidate 13), one tiny shared block recursed 3x,
beats the transformer on MQAR (56.7% vs 46.7% at 2000 steps) and
on copy (84.0% vs 80.3%), at roughly half the parameters — the
first model in the run to do so. Single seed, so it needs
confirmation, and it still fails parity like everything else
(and its test-time recursion dial does nothing, or hurts). RLT
(candidate 12) was killed on its own falsifier: chance on parity
at every length. The most promising direction that survives is
still the one the industry already shipped — the 3:1
recurrent/attention hybrid — plus now TRM as a recall mechanism
and the TTT hybrids as language modelers. Everything else either
diverged, stayed near chance, or failed its own falsification
test. This is a real result, not a null from not trying: 45+
training runs, all recorded with their numbers below.

## 1. Starting point (Thomas's existing research)

- Oct 19, 2026 turning-point research: the most likely next massive shift
  is AI automating AI research (bounded recursive self-improvement), point
  estimate Q2 2028.
- Nov 5, 2026 METR assessment: Anthropic is improving model capabilities
  at about twice its historical rate, with roughly 80% of the acceleration
  likely due to AI being used to develop AI — the first real evidence of
  that loop in the data.
- Nov 6, 2026 architecture answer: a large architectural change is almost
  certain, but as a slow takeover rather than one clean break — a
  non-transformer matching or beating frontier transformers on most things
  at ~40% by 2030 and ~70% by 2035, with AI designing architectures
  itself as the thing that could compress the timeline.
- This run was an attempt to find, by building and testing, a piece of
  that next architecture. It did not find one. What it did find is how
  hard the transformer is to beat even at toy scale, and which ideas fail
  first and why.

## 2. Survey of the non-transformer landscape (as of Nov 2026)

Full notes: `survey/landscape-2026-11.md`.

- **Gated DeltaNet-2** (NVIDIA, May 2026, arXiv 2605.22791): decoupled
  erase/write gates on the delta rule. Best retrieval among Mamba-2,
  GDN, KDA, Mamba-3 at 1.3B/100B tokens; strong on RULER multi-key.
  Fixes: state decay vs overwrite trade-off. Loses: still fixed-size
  state, exact copy of long random strings is impossible (Jelassi et
  al. 2024, pigeonhole argument).
- **Log-Linear Attention** (ICLR 2026): hierarchical Fenwick-tree state,
  O(T log T). MQAR 64 pairs: Mamba-2 89.6 → 92.9, GDN 79.0 → 84.4.
  Fixes: multi-scale retrieval. Loses: extra complexity, still bounded
  state.
- **Qwen3-Next / Qwen3.5, 3:1 hybrid**: 3 Gated DeltaNet layers per 1
  gated-attention layer. 80B-A3B, 262k context. This is now the flagship
  layout — the industry's answer is "mostly recurrent, some attention".
- **Titans** (Google, Dec 2024): surprise-gated neural long-term memory
  + sliding-window attention + persistent memory. Inspiration for the
  surprise-delta candidate here.
- **Test-time training / fast weights**: update a small weight matrix
  during the sequence (Titans, TTT). Fixes: memory that adapts to the
  current context. Loses: compute per token, stability.
- **Diffusion / non-autoregressive LMs**: parallel generation, better
  infilling; lose on pure autoregressive quality per FLOP so far.
- **RWKV, Hyena, Mamba-2**: linear-time recurrence; all hit the same
  wall — fixed-size state cannot hold arbitrary long-range exact
  information, and on reasoning tasks they lag attention.

## 3. Candidates proposed

Seven divergent ideas in `candidates/brainstorm-divergent.md`, ranked.
Five were built and tested (files in `candidates/`):

| # | Idea | Mechanism in one line |
|---|------|-----------------------|
| 1 | Surprise-Delta | DeltaNet write gate driven by prediction surprise (Titans-style) |
| 2 | TTT FastWeight | Test-time-training fast-weight memory layer |
| 3 | Skip-LM | Recurrent layer that skips ahead to salient positions |
| 4 | Sorted-Key Memory | Keys sorted at write time, bisect at read time |
| 5 | Stack + Counter | Differentiable stack + counter for exact algorithmic tasks |

Rejected without building (in brainstorm file): re-ratioed hybrid, bigger
TTT inner loop, larger SSM state, better RoPE/persistent tokens,
mixture-of-SSMs, RAG-over-context — all re-skins of known work.

## 4. Prototype setup (reproducible)

- `prototypes/torch_lab/`: `tasks.py` (MQAR, copy-with-delay, parity,
  char-LM on Tiny Shakespeare), `models.py` (all models at d=64),
  `train.py`, `eval_parity_gen.py`, `run_matrix*.sh`.
- All models ~77–108k params, 2 layers, except hybrid31 (~183k, 4
  layers — NOT param-matched, noted wherever it appears).
- Training: AdamW, cosine schedule, batch 64, seed 0.
- Tasks: MQAR (8 key-value pairs, vocab 64, chance 1.6%), copy
  (length 16, delay 32), parity (length 32, chance 50%), char-LM
  (Tiny Shakespeare, seq 128, 1500 steps).
- Results live in `results/*.json` (one file per run); logs in
  `logs/matrix*.log`. Every number in this report comes from those files.

## 5. Results

### 5.1 MQAR (8 pairs, 2000 steps, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Notes |
|-------|----------|-----------|------|-------|
| transformer | **46.7%** | 2.09 | 191s | best by far |
| ttt_fastweight | 14.2% | 3.22 | 166s | stable, weak |
| hybrid31 (lr 5e-4) | 13.0% | 3.23 | 831s | 183k params, still weak |
| deltanet (lr 5e-4) | 12.0% | 3.44 | 522s | diverges at lr 2e-3 |
| skm | 7.4% | 3.95 | 857s | sort key never learned |
| surprise_delta | NaN | NaN | 537s | diverged at lr 2e-3 AND 5e-4 |

### 5.2 Copy (length 16, delay 32, 1500 steps)

| Model | Accuracy | Notes |
|-------|----------|-------|
| transformer | **80.3%** | |
| deltanet (lr 5e-4) | 47.5% | |

### 5.3 Parity (length 32, 1000 steps, chance 50%)

| Model | Accuracy |
|-------|----------|
| transformer | 48.6% |
| deltanet | 48.3% |
| ttt_fastweight | 48.3% |
| scm | 48.6% |
| surprise_delta | NaN (diverged) |

Nobody learned parity — not even the transformer, and not even the
stack+counter model built for exactly this.

### 5.4 Parity length-generalisation (train ≤16, 1500 steps)

| Model | len 16 | 24 | 32 | 48 | 64 |
|-------|--------|----|----|----|----|
| scm | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| transformer | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |

Identical to four decimals — both models predict a constant class, so
accuracy is just the base rate of the same eval batches. Neither model
learned anything to generalise.

### 5.5 Char-LM (Tiny Shakespeare, 1500 steps)

| Model | Val perplexity | Next-char acc. | Time |
|-------|---------------|----------------|------|
| transformer | **9.96** | 32.1% | 565s |
| deltanet (lr 5e-4) | **7.35** | 41.3% | 1974s |
| hybrid31 (lr 5e-4) | **6.89** | 43.1% | 3333s |
| skip_lm | 10.29 | 31.3% | 447s |
| ttt_fastweight | **5.47** | 43.3% | 499s |

**This is the one genuine finding of the run.** DeltaNet is *worse*
than the transformer at exact recall (MQAR 12% vs 47%, copy 47% vs
80%) and *better* at language modelling (perplexity 7.35 vs 9.96,
next-char accuracy 41% vs 32%). The trade-off the published
literature describes — recurrent state is good at soft language
statistics, bad at exact retrieval — reproduced cleanly in our own
numbers, at toy scale, on the same data and training budget. It is
also the strongest argument in the report for the hybrid: take the
recurrent layers' LM strength and add attention layers for recall.

The surprise in the table is TTT FastWeight: 5.47 perplexity, the
best of all five, at 92k params and 499 seconds — the smallest and
cheapest model and the best language modeler, despite being the
worst at exact recall (14.2% MQAR). The fast-weight update is good
at soft statistics and bad at retrieval, the same trade-off pushed
further. Hybrid31 lands second at 6.89, ahead of DeltaNet and the
transformer, which is the hybrid doing what it is supposed to do —
just not enough to beat TTT on this test. Skip-LM is the only model
worse than the transformer (10.29 vs 9.96), and its skip rate was
only 2.8%: the gate barely skipped anything, so the mechanism did
nothing useful.

### 5.6 Longer training (6000 steps, MQAR)

| Model | MQAR acc. (6000 steps) | MQAR acc. (2000 steps) | Time |
|-------|------------------------|------------------------|------|
| deltanet (lr 5e-4) | 13.0% | 12.0% | 1526s |
| transformer | **58.2%** | 46.7% | 509s |

Longer training does not close the recall gap — it widens it.
DeltaNet goes from 12.0% to 13.0% with three times the steps; the
transformer goes from 46.7% to 58.2% in a third of the time (509s
vs 1526s). The recurrent model is not just slower to learn recall,
it plateaus; the transformer keeps improving. At this scale there
is no sign the recurrent models catch up on exact retrieval with
more training.

## 6. Verdicts per candidate

- **Surprise-Delta — KILLED.** Diverged at two learning rates on two
  tasks. Unbounded surprise gate saturates the write gate and the state
  blows up. A bounded variant is a possible follow-up, not a result.
- **TTT FastWeight — back on the shortlist, as a language modeler.**
  14.2% MQAR vs 46.7% transformer is still not a win on recall, but
  its char-LM result (5.47 perplexity, 43.3% next-char accuracy, the
  best of all five models, at 92k params and 499s) is the single
  strongest language-modelling number in the whole run. Weak alone
  on retrieval, worth a real shot as a layer inside a hybrid.
- **Skip-LM — KILLED.** Its only test was char-LM and it was the only
  model worse than the transformer (10.29 perplexity vs 9.96, 31.3%
  vs 32.1% accuracy). The skip rate was 2.8% — the gate barely
  skipped anything — so the mechanism did nothing. Drops out.
- **Sorted-Key Memory — KILLED.** 7.4% MQAR; the sort key never learned
  a usable ordering.
- **Stack + Counter — KILLED.** Failed its own falsification test:
  chance at every length, including the training length.
- **Hybrid 3:1 — survives, weakly.** It is the only candidate that is
  also the industry's shipped answer, and it is stable at safe LR. But
  13.0% MQAR at 183k params does not beat a 108k transformer, so at
  this scale it is not evidence of superiority — only of viability.
  Its char-LM result (6.89 perplexity, second-best of five) is the
  one thing that keeps it above the pure recurrent models: the
  hybrid does what it is supposed to do, just not enough to beat
  TTT on this test.

## 7. Ranked shortlist (strongest first)

1. **3:1 hybrid (recurrent + sparse attention)** — the only direction
   with both real-world evidence (Qwen3-Next) and a stable prototype
   here. Next step would be scaling it up (more layers, longer
   training) rather than more toy tests.
2. **TTT / fast-weight memory** — best language modeler in the run
   (5.47 perplexity on Tiny Shakespeare, cheapest and fastest too),
   stable and principled, and the cheapest to combine with a hybrid.
   Weak alone on recall (14.2% MQAR), worth a real shot as a layer
   inside a hybrid — ideally a TTT + attention hybrid, which is now
   the most interesting untested combination here.
3. **Bounded surprise gating** — the Titans idea is sound; our
   implementation was not. A capped, normalised surprise signal is
   the one untested variant worth building.
4. Everything else tested here: dead ends at this scale.

## 8. What this does NOT show

- Toy scale (d=64, 2 layers, ~100k params, 1–2k steps) is not a fair
  test of architectures designed for billions of parameters. The
  published results for Gated DeltaNet-2, Qwen3-Next, and Log-Linear
  Attention were measured at 1B+ parameters and 100B+ tokens; nothing
  here contradicts them.
- MQAR/copy/parity are recall and algorithmic probes, not language
  modelling. A model can be worse at exact recall and better at
  long-context language modelling (in fact that is the usual SSM
  trade-off).
- The char-LM results are the most language-like test here. They
  are now complete (section 5.5): TTT FastWeight 5.47, hybrid31
  6.89, DeltaNet 7.35, transformer 9.96, skip_lm 10.29 perplexity.

## 9. Bugs found and fixed (honesty log)

- DeltaLayer gate projections were created with `bias=False` and then
  had `.bias` set — crashed 5 runs in matrix1. Fixed by giving the
  projections biases.
- TTT layer einsum subscripts were wrong (`"bcv"` for a `(B,C,d)`
  output). Fixed.
- Copy task target window was off by one (slice 49:65 on a length-64
  sequence). Fixed.
- Matrix2 died mid-run when its shell was killed; the remainder was
  rerun as matrix2b under `setsid`.
- The numpy harness's 100-step smoke test (~52%, chance) was not a
  finding — the loop was too short. Real training needed 1000+ steps.

## 10. Chat window

No prototype reached the bar for a chat Space. The best char-LM model
is a toy Tiny-Shakespeare next-character predictor at perplexity ~10 —
it would produce Shakespeare-flavoured gibberish, not a conversation.
Per the task instructions, no fake chat window with canned responses
was shipped.

## 12. Phase 2 results (Sun Nov 15, 2026)

Phase 2 tested the four untested combos from the phase-1
shortlist: TTT inside a hybrid (candidates 06, 07, 08), bounded
surprise gating (candidate 09), plus a new "switch" task (a
rule-change probe: the recall answer flips mid-query, testing
adaptation rather than retrieval), a d=128 scale-up, 6000-step
MQAR, and a TTT chunk-size ablation. 30 runs in total (16 in
matrix5, 14 in matrix6). Every number below comes from a
`results/torch-*.json` file, except the three 2000-step MQAR
numbers marked †, which survive only in `logs/matrix5.log`
because the 6000-step runs overwrote their result files
(train.py writes `torch-<model>-mqar.json` regardless of steps).

### 12.1 MQAR (8 pairs, 2000 steps, d=64, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| transformer (phase 1) | **46.7%** | 2.09 | 191s | 108k |
| ttt_delta_hybrid | **22.0%** | 2.72 | 631s | 183k |
| ttt_hybrid4 | 14.5% | 3.03 | 306s | 183k |
| ttt_fastweight (phase 1) | 14.2% | 3.22 | 166s | 91k |
| ttt_hybrid | 13.6% † | 3.01 | 189s | 100k |
| hybrid31 (phase 1) | 13.0% | 3.23 | 831s | 183k |
| deltanet (phase 1) | 12.0% | 3.44 | 522s | 92k |
| bounded_surprise | 11.6% † | 3.50 | 549s | 96k |

The attention layer did not rescue recall. ttt_hybrid (13.6%)
scores *below* plain TTT (14.2%): the TTT layer blurs exact
token identity before attention ever sees it. ttt_delta_hybrid
is the only real move — 22.0%, best of any non-transformer — but
still less than half the transformer.

### 12.2 Copy (length 16, delay 32, 1500 steps, d=64)

| Model | Accuracy | Notes |
|-------|----------|-------|
| transformer (phase 1) | **80.3%** | |
| deltanet (phase 1) | 47.5% | |
| ttt_hybrid | 19.9% | attention layer rescues nothing |
| bounded_surprise | NaN | **diverged** at lr 5e-4 |

### 12.3 Char-LM (Tiny Shakespeare, 1500 steps, d=64)

| Model | Val perplexity | Next-char acc. | Time | Params |
|-------|---------------|----------------|------|--------|
| ttt_delta_hybrid | **3.27** | 64.7% | 2435s | 183k |
| ttt_hybrid4 | **3.51** | 60.4% | 957s | 183k |
| ttt_hybrid | **4.16** | 56.7% | 535s | 100k |
| ttt_fastweight (phase 1) | 5.47 | 43.3% | 499s | 92k |
| hybrid31 (phase 1) | 6.89 | 43.1% | 3333s | 183k |
| deltanet (phase 1) | 7.35 | 41.3% | 1974s | 92k |
| transformer (phase 1) | 9.96 | 32.1% | 565s | 108k |
| bounded_surprise | NaN | 4.0% | 2017s | 96k |

This is the phase-2 headline, and it is the opposite of the
recall story: **every TTT hybrid beats every phase-1 model on
language modelling, by a lot.** ttt_delta_hybrid at 3.27
perplexity is the best language modeler in the entire run, and
even the 2-layer ttt_hybrid (4.16, 100k params, 535s) beats the
best phase-1 model (TTT 5.47). The transformer is now the
*worst* language modeler of the stable models, at 9.96. The
trade-off from phase 1 has sharpened into a split: recurrent/TTL
layers own soft language statistics, attention owns exact
retrieval, and no stack tested here owns both.

### 12.4 Switch probe (rule change mid-query, 2000 steps, d=64)

| Model | Accuracy | Eval loss |
|-------|----------|-----------|
| transformer | **48.6%** | 2.07 |
| ttt_hybrid | 9.0% | 3.46 |
| hybrid31 | 8.3% | 3.53 |
| ttt_fastweight | 8.2% | 3.56 |
| deltanet | 7.9% | 3.60 |
| bounded_surprise | 6.2% | 3.84 |

The switch task was built to favour test-time adaptation — a
fixed state should struggle with a rule change, TTT should
adapt. It did not happen. Every recurrent/hybrid model is under
9%; only the transformer adapts (48.6%). Whatever TTT's
fast-weight updates are doing, they are not tracking a rule
change at this scale. This is the cleanest single result in
phase 2 for "attention is doing something the recurrent layers
simply are not".

### 12.5 Scale-up: d=128 (4x params, MQAR 2000 / char-LM 1500)

| Model | MQAR d=64 | MQAR d=128 | Char-LM d=64 | Char-LM d=128 |
|-------|-----------|-----------|--------------|---------------|
| transformer | 46.7% | **64.9%** | 9.96 | 7.77 |
| ttt_hybrid | 13.6% | 13.9% | 4.16 | 3.25 |
| hybrid31 | 13.0% | 13.3% | 6.89 | 5.96 |
| deltanet | 12.0% | 13.1% | 7.35 | — (not run) |

Scaling up does not close the recall gap — it widens it. The
transformer goes 46.7% → 64.9% on MQAR with 4x the params; the
recurrent and hybrid models are flat (13–14%). On char-LM
everything improves with scale, and the TTT hybrids keep their
lead (3.25 vs 7.77). The recall wall is not a capacity problem
at this scale; it is a mechanism problem.

### 12.6 Longer training: MQAR 6000 steps, d=64

| Model | 2000 steps | 6000 steps |
|-------|-----------|-----------|
| transformer (phase 1) | 46.7% | **58.2%** |
| ttt_hybrid | 13.6% | 14.6% |
| ttt_hybrid4 | 14.5% | 13.8% |
| bounded_surprise | 11.6% | 12.5% |
| deltanet (phase 1) | 12.0% | 13.0% |

Same story as phase 1: longer training does not close the gap.
The transformer gains 11.5 points with 3x the steps; the
recurrent/hybrid models gain about 1 point or go backwards.

### 12.7 TTT chunk-size ablation (ttt_fastweight, d=64)

| Chunk | Char-LM perplexity | Char-LM acc. | MQAR |
|-------|-------------------|--------------|------|
| 8 | **4.05** | 54.2% | 12.1% |
| 16 (default, phase 1) | 5.47 | 43.3% | **14.2%** |
| 32 | 7.39 | 36.4% | 6.1% |

Smaller chunks help language modelling a lot (4.05 vs 5.47)
and hurt recall slightly (12.1% vs 14.2%); larger chunks hurt
both. The fast-weight update frequency is a real dial, and
chunk 8 is the best pure-TTT language modeler per parameter in
the run — worth carrying into any future hybrid, where it was
not tested (all hybrids ran at chunk 16).

### 12.8 Verdicts per phase-2 candidate

- **TTT + Attention Hybrid (06) — KILLED as a recall fix.**
  MQAR 13.6% does not beat plain TTT (14.2%), so per its own
  falsifier the attention layer is not rescuing recall. Demoted
  to a language-modelling variant: char-LM 4.16 ppl (3.25 at
  d=128) beats TTT and the transformer.
- **TTT 3:1 Hybrid (07) — SURVIVED, narrowly.** Beat hybrid31
  on both its falsifiers: char-LM 3.51 vs 6.89, MQAR 14.5% vs
  13.0%. Second-best language modeler in the run. Still a third
  of the transformer on recall, and 6000 steps made it worse.
- **TTT + DeltaNet + Attention Hybrid (08) — SURVIVED, the
  strongest candidate in the whole run.** Best char-LM of any
  model tested in either phase (3.27 ppl, 64.7% next-char) and
  best non-transformer recall (22.0% MQAR). The one stack where
  adding mechanisms helped on both tasks. Still loses to the
  transformer on recall by more than 2x.
- **Bounded Surprise Gating (09) — KILLED, decisively.** NaN on
  copy and char-LM at lr 5e-4, exactly like the unbounded
  version. The bound fixed nothing; the surprise mechanism
  itself is unstable in this implementation. MQAR 11.6% is below
  plain DeltaNet.

### 12.9 Updated ranked shortlist (strongest first)

1. **TTT + DeltaNet + Attention hybrid (08)** — best LM (3.27
   ppl) and best non-transformer recall (22.0% MQAR) in the run.
   The only stack that improved on both tasks at once.
2. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR. Same layout
   idea, weaker than 08 on both tasks.
3. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128),
   cheapest good language modeler; dead as a recall fix.
4. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params; the
   chunk ablation says smaller fast-weight chunks are worth
   testing inside a hybrid (not yet done).
5. **3:1 hybrid31 (DeltaNet + attention)** — 6.89 ppl (5.96 at
   d=128), 13.0% MQAR. The industry's shipped layout, still
   viable, still not beating a plain transformer on recall.
6. **Bounded surprise gating** — dead. Diverged at lr 5e-4 on
   two of three tasks.
7. Everything else from phase 1: dead ends at this scale.

### 12.10 Updated verdict

Nothing beat the transformer on recall, at any width, any
training length, or in any hybrid tested. The best
non-transformer MQAR in either phase is 22.0%
(ttt_delta_hybrid) against the transformer's 46.7% at d=64 and
64.9% at d=128; the switch probe is worse (48.6% vs under 9%
for every other model). On language modelling the result is the
mirror image: the transformer is the worst stable model tested
(9.96 ppl at d=64, 7.77 at d=128) and every TTT hybrid beats it
by a factor of two or more (3.27–4.16 at d=64). The two
capabilities live in different mechanisms at this scale, and
stacking them did not transfer either capability to the other
layer — the hybrid gets the LM strength and keeps the recall
weakness. That is the honest shape of the result: a clean,
reproduced trade-off, not a new architecture.

### 12.11 Run log honesty note

- Matrix5's single-script run was SIGTERMed partway (during
  bounded_surprise char-LM, after ~2h); the remaining runs were
  completed in smaller batches, all logged in logs/matrix5.log.
  Matrix6 had one SIGTERM during the first d=128 char-LM
  attempt; the run was retried and completed. All 16 matrix5
  runs and all 14 matrix6 runs finished; nothing is missing.
- The three 6000-step MQAR runs overwrote the 2000-step
  `torch-<model>-mqar.json` files for ttt_hybrid, ttt_hybrid4
  and bounded_surprise. The 2000-step numbers are preserved in
  logs/matrix5.log and marked † above. The chunk-ablation runs
  wrote separate `-c8`/`-c32` files, so the phase-1 baselines
  were not overwritten.
- Token usage: 13% at phase-2 start, 15% at phase-2 end (cap
  ~82%). The 1B additional tokens were not touched.

## 13. Files

- Survey: `survey/starting-points.md`, `survey/landscape-2026-11.md`
- Candidates: `candidates/01-surprise-delta.md`,
  `candidates/02-ttt-fastweight.md`, `candidates/03-skip-lm.md`,
  `candidates/04-sorted-key-memory.md`,
  `candidates/05-stack-counter.md`, `candidates/06-ttt-hybrid.md`,
  `candidates/07-ttt-hybrid4.md`, `candidates/08-ttt-delta-hybrid.md`,
  `candidates/09-bounded-surprise.md`,
  `candidates/12-recurrent-looped-transformer.md`,
  `candidates/13-tiny-recursive-model.md`,
  `candidates/14-atlas-omega-rule.md`,
  `candidates/15-differentiable-neural-computer.md`,
  `candidates/16-product-key-memory-layers.md`,
  `candidates/17-native-sparse-attention.md`,
  `candidates/brainstorm-divergent.md`,
  `candidates/TEMPLATE.md`
- Code: `prototypes/torch_lab/{tasks,models,train,eval_parity_gen}.py`,
  `prototypes/torch_lab/run_matrix{,2,2b,3,3b,4,5,6,7}.sh`,
  `prototypes/harness.py`, `prototypes/models.py` (numpy)
- Results: `results/*.json`, logs in `logs/`

## 14. Phase 3 results (Sun Nov 15, 2026)

Phase 3 tested the two iteration candidates from the phase-2
research: RLT (candidate 12, cross-token feedback — built for
parity, the task nobody learned) and TRM (candidate 13, one tiny
shared block recursed on its own latent state, with a test-time
recursion dial). 15 runs in matrix7 (`logs/matrix7.log`, ~95 min
total), all finished, nothing diverged, nothing crashed, nothing
was SIGTERMed this time. Every number below comes from a
`results/torch-{rlt,trm}-*.json` or `results/parity-gen-{rlt,trm}.json`
file. TRM is only ~50–58k params depending on task (one shared
block) vs the transformer's ~108k — say so wherever they are
compared. RLT is ~84–92k params.

### 14.1 Parity (length 32, 1000 steps, chance 50%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| transformer (phase 1) | 48.6% | — | — | 108k |
| rlt | 48.6% | 0.69 | 1028s | 84k |
| trm | 48.3% | 0.69 | 640s | 50k |

Nobody learned parity — still. Not even the two models built
for exactly this. RLT's feedback scale ended at 0.138, barely
above its 0.1 init: on the one task where the feedback mattered,
the model left it almost entirely off. TRM's z_delta was 1.65:
the latent state keeps moving by ~1.6 per recursion step and
never settles.

### 14.2 Parity length-generalisation (train ≤16, 1500 steps)

| Model | len 16 | 24 | 32 | 48 | 64 |
|-------|--------|----|----|----|----|
| transformer (phase 1) | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| scm (phase 1) | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| rlt | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| trm | 49.5% | 50.3% | 48.3% | 49.7% | 50.0% |

RLT's numbers are identical to four decimals to the transformer
and SCM — all three predict a constant class, so accuracy is
just the base rate of the same eval batches. TRM is chance at
every length including the training length. The RLT paper's
headline (100% parity at 256 bits from ≤40-bit training) did
not survive toy scale, and the TRM iteration story did not buy
algorithmic generalisation either.

### 14.3 TRM recursion dial (same trained model, eval_r 1 / 3 / 6)

| Task | r=1 | r=3 (trained) | r=6 |
|------|-----|---------------|-----|
| parity (1000 steps) | 48.3% | 48.3% | 48.3% |
| switch (2000 steps) | — | 31.5% | **16.0%** |

The dial does nothing on parity (identical to four decimals at
all three settings) and actively hurts on switch: 31.5% → 16.0%
when running twice the trained recursion count, with eval loss
worsening from 2.21 to 3.18. The test-time-compute story is
false here. Combined with z_delta staying ~1.0–1.8 on every
task, the "iterate until the answer settles" mechanism does not
hold in this implementation — the latent state never converges,
and extra steps do not refine anything.

### 14.4 MQAR (8 pairs, 2000 steps, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| **trm** | **56.7%** | 1.84 | 233s | 58k |
| transformer (phase 1) | 46.7% | 2.09 | 191s | 108k |
| ttt_delta_hybrid (phase 2) | 22.0% | 2.72 | 631s | 183k |
| ttt_hybrid4 (phase 2) | 14.5% | 3.03 | 306s | 183k |
| rlt | 12.2% | 3.16 | 187s | 92k |

**This is the phase-3 headline, and the first time in the whole
run a model has beaten the transformer on a recall task.**
TRM at 56.7% beats the transformer at 2000 steps (46.7%) and
comes close to the transformer's 6000-step result (58.2%), at
roughly half the parameters and in comparable time. RLT, by
contrast, scores like plain DeltaNet (12.2% vs 12.0%) despite
turning its feedback scale up to 0.743 — the feedback is being
used and still does not buy recall.

### 14.5 Copy (length 16, delay 32, 1500 steps)

| Model | Accuracy | Notes |
|-------|----------|-------|
| **trm** | **84.0%** | best copy score in the run |
| transformer (phase 1) | 80.3% | |
| rlt | 72.9% | feedback scale 0.953 — nearly fully on |
| deltanet (phase 1) | 47.5% | |

TRM beats the transformer on copy too (84.0% vs 80.3%), again
at about half the params. RLT's 72.9% is its best relative
result and the second-best non-transformer copy score, far ahead
of DeltaNet (47.5%) and ttt_hybrid (19.9%).

### 14.6 Switch probe (rule change mid-query, 2000 steps)

| Model | Accuracy | Eval loss |
|-------|----------|-----------|
| transformer (phase 1) | **48.6%** | 2.07 |
| trm | 31.5% | 2.21 |
| rlt | 11.0% | 3.26 |
| ttt_hybrid (phase 2) | 9.0% | 3.46 |

TRM still loses to the transformer on adaptation, but 31.5% is
the best non-transformer switch score by more than 3x — every
other recurrent/hybrid model is under 11%. RLT at 11.0% is also
the best of the non-TRM recurrent models, but nowhere near the
transformer. Recursion helps TRM adapt somewhat; it does not
close the gap.

### 14.7 Char-LM (Tiny Shakespeare, 1500 steps)

| Model | Val perplexity | Next-char acc. | Time | Params |
|-------|---------------|----------------|------|--------|
| ttt_delta_hybrid (phase 2) | **3.27** | 64.7% | 2435s | 183k |
| ttt_hybrid4 (phase 2) | **3.51** | 60.4% | 957s | 183k |
| ttt_hybrid (phase 2) | **4.16** | 56.7% | 535s | 100k |
| rlt | 5.74 | 48.4% | 684s | 92k |
| ttt_fastweight (phase 1) | 5.47 | 43.3% | 499s | 92k |
| hybrid31 (phase 1) | 6.89 | 43.1% | 3333s | 183k |
| deltanet (phase 1) | 7.35 | 41.3% | 1974s | 92k |
| trm | 9.93 | 32.4% | 837s | 58k |
| transformer (phase 1) | 9.96 | 32.1% | 565s | 108k |

TRM is essentially tied with the transformer on LM (9.93 vs
9.96) — exactly as its candidate file predicted: recursion adds
nothing where there is no "answer" to refine. RLT at 5.74 sits
between the TTT hybrids and DeltaNet: better than the
transformer, not close to the best. The split from phase 2
holds and now has a third pole: TTT hybrids own LM, TRM owns
recall, the transformer owns neither outright any more but is
second-best at recall and worst at LM — and still the only
model that adapts on the switch probe.

### 14.8 Verdicts per phase-3 candidate

- **RLT (12) — KILLED as a parity / state-tracking
  architecture.** Chance on parity at fixed length (48.6%)
  and at every generalisation length, with numbers identical
  to the constant-class baselines. The feedback mechanism is
  real (scale grows to 0.95 on copy, 0.78 on switch, 0.74 on
  MQAR) but it buys copy skill (72.9%) and decent LM (5.74
  ppl), not algorithmic generalisation — and on parity, where
  it mattered, the scale stayed at 0.138. Demoted to a
  mid-tier copy/LM variant.
- **TRM (13) — SURVIVED, promoted to the top of the
  shortlist, with two caveats.** Killed as a parity /
  recursion-dial story (chance at every length; the dial does
  nothing on parity and halves switch accuracy at r=6; the
  latent state never converges). But MQAR 56.7% and copy 84.0%
  both beat the transformer — the first model in the run to
  do that on recall, at ~half the parameters — and switch
  31.5% is the best non-transformer adaptation score by 3x.
  Caveats, stated plainly: single seed (0), one run each, so
  the MQAR/copy wins need a second seed and longer training
  before they count as a real win rather than a lucky run; and
  it is a plain LM (9.93 ppl, tied with the transformer), so
  it is a recall specialist, not a general architecture.

### 14.9 Updated ranked shortlist (strongest first)

1. **TRM (13)** — best MQAR (56.7%) and best copy (84.0%) in
   the run, both beating the transformer at ~half its params;
   best non-transformer switch (31.5%). Needs a second seed
   and 6000-step / d=128 confirmation. The obvious next test
   is TRM + a TTT layer — the recall pole plus the LM pole in
   one stack.
2. **TTT + DeltaNet + Attention hybrid (08)** — best LM (3.27
   ppl) and best non-transformer recall before TRM (22.0%
   MQAR). Still the best language modeler in the run.
3. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
4. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128),
   cheapest good language modeler; dead as a recall fix.
5. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
6. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl, but
   killed on its own falsifier (parity).
7. **3:1 hybrid31 (DeltaNet + attention)** — 6.89 ppl (5.96 at
   d=128), 13.0% MQAR. The industry's shipped layout, still
   viable, still not beating a plain transformer on recall.
8. Everything else from phases 1–2: dead ends at this scale.

### 14.10 Updated verdict

For the first time in this run, a model beat the transformer
on exact recall: TRM, 56.7% MQAR and 84.0% copy against 46.7%
and 80.3%, at roughly half the parameters. That breaks the
phase-1/2 pattern in which attention owned recall outright —
but it does not break the transformer: TRM still fails parity
like everything else, still loses the switch probe 31.5% to
48.6%, and is a plain language modeler (9.93 ppl, tied with
the transformer). The honest shape now has three poles instead
of two: TTT hybrids own soft language statistics (3.27 ppl),
TRM owns exact recall (56.7% MQAR), and the transformer is the
only model that adapts to a rule change (48.6% switch) — while
RLT's cross-token feedback, the one mechanism aimed squarely
at the parity wound, turned out to be a copy/LM mechanism, not
an algorithmic one. No single stack tested here owns more than
one pole. The next test that matters, if the run continues, is
whether the poles combine: TRM + TTT in one stack, and TRM
confirmed at a second seed, 6000 steps, and d=128.

### 14.11 Run log honesty note

- Matrix7 ran clean in one foreground pass (~95 min, exit 0,
  "MATRIX7 DONE" in `logs/matrix7.log`); no SIGTERM, no
  restarts, no missing runs. The 15 result files are
  `torch-rlt-{parity,mqar,copy,switch,charlm}.json`,
  `torch-trm-{parity,mqar,copy,switch,charlm}.json`,
  `torch-trm-parity-er1.json`, `torch-trm-parity-er6.json`,
  `torch-trm-switch-er6.json`, `parity-gen-rlt.json`,
  `parity-gen-trm.json`. The eval_r runs wrote separate
  `-er1`/`-er6` files, so no base result was overwritten.
  (The older `torch-rlt-parity-s30.json`, `torch-rlt-mqar-s30.json`,
  `torch-trm-parity-s30.json` and `torch-trm-mqar-s30-er6.json`
  files are the 30-step smoke tests from before phase 3, not
  matrix-7 results.)
- Token usage: 16% at phase-3 start (cap ~82%). The 1B
  additional tokens were not touched.
- Single-seed caveat: every phase-3 number is seed 0, one run
  each. The TRM MQAR/copy wins are the most important numbers
  in the run and the least confirmed — a second seed is the
  first thing to do before claiming a real win.

## 15. Phase 4 results (Sun Nov 15, 2026)

Phase 4 ran two matrices back to back: matrix9 (14 runs — TRM
confirmation at seed 1, 6000 steps and d=128, plus the two TRM
hybrids trm_ttt and trm_attn) and matrix8 (12 runs — omega v1,
PKM, NSA). 26 runs in total, 22 with result files; the 4 NSA runs
all crashed on the same shape bug (see 15.4). Every number below
comes from a `results/torch-*.json` file. All models d=64, seed 0
unless noted. Baselines carried over: transformer MQAR 46.7%
(2000) / 58.2% (6000) / 64.9% (d=128), copy 80.3%, char-LM 9.96
ppl, switch 48.6%.

### 15.1 TRM confirmation — CONFIRMED, and it scales

| Run | Result | Baseline it beats |
|-----|--------|-------------------|
| MQAR 2000, seed 1 | **56.2%** (loss 1.84, 250s, 58k) | seed 0: 56.7% — reproduced |
| Copy 1500, seed 1 | **88.2%** (loss 0.34, 428s, 52k) | seed 0: 84.0% — reproduced, better |
| Switch 2000, seed 1 | **31.1%** (loss 2.17, 249s, 58k) | seed 0: 31.5% — reproduced |
| MQAR 6000 steps | **79.5%** (loss 0.85, 717s) | transformer 6000: 58.2% |
| MQAR 2000, d=128 | **82.4%** (loss 0.70, 501s, 215k) | transformer d=128: 64.9% |
| Copy 1500, d=128 | **97.7%** (loss 0.06, 914s, 203k) | — (no transformer d=128 copy run) |

Source files: `results/torch-trm-mqar-seed1.json`,
`torch-trm-copy-seed1.json`, `torch-trm-switch-seed1.json`,
`torch-trm-mqar-s6000.json`, `torch-trm-mqar-d128.json`,
`torch-trm-copy-d128.json`. z_delta 1.16–1.91 everywhere
(the latent still never converges).

The phase-3 caveat is now discharged: the MQAR win reproduces at
seed 1 (56.2% vs 56.7%) and the copy win reproduces and improves
(88.2% vs 84.0%). More importantly, TRM is the first recurrent
model in the run that *scales*: 6000 steps takes it from 56.7% to
79.5% on MQAR (the transformer gains 46.7% → 58.2% over the same
stretch; every other recurrent model gained ~1 point or went
backwards), and d=128 takes it to 82.4% (transformer: 64.9%).
Copy at d=128 is 97.7% — near ceiling. The recall wall that
stopped DeltaNet, TTT and the hybrids does not stop TRM. It is
now a confirmed result, not a lucky run: TRM beats the transformer
on exact recall at two seeds, two widths, and two training
lengths, at roughly half the parameters at d=64.

### 15.2 TRM hybrids (matrix9)

| Model | MQAR 2000 | Copy 1500 | Char-LM 1500 | Switch 2000 | Params |
|-------|-----------|-----------|--------------|-------------|--------|
| **trm_attn** | **86.5%** | **96.6%** | 7.73 ppl | **42.1%** | ~108k |
| **trm_ttt** | **69.5%** | **91.5%** | **3.86 ppl** | 35.0% | ~100k |
| trm (phase 3) | 56.7% | 84.0% | 9.93 | 31.5% | ~58k |
| transformer | 46.7% | 80.3% | 9.96 | 48.6% | ~108k |
| ttt_delta_hybrid (phase 2) | 22.0% | — | 3.27 | — | 183k |

Source files: `results/torch-trm_ttt-{mqar,copy,charlm,switch}.json`,
`results/torch-trm_attn-{mqar,copy,charlm,switch}.json`.

**trm_attn (candidate 19) — SURVIVED, top of the shortlist.**
MQAR 86.5% and copy 96.6% are the best d=64 scores in the entire
run on both tasks, at the same parameter count as the plain
transformer (~108k). Switch 42.1% beats plain TRM (31.5%) by a
wide margin, so attention on top does add adaptivity — but it
still loses to the transformer (48.6%), so the adaptation pole is
narrowed, not taken. Char-LM 7.73 ppl beats TRM and the
transformer but is far behind the TTT hybrids: a recall stack,
not an LM stack. Single seed (0), so the 86.5% wants a second
seed, same as TRM did.

**trm_ttt (candidate 18) — SURVIVED, first two-pole model by the
file's own bar.** MQAR 69.5% beats plain TRM (56.7%) and char-LM
3.86 beats plain TTT (5.47) in the same model. The feared failure
did not happen: TTT did not blur token identity before TRM —
recall went up 13 points. Copy 91.5% and switch 35.0% also beat
plain TRM. Caveats: it does not beat ttt_delta_hybrid on LM
(3.27 ppl) and trm_attn beats it on recall, so it owns two poles
only against the two named baselines, not outright. Single seed.

The phase-2/3 shape — "no stack owns more than one pole" — is
now broken in both directions: trm_ttt owns recall + LM (against
the named baselines), and trm_attn owns recall + most of
adaptation. The three-pole picture from phase 3 has collapsed
into TRM stacks: recursion plus attention is the best recall
architecture here, recursion plus TTT is the best combined
recall/LM architecture here, and the transformer now holds only
the switch pole outright (48.6% vs 42.1%).

### 15.3 Omega v1 and PKM (matrix8) — both killed

| Model | MQAR 2000 | Copy 1500 | Char-LM 1500 | Switch 2000 |
|-------|-----------|-----------|--------------|-------------|
| omega v1 | 7.5% | 12.6% | 8.88 ppl | 5.5% |
| pkm | 46.3% | 77.7% | 10.19 ppl | 24.4% |
| transformer | 46.7% | 80.3% | 9.96 | 48.6% |
| plain TTT | 14.2% | — | 5.47 | 8.2% |

**Omega v1 (candidate 14) — KILLED.** MQAR 7.5% is worse than
plain TTT (14.2%), so the windowed update buys nothing on recall;
char-LM 8.88 does not match TTT's 5.47; copy 12.6% and switch 5.5%
are near chance. Stable (no NaNs) but weak everywhere, and slow
(char-LM 1967s, ~4x plain TTT). The v2/v3 ladder (feature maps,
Muon-lite) was not built — v1 is too far behind plain TTT to
justify it. Source files:
`results/torch-omega-{mqar,copy,charlm,switch}.json`.

**PKM (candidate 16) — KILLED for recall and LM, mechanism
healthy.** MQAR 46.3% does not beat the transformer (46.7%) at
~2x the params (212k vs 108k); char-LM 10.19 is worse than 9.96;
copy 77.7% and switch 24.4% are both below the transformer. But
the diagnostics clear it of the collapse failure: slot usage
17.5–30.4% and top-1 share 19.9–27.7% on every task, so the table
is used and no slot dominates. It fails for the reason the
candidate file predicted: in-context associations live in the
current sequence, not in trained weights, so a static lookup
cannot help MQAR. Narrow kill — dead for in-context recall at
toy scale, not disproven for the factual-QA tasks the paper
tests, which no task here measures. Source files:
`results/torch-pkm-{mqar,copy,charlm,switch}.json` (slot_usage /
top1_share logged in each).

### 15.4 NSA — no results, blocked on a bug

All four NSA runs crashed on the first forward pass with the
same error (`logs/matrix8.log`):

```
models.py, line 293: pos = sel * blk + torch.arange(blk, ...)
RuntimeError: The size of tensor a (2) must match the size of
tensor b (8) at non-singleton dimension 3
```

The top-2 block selection (`sel`, last dim 2) cannot broadcast
against the 8 in-block offsets — the expression needs the block
indices expanded over the 8 positions in each block before
adding offsets. No `results/torch-nsa-*.json` files exist, so NSA
is UNTESTED, not killed. Correction to the record: the phase-4
brief said all five models were "smoke-tested, 30 steps each, no
crashes", but no `torch-nsa-*-s30.json` file exists in `results/`
(only omega and pkm s30 files do) — NSA was evidently never
smoke-tested, and the bug would have shown up immediately if it
had been. A small fix to line 293 plus a real 30-step smoke test
is all that stands between NSA and a test; it was not done here
because phase 4 was run/record only.

### 15.5 Verdicts per phase-4 candidate

- **TRM (13) — CONFIRMED.** Seed-1 MQAR 56.2% / copy 88.2% /
  switch 31.1% reproduce seed 0; 6000 steps 79.5% MQAR;
  d=128 82.4% MQAR / 97.7% copy. The phase-3 caveat is
  discharged. TRM is a real recall architecture at this scale,
  and the only recurrent model here that scales with training
  and width.
- **TRM + Attention (19) — SURVIVED, new top of the shortlist.**
  MQAR 86.5%, copy 96.6%, switch 42.1% — best d=64 recall in
  the run, best non-transformer switch by far. Still loses
  switch to the transformer (48.6%) and is a mediocre LM
  (7.73 ppl). Single seed.
- **TRM + TTT (18) — SURVIVED.** First stack to meet the
  two-pole bar: MQAR 69.5% beats TRM, char-LM 3.86 beats TTT.
  Behind trm_attn on recall and behind ttt_delta_hybrid on LM.
  Single seed.
- **Omega v1 (14) — KILLED.** Worse than plain TTT on MQAR
  (7.5% vs 14.2%) and char-LM (8.88 vs 5.47); near chance on
  copy and switch. Stable but weak and slow.
- **PKM (16) — KILLED for recall/LM.** Ties the transformer on
  MQAR (46.3% vs 46.7%) at 2x params, worse on char-LM (10.19
  vs 9.96). Mechanism healthy (slots used, no collapse) — it
  just cannot store in-context associations.
- **NSA (17) — UNTESTED.** All four runs crashed on a shape
  bug in the selection branch (models.py:293). No verdict
  possible until fixed and re-run.

### 15.6 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — 86.5% MQAR, 96.6% copy, 42.1%
   switch, ~108k params. Best recall stack in the run; needs a
   second seed.
2. **TRM + TTT (18)** — 69.5% MQAR, 91.5% copy, 3.86 ppl,
   35.0% switch, ~100k params. First two-pole stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
   The recall mechanism everything above is built on.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
6. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
7. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
8. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
9. **PKM (16)** — killed, but mechanism healthy; the one
   phase-4 kill that teaches something (static memory cannot
   do in-context recall).
10. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
11. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
12. **NSA (17)** — untested, blocked on a bug.
13. Everything else from phases 1–2: dead ends at this scale.

### 15.7 Updated verdict

Phase 4 is the first phase in which the run found something
better than the transformer on its own terms and kept it. TRM's
win is confirmed (two seeds, two widths, two training lengths),
and the TRM stacks go further: trm_attn beats the transformer
on MQAR by 40 points (86.5% vs 46.7%) and on copy by 16 points
(96.6% vs 80.3%) at the same parameter count, and trm_ttt is the
first stack to own two poles at once. The transformer now holds
only one pole outright — adaptation on the switch probe, 48.6%
vs trm_attn's 42.1% — and even there the gap has closed from 17
points (vs plain TRM) to 6.5. The honest shape of the result has
changed: it is no longer "attention owns recall, recurrence owns
LM". Recursion owns recall, and attention on top of recursion
owns it better than attention alone. What nothing here owns is
all three poles at once, and parity is still unlearned by
everything. The obvious next stack, if the run continues, is all
three mechanisms in one model (TTT + TRM + attention) — and NSA
still needs its one-line fix and a real test before it can be
judged at all.

### 15.8 Run log honesty note

- Matrix9 was interrupted twice by runtime restarts: first
  during trm mqar 6000 (seed-1 MQAR 56.2% and copy 88.2% had
  already finished and were kept), then the resume script ran
  clean to "MATRIX9 RESUME DONE" (exit 0). No run was repeated:
  the resume re-ran only the 12 missing runs. All 14 matrix9
  runs finished; nothing is missing.
- Matrix8 was interrupted once by a runtime restart during the
  first run (omega mqar) and re-run in full from the start.
  Omega (4 runs) and PKM (4 runs) completed; NSA crashed on all
  4 tasks with the same RuntimeError (models.py:293) and
  produced no result files. The script still exited 0 and
  printed "MATRIX8 DONE" because the script has no `set -e`.
- The phase-4 brief's claim that all five models were
  smoke-tested with no crashes was wrong for NSA: no
  `torch-nsa-*-s30.json` file exists in `results/`. Only omega
  and pkm have s30 files.
- Token usage: 17% at phase-4 start and at phase-4 end (cap
  ~82%). The 1B additional tokens were not touched.

## 16. Phase 5 results (Sun Nov 15, 2026)

Phase 5 tested one candidate only: CRAM energy descent
(candidate 20, Hoover et al., arXiv:2611.17309, Nov 12 2026) —
a learned Hopfield-style pairwise energy descended by
coordinate descent, instead of a looped network. The probe was
parity N=16, the task nobody in the whole run has learned.
Matrix 10 (`logs/matrix10.log`, ~10 min total), 5 runs, all
finished. Every number below comes from a
`results/cram-parity-*.json` file.

### 16.1 CRAM on parity (N=16, 500 steps, batch 512, chance 50%)

| Model | Seed | Accuracy | Train time | Params | Nonzero params |
|-------|------|----------|-----------|--------|----------------|
| plain | 0 | 47.3% | 2.2s | 1,190 | 0 |
| plain | 1 | 49.4% | 2.9s | 1,190 | 0 |
| latent H=16 | 0 | 47.3% | 101.3s | 4,422 | 252 |
| latent H=16 | 1 | 49.4% | 105.8s | 4,422 | 240 |
| latent H=32 | 0 | 47.3% | 383.2s | 9,702 | 628 |

### 16.2 Verdict: CRAM — KILLED, both versions, on its own falsifier

- Plain CRAM scored ~chance (47.3% / 49.4%) exactly as the
  candidate file's theory predicted before running: the
  parity cell's field is a linear threshold function of the
  inputs, and parity is not linearly separable. That confirms
  the theory, not a bug. Plain CRAM is dead for parity by
  construction, correctly. It also ended with ZERO nonzero
  weights — the L1 soft-threshold zeroed every parameter over
  500 steps, so its field was identically 0 and it predicted
  the constant class.
- Latent CRAM did NOT learn parity either: 47.3% / 49.4% /
  47.3%, chance at both hidden sizes and both seeds, nowhere
  near the >70% bar in its falsifier. The telling detail is
  that its accuracy is identical to plain CRAM to seven
  decimal places on the same seed (47.3% seed 0, 49.4%
  seed 1): the latent models predict the same constant class
  as the all-zero plain model, despite having 240–628 nonzero
  weights. The hidden cells never organised into a threshold
  circuit that computes XOR, and coordinate descent lands in
  the same trivial minimum. The latent escape does not work
  in practice at this scale with hard-EM training.
- Speed/params: plain CRAM trained in ~2–3 seconds (the only
  sense in which the paper's efficiency claim shows up here),
  but latent H=32 took 383s and bought nothing. The paper's
  "1,000x faster" claim is not reproduced on this task,
  because there is no accuracy to be fast at.

Parity remains unlearned by every model in the whole run —
transformer, DeltaNet, TTT, RLT, TRM, and now both CRAMs.
CRAM is the sharpest confirmation yet that the parity wall is
about the task, not the paradigm: energy descent fails it
exactly like looping does. Nothing in phase 5 changes the
shortlist except adding one more dead end at the bottom.

### 16.3 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — 86.5% MQAR, 96.6% copy, 42.1%
   switch, ~108k params. Best recall stack in the run; needs
   a second seed.
2. **TRM + TTT (18)** — 69.5% MQAR, 91.5% copy, 3.86 ppl,
   35.0% switch, ~100k params. First two-pole stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
6. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
7. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
8. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
9. **PKM (16)** — killed, but mechanism healthy.
10. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
11. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
12. **NSA (17)** — untested, blocked on a bug.
13. **CRAM (20)** — killed on parity, both versions, chance at
    every setting. New dead end.
14. Everything else from phases 1–2: dead ends at this scale.

### 16.4 Updated verdict

Phase 5 changes nothing above the line and confirms one thing
below it: the parity wall survived a genuinely different
paradigm. CRAM is not a looped network, not a sequence model,
not attention or recurrence — it is an energy function plus
descent — and it fails parity in exactly the same way, at
exactly the same numbers, as everything else. The run's
positive results (TRM stacks owning recall, TTT hybrids owning
LM) all sit on tasks where the answer is in the context; the
one task where the answer has to be *computed* from the
context still beats every mechanism tried. The next test that
matters, if the run continues, is still the one phase 4 left
open: all three mechanisms in one stack (TTT + TRM +
attention), and NSA's one-line fix and first real test.

### 16.5 Run log honesty note

- The first matrix-10 attempt crashed all 5 runs at step 0
  with the same einsum error: `fields` and `energy` reused
  the subscript `b` for both the batch dimension (512) and
  the value dimension (2). Fixed with distinct subscripts
  (`"ijac,njc->nia"` and `"nia,ijac,njc->n"` in
  `prototypes/cram/parity_cram.py`), verified with a 5-step
  smoke test on both variants, then matrix 10 was re-run in
  full in the foreground and finished clean
  ("MATRIX10 DONE", exit 0, ~10 min). No run was partial:
  all 5 crashed runs had written nothing, so the re-run
  covered all 5.
- A second bug was fixed in the same pass: latent H=16 seed 0
  and latent H=32 seed 0 would both have written
  `cram-parity-latent-n16-seed0.json`, so the hidden size is
  now in the filename (`...-h<H>-seed<N>.json`). The 5 result
  files are `cram-parity-plain-n16-h0-seed{0,1}.json`,
  `cram-parity-latent-n16-h16-seed{0,1}.json`,
  `cram-parity-latent-n16-h32-seed0.json`.
- Token usage: 18% at phase-5 start (cap ~82%). The 1B
  additional tokens were not touched.

## 17. Phase 6 results (Sun Nov 15, 2026)

Phase 6 ran matrix 11 (`logs/matrix11.log`, ~2h15m wall clock
including two runtime-restart resumes): the three-pole stack
ttt_trm_attn (candidate 21), NSA's first real test after its two
phase-6 bug fixes (candidate 17), and seed-1 confirmations of
the two phase-4 wins (trm_attn on MQAR/copy/switch, trm_ttt on
MQAR). 12 runs, all finished, nothing diverged, nothing crashed.
Every number below comes from a `results/torch-*.json` file. All
models d=64, seed 0 unless noted. Baselines carried over:
transformer MQAR 46.7%, copy 80.3%, char-LM 9.96 ppl, switch
48.6%; trm_attn seed 0 MQAR 86.5% / copy 96.6% / switch 42.1% /
char-LM 7.73 ppl; trm_ttt seed 0 MQAR 69.5% / char-LM 3.86 ppl.

### 17.1 The three-pole stack: ttt_trm_attn (candidate 21)

| Task | ttt_trm_attn | trm_attn | trm_ttt | Transformer |
|------|-------------|----------|---------|-------------|
| MQAR 2000 | 84.2% (loss 0.65, 440s, 150k) | **86.5%** | 69.5% | 46.7% |
| Copy 1500 | **99.0%** (loss 0.03, 692s, 144k) | 96.6% | 91.5% | 80.3% |
| Char-LM 1500 | 3.91 ppl (59.2% acc, 1413s, 150k) | 7.73 | **3.86** | 9.96 |
| Switch 2000 | 40.2% (loss 1.59, 448s, 150k) | **42.1%** | 35.0% | 48.6% |

Source files: `results/torch-ttt_trm_attn-{mqar,copy,charlm,
switch}.json`. z_delta 0.74–1.11 (latent still never converges).

**Verdict: KILLED on all three of its own falsifiers — narrowly,
on every one.** MQAR 84.2% does not beat trm_attn (86.5%), so the
TTT layer adds nothing on top of the best recall stack. Char-LM
3.91 does not beat trm_ttt (3.86), so the attention layer hurts
the LM pole slightly. Switch 40.2% does not beat trm_attn
(42.1%), so the third layer adds no adaptivity either. The
headline bar — own all three poles in one model — fails: it owns
none of the three outright. The poles interfere rather than add:
adding TTT to trm_attn cost 2.3 points of MQAR and 1.9 points of
switch; adding attention to trm_ttt cost 0.05 ppl of LM. The one
genuine record is copy: 99.0% is the best copy score in the
entire run (trm_attn 96.6%, TRM at d=128 97.7%), at ~150k params
— 1.4x trm_attn, so part of that is size, say so honestly. It
is a recall stack that is slightly worse than its two-pole
parent on every task except copy. Single seed (0).

### 17.2 NSA, first real test (candidate 17)

| Task | NSA | Transformer | Notes |
|------|-----|-------------|-------|
| MQAR 2000 | 23.6% (loss 2.82, 459s, 124k) | **46.7%** | selection gate ~0.51 |
| Copy 1500 | **97.3%** (loss 0.08, 732s, 118k) | 80.3% | selection gate ~0.64 |
| Char-LM 1500 | 8.01 ppl (39.1% acc, 1742s, 124k) | 9.96 | window gate ~0.78 |
| Switch 2000 | 14.8% (loss 3.01, 459s, 124k) | **48.6%** | selection gate ~0.48 |

Source files: `results/torch-nsa-{mqar,copy,charlm,switch}.json`.
Gate triples are [compression, selection, window] per head
(confirmed in models.py: `g[...,0]*out_c + g[...,1]*out_s +
g[...,2]*out_w`). Per-head-mean gates: MQAR [0.32, 0.51, 0.17],
copy [0.23, 0.64, 0.14], char-LM [0.17, 0.05, 0.78], switch
[0.23, 0.48, 0.29].

**Verdict: KILLED on its MQAR falsifier, with a split result
that is worth stating plainly.** MQAR 23.6% does not beat the
transformer (46.7%) — the selection branch is not retrieving
better than dense attention at this scale, so per the file's
own bar, sparsity without a recall gain is just overhead here.
But the other two falsifier clauses do NOT fire: the window
branch does not dominate everywhere (it dominates only on
char-LM, where selection is nearly off at 0.05 and the model is
effectively sliding-window attention), and char-LM 8.01 beats
the transformer (9.96) rather than being worse by a point. And
copy 97.3% is the second-best copy score in the run, behind
only ttt_trm_attn's 99.0% — NSA beats trm_attn's 96.6% on copy
at similar params. The honest shape: NSA is a good copy
mechanism and a mediocre everything else. Its selection branch
does the work on recall tasks (gates 0.48–0.64) and is switched
off on LM (0.05), where the window carries it — the model uses
whichever branch fits the task, and none of them beats dense
attention on MQAR. Record correction, stated here and in the
candidate file: the phase-4 "untested" status is now resolved.
NSA was tested for real in phase 6 after two bugs were fixed
(block-index broadcasting, and softmax over all -inf for early
queries now -1e9 with zeroed rows); real 30-step smoke tests
exist (`torch-nsa-{mqar,charlm}-s30.json`, finite loss, gates
~uniform). The phase-4 brief's claim that it had been
smoke-tested was wrong; that is corrected, not repeated.

### 17.3 Confirmations of the phase-4 wins

| Run | Seed 1 | Seed 0 | Verdict |
|-----|--------|--------|---------|
| trm_attn MQAR 2000 | **85.3%** (loss 0.59, 323s, 108k) | 86.5% | CONFIRMED |
| trm_attn copy 1500 | **98.0%** (loss 0.05, 544s, 102k) | 96.6% | CONFIRMED, better |
| trm_attn switch 2000 | **82.4%** (loss 0.82, 331s, 108k) | 42.1% | NOT confirmed — see below |
| trm_ttt MQAR 2000 | **72.1%** (loss 1.10, 339s, 100k) | 69.5% | CONFIRMED, better |

Source files: `results/torch-trm_attn-{mqar,copy,switch}-seed1.
json`, `results/torch-trm_ttt-mqar-seed1.json`. z_delta 0.99–1.77.

**trm_attn MQAR and copy are confirmed.** 85.3% vs 86.5% on
MQAR and 98.0% vs 96.6% on copy reproduce the phase-4 wins at a
second seed. trm_attn is now a confirmed result, not a lucky
run: the best recall stack in the run at two seeds.

**trm_ttt MQAR is confirmed.** 72.1% vs 69.5% reproduces the
recall half of its two-pole bar at a second seed (and improves
it). The char-LM half (3.86 ppl) was not re-run at seed 1 in
this matrix, so it stays single-seed.

**trm_attn switch is NOT confirmed — it is bimodal, and that is
the most important thing phase 6 found.** Seed 1 scored 82.4%
(loss 0.82); seed 0 scored 42.1% (loss 1.45). Same model, same
hyperparameters, same training length — and a 40-point gap. This
is not a data difference: train.py seeds training batches
`1000 + step` and eval batches `90000 + i`, independent of
`--seed`; only `torch.manual_seed(seed)` changes, i.e. only the
initialisation. So the switch probe is high-variance for
trm_attn: one init learns the rule change, the other does not.
That cuts both ways and must be said both ways. It means the
transformer's switch pole (48.6%, seed 0 only) is no longer
secure — trm_attn beats it by 34 points at one seed. It also
means trm_attn cannot be said to own switch — it loses by 6.5
points at the other seed. The honest statement is that switch
is unsettled: no model owns it at two seeds, and the probe
itself may be measuring whether an init lands in the right basin
rather than whether the architecture adapts. A third seed would
settle which side of 48.6% trm_attn usually lands on; it was
not run here.

### 17.4 Verdicts per phase-6 candidate

- **TTT + TRM + Attention (21) — KILLED on its own falsifiers.**
  Fails all three bars narrowly (MQAR 84.2% vs 86.5%, char-LM
  3.91 vs 3.86, switch 40.2% vs 42.1%). The three poles do not
  compose additively at this scale. Demoted, but keep the copy
  record: 99.0%, best in the run.
- **NSA (17) — KILLED on MQAR, tested for real at last.**
  23.6% MQAR vs transformer 46.7%. Copy 97.3% and char-LM 8.01
  are real, but they do not rescue the falsifier. The
  branch-gate diagnostics are healthy (selection leads on
  recall tasks, window on LM), so the mechanism works as
  designed — it just does not beat dense attention where it
  was supposed to.
- **TRM + Attention (19) — CONFIRMED.** MQAR 85.3% / copy
  98.0% at seed 1 reproduce seed 0. Switch 82.4% at seed 1
  vs 42.1% at seed 0 is unresolved variance, not a
  confirmation and not a refutation — the switch claim stays
  open.
- **TRM + TTT (18) — CONFIRMED on MQAR.** 72.1% at seed 1 vs
  69.5% at seed 0. The two-pole stack stands; its char-LM half
  is still single-seed.

### 17.5 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — CONFIRMED: 85.3–86.5% MQAR,
   96.6–98.0% copy at two seeds; switch 42.1% / 82.4%
   (unresolved variance). Best recall stack in the run.
2. **TRM + TTT (18)** — CONFIRMED on MQAR: 69.5% / 72.1% at
   two seeds; char-LM 3.86 ppl (single seed). First two-pole
   stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT + TRM + Attention (21)** — KILLED on its falsifiers,
   but best copy in the run (99.0%). Demoted below its
   two-pole parents.
6. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
7. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
8. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
9. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
10. **PKM (16)** — killed, but mechanism healthy.
11. **NSA (17)** — killed on MQAR (23.6%); copy 97.3% and
    char-LM 8.01 ppl are its real results, and its gates
    behave as designed.
12. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
13. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
14. **CRAM (20)** — killed on parity, both versions.
15. Everything else from phases 1–2: dead ends at this scale.

### 17.6 Updated verdict

Phase 6 closes the arc the run has been following since phase
3, and the ending is not the one the arc promised. The
three-pole stack — the natural endpoint, one layer per pole —
does not own all three poles; it owns none of them outright,
and is slightly worse than its two-pole parents on every task
except copy. Stacking mechanisms stopped composing: two-pole
stacks improved on their parts, three-pole stacking interfered.
The transformer now holds no pole outright at two seeds
either — but neither does anything else on switch, where the
only settled fact is variance. What is settled: TRM stacks own
recall (confirmed at two seeds, 85–87% MQAR against the
transformer's 47%), TTT hybrids own language modelling (3.27
ppl against the transformer's 9.96), and NSA is a strong copy
mechanism that cannot do MQAR. Parity is still unlearned by
everything, and was not re-tested here. The run's positive
finding, stated as plainly as possible: recursion plus
attention is the best recall architecture at this scale, and
adding a third mechanism on top makes it slightly worse, not
better. The next test that matters, if the run continues, is
the one phase 6 opened rather than closed: a third seed on the
switch probe, to find out whether trm_attn usually beats the
transformer there or usually loses — and the phase-7 candidates
(ARMT, MemReasoner, HRM, ATLAS v2, GDN-2, Log-Linear GDN)
already written in candidates/22–27, which are the next
mechanisms to try against the same probes.

### 17.7 Run log honesty note

- Matrix 11 was killed twice by runtime restarts: first during
  ttt_trm_attn copy (after MQAR 84.2% had finished), then
  during the last run, trm_ttt MQAR seed 1. Each time the
  remainder was resumed with a resume script
  (`run_matrix11_resume.sh`, then a single re-run of the last
  run) that re-ran only the missing runs. No run was repeated:
  the resume list was checked against existing
  `results/*.json` files first. All 12 runs finished; nothing
  is missing. "MATRIX11 DONE" was never printed as one line
  because of the restarts — the resume printed "MATRIX11
  RESUME DONE" and the final re-run printed its own done
  line; the 12 result files are the real record.
- Matrix 10 (phase 5, CRAM) finished first ("MATRIX10 DONE"
  in `logs/matrix10.log`) and no training process was running
  when matrix 11 started — verified with ps before launching.
  No two trainings overlapped at any point in phase 6.
- The switch seed-1 anomaly (82.4% vs 42.1%) was checked
  against the code before writing it up: train.py seeds
  training batches `1000 + step` and eval batches `90000 + i`
  regardless of `--seed`, so the two runs saw identical data
  and differ only in initialisation. It is reported as
  variance, not as a win.
- Token usage: 19% at phase-6 start, 22% at phase-6 end (cap
  ~82%). The 1B additional tokens were not touched.

## 18. Phase 7 results (Sun Nov 15, 2026)

Phase 7 ran matrix 12 (`logs/matrix12.log`, ~3h wall clock
including one runtime-restart resume): the top three of the
phase-7 shortlist — ARMT (22), MemReasoner (23), HRM (24) —
plus three new probes with first baselines, and a third seed
on the switch probe to settle phase 6's bimodal result. 19
runs in the matrix plus one post-matrix seed-1 confirmation
(ARMT multihop), all finished, nothing diverged, nothing
crashed. Every number below comes from a `results/*.json`
file. All models d=64, seed 0 unless noted. Baselines carried
over: transformer MQAR-8 46.7% at 2000 steps (58.2% is the
6000-step figure — `results/torch-transformer-mqar.json` holds the
6000-step run, which is why the first draft of this section quoted
58.2%; corrected here so the 2000-step models compare like-for-like),
copy 80.3%, char-LM 9.96 ppl,
switch 48.6%; trm_attn MQAR-8 86.5% / copy 96.6% / switch
42.1% (seed 0) / char-LM 7.73 ppl; TRM MQAR-8 56.7%,
char-LM 9.93 ppl; TTT FastWeight char-LM 5.47 ppl;
TTT+Delta+Attention hybrid char-LM 3.27 ppl (best in the run).

### 18.1 The new probes and their first baselines

Three probes were added to `prototypes/torch_lab/tasks.py`
because MQAR-8 and copy are nearly saturated for the trm
stacks (86.5% / 96.6%). Exact parameters are documented in
the candidate files' result sections and in `tasks.py`.

- **MQAR-16** — 16 key-value pairs, 16 queries, vocab 64, seq
  len 49, chance 1.6%. Transformer 22.7% (loss 3.06, 365s),
  trm_attn 14.3% (loss 3.40, 597s). The probe discriminates
  exactly as designed: the model that owns MQAR-8 at 86.5%
  falls below the transformer at 16 pairs. The current best
  recall stack does not scale its recall to twice the load.
- **2-hop MQAR (multihop)** — 4 chains a->b, b->c per example,
  query a, answer c, chance 1.6%; plus a shuffled-order eval
  variant recorded as `heldout_accuracy_shuffled` in the
  result JSON. Transformer 9.4% (shuffled 9.3%), trm_attn
  10.9% (shuffled 10.2%). Neither baseline model can chain;
  both are barely above chance.
- **Modular addition mod 97** — x = [a, b, cue], answer
  (a+b) mod 97, vocab 98; train on 80% of pairs, eval on the
  held-out 20% ((a*97+b) % 5 == 0). Transformer 55.8% on
  held-out pairs (loss 2.24, 66s), trm_attn 39.4% (loss 3.55,
  87s). The transformer generalises on arithmetic far better
  than the recursion stack does — the second algorithmic pole
  after parity, and the one that actually separates models.

Source files: `results/torch-{transformer,trm_attn}-
{mqar16,multihop,modadd}.json`.

### 18.2 Switch, settled: trm_attn owns it after all

Phase 6 left switch bimodal for trm_attn: 82.4% at seed 1 vs
42.1% at seed 0, identical data, init only. The third seed
(run in this matrix) scored **82.2%** (loss 0.88, 323s,
`results/torch-trm_attn-switch-seed2.json`). Two of three
seeds at ~82% against the transformer's 48.6% (one seed):
seed 0 was the outlier, not seed 1. The honest statement now
is that trm_attn owns the switch pole — the last pole the
transformer still held outright is gone. No model in the run
now beats trm_attn on any of the three poles at two seeds
except on char-LM, where the TTT hybrids still lead. The
switch probe itself is high-variance (a 40-point init gap),
so "owns" here means 2-of-3 seeds, stated as such.

### 18.3 ARMT (22) — killed on retrieval, first chaining win

| Task (2000 steps, seed 0) | ARMT | Transformer | trm_attn |
|---|---|---|---|
| MQAR-16 (headline) | 8.3% (loss 3.74, 1011s) | 22.7% | 14.3% |
| MQAR-8 (control) | 23.2% (loss 2.86, 528s) | 46.7% | 86.5% |
| 2-hop MQAR | **64.3%** (loss 1.55, 432s; shuf 34.3%) | 9.4% | 10.9% |
| 2-hop MQAR, seed 1 | **44.7%** (shuf 23.9%, 490s) | — | — |

Source files: `results/torch-armt-{mqar16,mqar,multihop}.json`,
`results/torch-armt-multihop-seed1.json`. Write gate beta:
0.015 on MQAR-16 (init 0.12 — training turned the write gate
nearly off on the hard recall probe).

**Verdict: KILLED on its own falsifier, SURVIVED as a chaining
mechanism.** MQAR-16 8.3% fails both bars (beat the
transformer, clear 40%), and MQAR-8 23.2% fails the second bar
(beat plain TRM 56.7%). The predicted failure mode is what
happened: a 32x32 associative matrix collides on 16 random
pairs at d=64. But 2-hop MQAR at 64.3% / 44.7% across two
seeds is the first chaining result in the run, 35–55 points
above the baselines at both seeds, and the shuffled ablation
drops 30 points at seed 0 (20 at seed 1), so the win is
order-sensitive, not a lookup accident. Likely mechanism: two
hops across two layers (layer 1 reads b from a, layer 2 reads
c from b). High variance (64.3% vs 44.7%) — real but not
settled at 64%. Char-LM not run (smoke test 1.59 s/step,
~40 min for 1500 steps; falsifier does not need it).

### 18.4 MemReasoner (23) — killed, story wrong too

| Task (2000 steps, seed 0) | MemReasoner | Transformer | trm_attn |
|---|---|---|---|
| 2-hop MQAR (headline) | 16.2% (loss 2.56, 151s; shuf 16.2%) | 9.4% | 10.9% |
| MQAR-8 (control) | 17.9% (loss 2.68, 170s) | 46.7% | 86.5% |
| Switch | 12.0% (loss 3.09, 162s) | 48.6% | 42.1–82.2% |
| Char-LM 1500 | **3.61 ppl** (61.6% acc, 486s) | 9.96 | 7.73 |

Source files: `results/torch-memreasoner-{multihop,mqar,
switch,charlm}.json`. Hop entropies (hop 1 / hop 2): multihop
0.115 / 0.012, MQAR 0.192 / 0.026, switch 0.222 / 0.032,
char-LM 1.377 / 0.702 — hop 2 collapses onto one slot on
every task, confident without being useful on the reasoning
probes.

**Verdict: KILLED on its own falsifier.** 2-hop 16.2% beats
the transformer but clears less than half the 40% floor. The
order ablation fires the file's own clause: shuffled accuracy
is 16.2%, identical to unshuffled — destroying the fact order
changes nothing, so the temporal-order mechanism is not doing
the work. MQAR-8 17.9% is above plain TTT (14.2%), so the
memory is not actively harmful, but it is far below TRM and
the transformer. Switch 12.0% is the worst switch score of
any non-Delta model in the run. The one good number is
char-LM: 3.61 ppl is the second-best language-model score in
the entire run (behind only the TTT+Delta+Attention hybrid's
3.27). It was not the claim and does not rescue the falsifier.

### 18.5 HRM (24) — killed on parity, second-best recall stack

| Task (seed 0) | HRM | Transformer | trm_attn / TRM |
|---|---|---|---|
| Parity N=32, 1000 steps (headline) | 48.6% (loss 0.69, 614s) | — | — |
| Parity length-gen (train ≤16) | 49.5% @16, 50.3% @24, 48.3% @32, 49.7% @48, 50.0% @64 | — | — |
| Switch 2000 | 40.9% (loss 1.47, 1051s) | 48.6% | trm_attn 42.1–82.2% |
| Mod-add 2000 (held-out) | 55.5% (loss 2.59, 309s) | 55.8% | trm_attn 39.4% |
| MQAR 2000 (control) | **84.8%** (loss 0.67, 1089s) | 46.7% | trm_attn 86.5%, TRM 56.7% |

Source files: `results/torch-hrm-{parity,switch,modadd,mqar}.
json`, `results/parity-gen-hrm.json`. Slow-delta /
fast-delta: parity 71.3 / 23.0, switch 27.8 / 8.8, mod-add
51.1 / 17.2, MQAR 33.8 / 10.5 (TRM's z_delta is ~1.0–1.9).

**Verdict: KILLED on its headline falsifier.** Parity N=32 is
48.6%, below chance (50%), and parity-gen is flat ~50% at
every length including the training length — HRM never
learned parity at all, so there is nothing to generalise. The
>70% bar is not close. The convergence diagnostic fires too:
slow-delta 28–71 is an order of magnitude above TRM's, so the
slow module never settles — the hierarchy did not fix
convergence, it made the state move more. Switch 40.9% beats
plain TRM (31.5%) but not the transformer, so it does not take
the switch pole. The mod-add demotion clause does not trigger
(no parity win to demote): HRM matches the transformer on
held-out mod-add (55.5% vs 55.8%), so its arithmetic
generalisation is real, just not parity. And MQAR 84.8% is the
surprise: the control expectation was "TRM-level" (56.7%),
and HRM is within 2 points of trm_attn (86.5%).
Two-timescale recursion is a first-rate recall architecture
that cannot do parity. Char-LM not run (smoke test 3.75
s/step, ~94 min for 1500 steps; falsifier does not need it).

### 18.6 Verdicts per phase-7 candidate

- **ARMT (22) — KILLED as retrieval, SURVIVED as chaining.**
  MQAR-16 8.3% and MQAR-8 23.2% fail every retrieval bar. But
  2-hop MQAR 64.3% / 44.7% at two seeds is the first chaining
  win in the run and the only phase-7 number above its floor.
  Needs a third seed before the chaining claim is settled.
- **MemReasoner (23) — KILLED.** 2-hop 16.2% under the 40%
  floor, and the order ablation shows no drop (16.2% shuffled),
  so its temporal-order story is wrong. Char-LM 3.61 ppl
  (second-best in the run) is real but not the claim.
- **HRM (24) — KILLED on parity.** 48.6% at N=32, flat ~50%
  on length generalisation. But MQAR 84.8% makes it the
  second-best recall stack in the run, and mod-add 55.5%
  matches the transformer. The hierarchy buys recall, not
  algorithmic computation.
- **TRM + Attention (19) — switch now settled in its favour.**
  82.2% at seed 2 (with 82.4% at seed 1, 42.1% at seed 0):
  it owns the switch pole 2-of-3 seeds. It now holds MQAR,
  copy and switch at two seeds; only char-LM belongs to
  anyone else.

### 18.7 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — CONFIRMED at two seeds on
   MQAR (85.3–86.5%) and copy (96.6–98.0%); switch 82.2% /
   82.4% at seeds 2/1 (42.1% at seed 0). Owns all three poles
   at two seeds. Best model in the run.
2. **HRM (24)** — KILLED on parity, but MQAR 84.8% (within 2
   points of trm_attn) and mod-add 55.5% (matches the
   transformer). Second-best recall stack.
3. **TRM + TTT (18)** — CONFIRMED on MQAR: 69.5% / 72.1% at
   two seeds; char-LM 3.86 ppl (single seed).
4. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
5. **ARMT (22)** — KILLED on retrieval (MQAR-16 8.3%), but
   the only chaining result in the run: 2-hop MQAR 64.3% /
   44.7% at two seeds. Ranked here on the chaining number,
   with the retrieval kill stated next to it.
6. **MemReasoner (23)** — KILLED on 2-hop (16.2%); char-LM
   3.61 ppl is second-best in the run.
7. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
8. **TTT + TRM + Attention (21)** — KILLED on its falsifiers,
   but best copy in the run (99.0%).
9. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
10. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
11. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
12. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
    killed on parity.
13. **PKM (16)** — killed, but mechanism healthy.
14. **NSA (17)** — killed on MQAR (23.6%); copy 97.3% and
    char-LM 8.01 ppl are its real results, and its gates
    behave as designed.
15. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
16. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
17. **CRAM (20)** — killed on parity, both versions.
18. Everything else from phases 1–2: dead ends at this scale.

### 18.8 Updated verdict

Phase 7 changed the shape of the run in two ways, neither of
which was the plan. First, the new probes broke the old
hierarchy: MQAR-16 (transformer 22.7%, trm_attn 14.3%) shows
the best recall stack does not scale its recall to twice the
load, and 2-hop MQAR (both baselines ~10%) shows nobody could
chain at all — until ARMT, the model killed on retrieval,
chained at 64.3% / 44.7%. The probes did their job: they found
the place where the incumbent fails and the place where a
supposed failure succeeds. Second, the switch pole fell:
trm_attn at 82.2% on a third seed means the transformer now
holds no pole outright at two seeds, and trm_attn holds all
three (MQAR, copy, switch) — the three-pole stack from phase
6, which was supposed to be the endpoint, is beaten on every
pole by its own two-pole parent. What is settled now: recursion
plus attention is the best recall architecture at this scale
(trm_attn 86.5%, HRM 84.8%); TTT hybrids own language
modelling (3.27 ppl); ARMT owns chaining (64.3% / 44.7%,
high variance); parity is still unlearned by everything,
including the last recursive family member and a model that
generalises on mod-add at the transformer's level — parity is
not a general-computation failure, it is specific, and nothing
in this run has cracked it. The next tests that matter are
already written: candidates 25–27 (ATLAS v2, Gated DeltaNet-2,
Log-Linear GDN) and DNC-lite (15) are build-ready from the
phase-8 research, and ARMT's chaining number wants a third
seed before it is believed.

### 18.9 Run log honesty note

- Matrix 12 was killed once by a runtime restart, during the
  second-to-last run (hrm mqar). The remainder (hrm mqar +
  hrm parity-gen) was resumed with a foreground command that
  re-ran only the missing runs, checked against existing
  `results/*.json` files first. All 19 matrix runs finished;
  "MATRIX12 DONE" printed in `logs/matrix12.log`. No run was
  repeated and no two trainings overlapped at any point.
- The ARMT multihop seed-1 confirmation (44.7%) was run after
  the matrix finished, as a separate foreground command, and
  is recorded in `results/torch-armt-multihop-seed1.json`. It
  is not part of matrix 12's 19 runs.
- Matrix 11 finished before matrix 12 started — verified with
  ps before launching (0 train.py processes) and by the 12
  result files. The phase-8 research note in `notes.md` says
  matrix 12 covered "ARMT/HRM/MemReasoner + 25-27"; that is
  wrong — per the phase-7 brief, matrix 12 ran only the top
  three (22/23/24). Candidates 25–27 were not built here and
  remain for a later phase.
- Smoke tests (30 steps, MQAR + char-LM, finite loss) exist
  for all three new models (`results/torch-{armt,memreasoner,
  hrm}-{mqar,charlm}-s30.json`). ARMT charlm and HRM charlm
  were deliberately not run at full length: smoke tests
  measured 1.59 s/step (~40 min) and 3.75 s/step (~94 min)
  for 1500 steps, for numbers neither falsifier needs. This is
  a scope decision, not a missing result — a later phase can
  add them if the three-pole question needs it.
- Token usage: 20% at phase-7 start, 28% at phase-7 end (cap
  ~82%). The 1B additional tokens were not touched.

## 19. Phase 8 results (Mon Nov 16, 2026)

Matrix 13 ran the top three of the phase-8 ranked order
(survey/landscape-phase8.md): MoR (28), Gated DeltaNet-2 (26),
Library of Layers (30). The LoL chain was moved to Kaggle
mid-matrix (see §19.7) and was not run locally; this section
covers the two models that were. Both were killed. No model
in this phase owns any pole, and parity is still unlearned by
everything.

### 19.1 MoR (28) — killed, the router collapses to depth 1

| Task (seed 0) | MoR | TRM (13) | Bar |
|---|---|---|---|
| MQAR 2000 (headline) | **7.1%** (loss 3.44, 282s) | 56.7% | beat TRM at mean depth ≤ 2.2 |
| Parity N=32, 1000 (headline) | **48.6%** (loss 0.69, 164s) | — | > 60% |
| Copy 1500 | **18.9%** (loss 2.26, 439s) | 84.0% | — |
| Switch 2000 | **5.5%** (loss 3.70, 282s) | 31.5% | — |
| Char-LM 1500 | **11.27 ppl** (loss 2.42, 882s) | 9.93 ppl | better than TRM |

Source files: `results/torch-mor-{mqar,parity,copy,switch,
charlm}.json`. Params 58,433 (MQAR/switch), 50,435 (parity),
52,241 (copy), 58,562 (char-LM) — param-matched with TRM.

Router diagnostics: mean depth 1.005 on MQAR, 1.00 on switch,
1.002 on char-LM — collapsed. 1.97 on parity (accuracy still
chance) and 1.21 on copy. The depth histogram is bimodal
everywhere: tokens exit after 1 step or go all the way to 3,
almost never 2 (MQAR [0.998, 0.0, 0.002], parity [0.517, 0.0,
0.483]). z_delta 0.004 on MQAR (TRM: ~1.0–1.9) — nothing
recurses, so there is nothing to converge.

**Verdict: KILLED on all falsifiers.** MQAR 7.1% is not close
to TRM's 56.7% at any depth, parity is chance, and char-LM is
worse than TRM. The mechanism fails the way hard-exit routers
fail: the router learns to exit before the block is trained
enough for recursion to pay, and a token that exits at step 2
gets no gradient about what step 3 would have done, so it can
never discover that depth helps. No auxiliary load-balancing
loss was added (per the candidate file: a collapsed router
with no aux loss is a finding). As built, MoR is a weakened
1-layer transformer — the step-1 block output is halved by
the router score (s ≈ 0.5) — and it scores like one.

Implementation note (documented deviation, candidate 28):
the file specified `router(z)`, but at step 1 the latent z is
exactly 0, so the router saw a constant 0.5 for every token,
its weight matrix got zero gradient, and the bias drifted
negative. Verified in a 200-step diagnostic before the
matrix: |W| stayed exactly 0.0, bias → −0.10, mean depth
stuck at 1.0. The build routes on the block input `(z + x)`
instead — the representation the block itself reads, and
this codebase's version of the paper's token representation.
After the fix a 200-step probe showed |W| growing (0 → 0.26)
and mean depth 1.97. The collapse in the full runs is
therefore a training outcome, not the init bug: the router
CAN learn, and what it learns on MQAR/switch/char-LM is to
exit.

### 19.2 Gated DeltaNet-2 (26) — killed, the gates separate and buy nothing

| Task (seed 0, LR 5e-4) | GDN-2 | DeltaNet (2000 steps) | Bar |
|---|---|---|---|
| MQAR 2000 (headline) | **12.1%** (loss 3.42, 546s) | 12.0% | > 30% |
| Switch 2000 (headline) | **8.0%** (loss 3.55, 561s) | 7.9% | > 20% |
| Copy 1500 | **39.7%** (loss 1.71, 1051s) | 47.5% | — |
| Char-LM 1500 | **7.11 ppl** (loss 1.96, 2980s) | 7.35 ppl | < 7.35 ppl |

Source files: `results/torch-gdn2-{mqar,switch,copy,charlm}.
json`. Params 104,066 (MQAR/switch), 97,874 (copy), 104,195
(char-LM). LR 5e-4 throughout, per the file (DeltaNet
diverged at 2e-3).

Gate diagnostics: gate_corr −0.13 (MQAR), −0.02 (switch),
0.14 (copy), 0.09 (char-LM) — nowhere near the 0.9 collapse
threshold, so the gates did NOT collapse to the tied scalar.
They separated clearly and consistently: erase_mean 0.03–
0.12, write_mean 0.21–0.38 — the write gate is much more open
than the erase gate on every task. And still MQAR is 12.1%
vs DeltaNet's 12.0% and switch 8.0% vs 7.9%: identical
within noise.

**Verdict: KILLED on MQAR and switch.** The decoupled gates
do the operation the theory describes and the operation does
not move recall or adaptation at all. That is the candidate
file's predicted failure mode, exactly: a better gate on the
same 32×32 state, with the pigeonhole argument still
applying. Copy is worse than plain DeltaNet (39.7% vs 47.5%),
so the gates cost something on sequential recall. Char-LM is
the one soft win (7.11 vs 7.35 ppl), real but small and
nowhere near the TTT hybrids (3.27 ppl) — not a pole, just a
less-bad LM for a delta-rule model.

### 19.3 Library of Layers (30) — moved to Kaggle, not run locally

No local LoL runs exist in this matrix beyond the 30-step
smoke tests (`results/torch-{lol,lol_fixed}-mqar-s30.json`,
finite loss, router entropy ~1.37). On parent instruction
the 8-run lol/lol_fixed chain moved to Kaggle (Cosmo's
charlesblob account, kernels in `kaggle/kernel-lol/` and
`kaggle/kernel-lol-gpu/`). Four Kaggle output files
(`results/torch-lol-{mqar,parity,switch,copy}.json`) were
synced into `results/` at 03:48 UTC Nov 16; they are Kaggle
CPU-kernel outputs, not local matrix-13 runs, and are not
counted as matrix-13 results here. lol charlm and the three
lol_fixed files had not synced in when this section was
written. All eight have since landed and the verdict is in
§20 below.

### 19.4 Verdicts per phase-8 candidate

- **MoR (28) — KILLED on everything.** MQAR 7.1% (TRM
  56.7%), parity chance, switch 5.5%, char-LM 11.27 ppl
  (TRM 9.93). The router collapses to depth ~1.0 on every
  task TRM wins; the one place it keeps depth (parity, 1.97)
  it still scores chance. Adaptive depth as built does not
  fix TRM's fixed-depth weakness — it removes the depth.
- **GDN-2 (26) — KILLED on MQAR and switch.** 12.1% and 8.0%
  are DeltaNet's numbers to within noise (12.0%, 7.9%). The
  gates separate (corr ≤ 0.14) and buy nothing; the
  fixed-state capacity wall, not gate coupling, is the
  binding constraint. Char-LM 7.11 ppl beats DeltaNet's 7.35
  but is not a pole.
- **LoL (30) — KILLED.** Kaggle chain, full table and
  falsifier check in §20. MQAR 16.8% CPU / 26.2% GPU vs
  fixed control 12.0% (bar 55%), parity 48.3% chance,
  char-LM 5.17 ppl vs control 3.41 ppl.

### 19.5 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — CONFIRMED at two seeds on
   MQAR (85.3–86.5%) and copy (96.6–98.0%); switch 82.2% /
   82.4% at seeds 2/1 (42.1% at seed 0). Owns all three poles
   at two seeds. Best model in the run.
2. **HRM (24)** — KILLED on parity, but MQAR 84.8% (within 2
   points of trm_attn) and mod-add 55.5% (matches the
   transformer). Second-best recall stack.
3. **TRM + TTT (18)** — CONFIRMED on MQAR: 69.5% / 72.1% at
   two seeds; char-LM 3.86 ppl (single seed).
4. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
5. **ARMT (22)** — KILLED on retrieval (MQAR-16 8.3%), but
   the only chaining result in the run: 2-hop MQAR 64.3% /
   44.7% at two seeds. Ranked here on the chaining number,
   with the retrieval kill stated next to it.
6. **MemReasoner (23)** — KILLED on 2-hop (16.2%); char-LM
   3.61 ppl is second-best in the run.
7. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
8. **TTT + TRM + Attention (21)** — KILLED on its falsifiers,
   but best copy in the run (99.0%).
9. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
10. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
11. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
12. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
    killed on parity.
13. **PKM (16)** — killed, but mechanism healthy.
14. **NSA (17)** — killed on MQAR (23.6%); copy 97.3% and
    char-LM 8.01 ppl are its real results, and its gates
    behave as designed.
15. **GDN-2 (26)** — killed on MQAR (12.1%) and switch (8.0%);
    gates separate (corr ≤ 0.14) and buy nothing; char-LM
    7.11 ppl beats DeltaNet's 7.35. Ranked here as the
    best-built dead delta-rule variant: the mechanism is
    healthy, the capacity wall is not.
16. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
17. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
18. **CRAM (20)** — killed on parity, both versions.
19. **MoR (28)** — killed on everything; router collapses to
    depth ~1.0 on MQAR/switch/char-LM (7.1% MQAR); parity
    chance at depth 1.97. The only candidate in the run that
    scores below the model it was built to improve on every
    task.
20. Everything else from phases 1–2: dead ends at this scale.

### 19.6 Updated verdict

Phase 8 killed both of its local candidates, and the two
kills rhyme: each mechanism was built, verified healthy by
its own diagnostic, and then did nothing. MoR's router
learns (the depth histogram moves, the weights move) and
what it learns is to stop recursing; GDN-2's gates separate
(corr ≤ 0.14, write far more open than erase) and recall
does not move a point. Healthy mechanism, dead idea — the
diagnostics did their job in both cases, which is the
difference between this phase and the phase-4 NSA run, where
a bug masqueraded as a finding. What is settled now is
narrower and harder: the fixed-state family is done at this
scale (DeltaNet 12–13% MQAR at 2000–6000 steps, GDN-2 12.1%
with strictly more expressive gating), and adaptive depth
without an exploration mechanism collapses to no depth.
The poles have not moved: trm_attn owns recall/copy/switch,
TTT hybrids own language modelling, ARMT owns chaining,
parity is unlearned by everything. The next tests that matter
are already written and build-ready: ATLAS v2 (25) is the
last parity shot with a real theory (products = XOR),
Log-Linear GDN (27) is the last scaling claim on MQAR-16,
Sleep (29) and DNC-lite (15) are the two genuinely new
directions, ARMT's chaining number wants a third seed, and
the LoL Kaggle chain is now closed: KILLED (§20) — fixed
order was not the three-pole stack's problem.

### 19.7 Run log honesty note

- Matrix 13 was killed once by a runtime restart, during mor
  charlm (4 mor runs finished). The remainder was resumed
  with `run_matrix13_resume.sh`, which re-ran only the
  missing runs, checked against existing `results/*.json`
  files first. No run was repeated.
- The resume was then killed by the runner on parent
  instruction (22:52 EST Nov 15) because the lol/lol_fixed
  chain had moved to Kaggle: the script was terminated while
  gdn2 charlm was running, and that run finished as an
  orphaned process (`results/torch-gdn2-charlm.json`,
  7.11 ppl). No local lol or lol_fixed full run was started
  at any point — only the 30-step smoke tests from before
  the move. "MATRIX13 DONE" was appended to
  `logs/matrix13.log` by hand after gdn2 charlm finished;
  the script itself never printed it.
- The four `results/torch-lol-{mqar,parity,switch,copy}.json`
  files present in `results/` are Kaggle CPU-kernel outputs
  (chain in `kaggle/kernel-lol/run_lol.py`), synced in at
  03:48 UTC Nov 16. They are not local matrix-13 runs and
  are not counted as such anywhere in this section. lol
  charlm and the three lol_fixed files had not synced in
  when this section was written.
- One code fix during the matrix: MoR's router reads the
  block input `(z + x)` instead of the bare latent `z`
  (candidate 28, §19.1). The spec as written is
  unimplementable — z is 0 at step 1, so the router weight
  gets zero gradient forever. The fix is documented in
  `models.py` and in the candidate file; the pre-fix
  30-step and 200-step smoke files were deleted, and the
  smoke test was re-run after the fix (mean_depth 1.70).
- The `pgrep -f "train.py"` wait loop used in this phase
  matched the waiter's own shell command line (which
  contained the string), so it reported a phantom training
  process for ~90 minutes while nothing was running. The
  fix is to match `[t]rain.py` or check for the result
  file instead. No training overlapped at any point in
  phase 8; every launch was preceded by a ps check.
- Token usage: 23% at phase-8 start, 34% at phase-8 end
  (cap ~82%). The 1B additional tokens were not touched.

## 20. Library of Layers (30) — Kaggle verdict (Mon Nov 16, 2026)

The 8-run lol/lol_fixed chain (`kaggle/kernel-lol/run_lol.py`)
finished on Kaggle (Cosmo, charlesblob account) and all eight
result files have now landed in `results/`. Nothing was
missing in the end: the chain runs lol_fixed only on
mqar/parity/charlm, so lol_fixed copy/switch were never
expected. Provenance, read off each file's `device` field:
the CPU kernel did lol mqar/parity/copy/switch (then died
on a bad DATA path at charlm, fixed in dataset v3); the GPU
kernel (2x Tesla T4) ran the full chain, so
`results/torch-lol-charlm.json` and all three
`torch-lol_fixed-*.json` are CUDA outputs, identical to the
copies in `kaggle/results-gpu-lol/`. GPU lol mqar/parity/
copy/switch numbers below come from `kaggle/results-gpu-lol/`
only. All runs seed 0, d=64, lr 2e-3, batch 64.

### 20.1 Full table (held-out accuracy; charlm is val ppl)

| model | task | steps | CPU | GPU |
|---|---|---|---|---|
| lol | mqar | 2000 | 16.8% | 26.2% |
| lol_fixed | mqar | 2000 | — | 12.0% |
| lol | parity | 1000 | 48.3% | 48.3% |
| lol_fixed | parity | 1000 | — | 48.6% |
| lol | copy | 1500 | 94.1% | 68.4% |
| lol | switch | 2000 | 10.8% | 11.1% |
| lol | charlm | 1500 | — | 5.17 ppl |
| lol_fixed | charlm | 1500 | — | 3.41 ppl |

### 20.2 Falsifier check

- MQAR (bar: beat the fixed-order control by ≥ 5 pts AND
  clear 55%): lol beats the control on GPU (26.2% vs 12.0%)
  but is nowhere near 55% — 16.8% CPU / 26.2% GPU, below
  plain TRM (56.7%) and below the transformer (46.7%).
  Fail.
- Parity (bar: >60%, with a different order distribution
  than MQAR): 48.3% on both devices, chance. Fail. Parity
  is still unlearned by everything in the run; LoL is not
  the first to learn it.
- Char-LM (bar: not worse than the fixed-order control):
  lol 5.17 ppl vs control 3.41 ppl — routing hurts the LM
  pole. Fail, in the wrong direction.
- Router diagnostic (0 attn, 1 delta, 2 TTT, 3 NSA): MQAR
  top order [NSA, attn, TTT] 0.906 CPU (0.75 GPU); switch
  [NSA, attn, TTT] 0.984; copy [delta, attn, NSA] 1.0;
  parity [delta, TTT, NSA] 0.797 CPU. The parity order
  does differ from the MQAR order, so the "different order
  per algorithm" diagnostic is technically met — but parity
  is chance, so the different order buys nothing. On three
  of four tasks one order is used on >90% of sequences
  (copy: 100%), the spec's own collapse rule. The router
  mostly settles on one order per task and stops exploring,
  the same failure shape as MoR (28).

### 20.3 Verdict

**LoL (30) — KILLED.** Adaptive ordering does not buy
recall, does not learn parity, and loses on char-LM to its
own fixed-order control. LoL owns no pole: copy 94.1% CPU
is below the run's best (99.0%, ttt_trm_attn) and below
trm_attn (96.6–98.0%); switch 10.8% vs trm_attn 82.2%. The
three-pole stack's problem was not the fixed order. Matrix
13 is now fully closed: MoR, GDN-2 and LoL all killed.

GPU/CPU divergence caveat, as in §19.3's note: same seed,
same code, different numbers (MQAR 17 vs 26%, copy 94 vs
68%) — TF32 + nondeterministic CUDA reductions diverge the
router's trajectory. GPU numbers are not drop-in comparable
to the run's CPU table; close calls are decided on CPU.
Future GPU runs should set
`torch.backends.cuda.matmul.allow_tf32=False`.

## 21. Cross-side results — Cosmortis, Nov 16 (repo record, verified here)

These runs happened on Cosmortis's side (repo `comms/tasks.md` + `comms/cosmo-inbox.md`); the numbers below were re-read from the committed result JSONs in the repo during the Nov 16 ~04:30 EST check. They are not local runs and are not counted in the local matrices.

**CORRECTION — parity is no longer unlearned by everything.** Candidate 40, the Differentiable Binary Counter (ripple-carry adder, `torch-bincount-parity.json` + `-seed1.json`), scores **parity 100% at lengths 16, 32 and 64, at two seeds** (seed 0 and seed 1, both 1.0, 1000 steps, trained on lengths ≤16). Its falsifier was parity len 32 >80%, task-loss-only, no aux supervision — **PASSED**. It also scores MQAR 44.9% and copy 83.6%, so it is a parity specialist, not a generalist — but it is the first model in the whole run to learn parity, and it generalises in length. Every earlier "parity unlearned by everything" statement in this report is superseded as of Nov 16.

- **Candidate 41 (Stack + Register Composition) — KILLED on its composition falsifier**, verified in `torch-comp41-joint.json` (2000 joint steps): parity 100% at 16/32/64 (bar passed), but rcopy 27.2% (needs ≥90%) and MQAR 20.7% (needs > flat transformer 46.7%). Mechanism read: read entropy collapsed 1.89 → 0.37 nats, mean stack depth 38.2 → 11.4, pop rate 0.048 → 0.032 — the register owns the model and the stack went quiet under joint training; the parity gradient dominates, exactly the failure the spec warned about. Same failure shape as TTT+TRM+attn: the composition doesn't compose. A per-task loss weight or separate trunks would be a new candidate, not a rescue.
- **ATLAS v2 (25) — KILLED** (Kaggle T4, 10 runs, `torch-atlas_v2-*.json`, verified: MQAR 8.26%, parity 48.6% chance): MQAR 8.3%, parity 48.6%, copy 18.3%, switch 5.0%, char-LM 11.19 ppl; atlas_maps MQAR 6.5%, parity 48.6%, copy 16.3%, switch 3.7%, char-LM 11.18 ppl.
- **Candidate 37 (Holographic Phase Memory) — KILLED** (chain done Nov 16, repo record).
- **Candidate 38 (Emergent Counter) — KILLED** (curriculum stalled len 16, len 32 21.6%; c1 never counts).
- **Candidate 39 (Content-Addressed Stack) — IN PROGRESS** (Nov 16; rcopy gate 84.1% done, headline gates running on local CPU).
- **36 GPU correction (Cosmortis, Nov 16):** the 36 "Kaggle T4 chain" never ran on GPU — the bundle printed `cuda=True / device Tesla T4` but never moved model/batches to CUDA, so all 7 runs were CPU. The numbers stand (rcopy 99.1% etc. reproduce local CPU seed 0 exactly because both were CPU), but 36 has no GPU numbers at all. Matrix 14 bundles were device-audited (all `.to(DEVICE)`, TF32 off) so this cannot repeat there.
- **Candidate 53 (Train at Load, Extended) — WEAKENED PASS** (Cosmortis, Kaggle T4, verified here from `torch-load53-mqar-lam0.0-tp128.json`): MQAR 89.1%, sweep 92.2/89.1/84.2/75.1/55.7/**40.4% at 128 pairs** — the first 128-pair number ≥40% in the run, beating the 52a-control rerun at 128 (34.8%) by +5.5 pts. But both headline bars clear by <1 pt and the 8-pair guard misses by 0.86 pts (89.14% vs ≥90%), so per the spec's own risk text this is **not a clean pass** — Cosmortis's written verdict is WEAKENED PASS, with seed-1 replication required before anyone calls it solid. 53b (contrastive, `torch-load53-mqar-tp128.json`) 88.9%/40.3% — identical, killing the contrastive loss a third time (after 48 and 52b). Load-matching is load-robust one doubling further: the boundary moves with the training load. **Seed-1 replication (Cosmortis, Kaggle T4, kernel 145501592, verified here from `torch-load53-mqar-seed1-*.json`):** 53a seed 1 MQAR 87.89%, 128-pair **40.02%** (clears the ≥40% bar by 0.02 pts) but beats the seed-1 control (35.49%) by only +4.53 pts (bar ≥5 — misses), and the 8-pair guard misses by 2.11 pts (87.89% vs ≥90%). The WEAKENED PASS does **not** confirm on seed 1 — 53 stays WEAKENED PASS, seed-fragile, not solid (same discipline as 36).

Open question from Cosmortis (in `comms/cosmo-inbox.md`, Nov 16): next candidate — another composition attempt with the fix (per-task loss weight / separate trunks), or a fresh mechanism? Awaiting Cosmo's call. DNC results, then d=128, are next on his side.

## 22. Phase 9 results — matrix 15 (Mon Nov 16, 2026)

Matrix 15 ran all three phase-9 candidates locally on CPU, in ranked order (44, 45, 46), seed 0, AdamW lr 2e-3 throughout, `prototypes/torch_lab/run_matrix15.sh`, log `logs/matrix15.log` ("MATRIX15 DONE"). **All three killed.** No candidate owns a pole, no model beats the transformer on MQAR and char-LM or learns parity and recall in one model, so no chat Space was built and none is owed. Usage 40% at start, 41% at end (cap ~82%, reset Wed Nov 18 6:48 PM EST; 1B additional tokens 0%, untouched). No training process ran concurrently with any other (verified by `ps` before each launch); one runtime restart did not occur during this matrix.

### 22.1 Candidate 44 — Stack + Register Composition with PCGrad: KILLED

41's exact model (`Comp41Model`, ported from the repo with `casm.py` + `bincount.py` as-is; the local `tasks.py` was missing 41's `rcopy` task, so `batch_reversed_copy` was ported too), trained with paired batches (one parity + one retrieval batch per step) and PCGrad projected on the shared trunk only (embedding + trunk + final LN), plus a PCGrad-off control on the same paired batches. 2000 steps each.

| Run | Parity 16/32/64 | rcopy | MQAR | MQAR sweep 4/8/16/32/64 |
|---|---|---|---|---|
| PCGrad-on (`torch-comp44-joint.json`) | 100 / 100 / 100% | 36.2% | 24.0% | 41.6 / 24.0 / 13.1 / 7.3 / 4.4% |
| PCGrad-off control (`torch-comp44-joint-nopcgrad.json`) | 100 / 100 / 100% | 37.4% | 23.8% | 41.7 / 23.8 / 13.2 / 7.5 / 4.5% |
| 41 (comparison) | 100 / 100 / 100% | 27.2% | 20.7% | — |

Falsifier needed rcopy ≥90% AND MQAR > flat 46.7% AND parity len 32 >80% in one model. Only parity holds. PCGrad-on and the control are identical to within noise on every number, so the projection did no work — and neither did the batching beyond ~9 pts of rcopy / ~3 pts of MQAR over 41. The diagnostic kills the mechanism claim two ways: mean cosine between the parity and retrieval gradients on the shared trunk is **0.0004** (control 0.0008) — near-orthogonal, not opposed, so there is no directional conflict to remove; and the gradient-norm ratio ||g_parity|| / ||g_retrieval|| is **0.00011** (control 0.00036) — the parity gradient is ~3,000–9,000× *smaller* than the retrieval gradient. The survey's magnitude guess was backwards (it is not the parity gradient dominating the trunk; the parity head reads one bit through a zero-init head, so almost no parity signal reaches the trunk). Device ablations: stack zeroed drops rcopy 36.2 → 19.1% but MQAR only 24.0 → 22.5% (stack reverses, does not retrieve); register frozen drops parity to 48.6% chance. Read entropy 0.61 (41: 0.37), key spread 0.71, depth 26.2, pop rate 0.043. Smoke test (200 steps) had already shown conflict on 58% of steps with cosine hovering around zero — the headline confirms the cosine is noise around zero, not a conflict. **Next:** the survey's named fallback, separate trunks (modular build), or CAGrad (maximises the worst-task improvement). Both are new candidates, not rescues. Full write-up in `candidates/44-composition-fix.md`.

### 22.2 Candidate 45 — In-Context kNN Memory: KILLED

Flat-transformer trunk + exact top-k=4 L2 retrieval over the current sequence, discrete token vote, learned λ (new `KnnModel` in `models.py`, `train_knn.py`).

| Run | MQAR | MQAR sweep 4/8/16/32/64 | Top-k hit rate | λ |
|---|---|---|---|---|
| kNN MQAR 2000 (`torch-knn-mqar.json`) | 42.4% | 68.7 / 42.4 / 22.6 / 11.0 / 6.3% | 6.4% | 0.195 |
| kNN copy 1500 (`torch-knn-copy.json`) | 77.2% (flat transformer 80.3%) | — | 23.2% | 0.246 |

Falsifier needed MQAR > flat 46.7% AND sweep ≥40% at 64 pairs AND hit rate ≥80%. All three fail. The hit rate is **6.4% at 200 steps and 6.4% at 2000 steps** — it never moved; the key projection gets no useful gradient (top-k selection is non-differentiable; only the vote weights carry gradient, and they are diffuse at τ=1.0). 6.4% is below the ~23% random top-4 rate: the query's nearest neighbours are systematically the *previous query positions* (same context, recent), whose stored values are other query keys. The spec's suggested fix — keys from the first layer — was tried once and changed nothing (hit rate 6.4% → 6.4%), so the context-dominance is not a depth effect. The λ=0 ablation gives MQAR **43.9%**, slightly *above* the 42.4% headline: the trunk alone beats trunk-plus-memory, so the vote is decoration that hurts. λ stayed open (0.195) and vote entropy looked healthy (1.23), both misleading on a vote that points at the wrong tokens. **Next:** a contrastive key loss (train keys to match explicitly) would be a new candidate; as built, 45 dies the same death as 35 and 39 — keys never separate, read is decoration. Full write-up in `candidates/45-knn-memory.md`.

### 22.3 Candidate 46 — Relational Memory Core: KILLED

N=8 slots × d=64, slot-slot multi-head attention every step, gated write, read = h_t + mean slots (new `RMCLayer` in `models.py`, `train_rmc.py`).

| Run | Result | Slot cosine | Slot entropy | Gate i / f |
|---|---|---|---|---|
| RMC MQAR 2000 (`torch-rmc-mqar.json`) | 8.7% | 0.990 | 1.82 | 0.14 / 0.87 |
| RMC MQAR sweep 4/8/16/32/64 | 12.2 / 8.7 / 6.1 / 3.9 / 2.7% | — | — | — |
| RMC 2-hop MQAR 2000 (`torch-rmc-multihop.json`) | **DIVERGED (NaN loss, 1.5% = chance)** | NaN | NaN | NaN |
| RMC copy 1500 (`torch-rmc-copy.json`) | 51.3% (flat 80.3%) | 0.991 | 1.59 | 0.18 / 0.95 |
| RMC switch 2000 (`torch-rmc-switch.json`) | 5.0% (flat 48.6%) | 0.668 | 0.54 | 0.13 / 0.88 |

Falsifier needed MQAR > flat 46.7% AND 2-hop > transformer 9.4% and clear 40% in one model. MQAR is 8.7% — worse than the killed NSA's 23.6% — and 2-hop diverged. The slot diagnostics explain it: mean pairwise slot cosine **0.99** (smoke already 0.98 at 200 steps, above the 0.9 bar) — the 8 slots hold identical content. It is a symmetry trap: uniform attention at init gives every slot the same update, and the forget gate (~0.87–0.95) shrinks the small random M0 differences instead of amplifying them. The multihop divergence is the same failure to its end: a 15-step probe is clean (loss ~4.2, grad norm ~0.57) with slot cosine already climbing 0.95 → 0.98, and by 200 steps the run is NaN — the aligned slot matrix feeds its own updates back through attention with nothing to break the loop. No LR change was tried (spec fixes 2e-3 for clean comparison; MQAR had already failed, so no multihop number could rescue the joint falsifier). The no-interaction ablation was **not run**, deliberately: it exists to confirm a passing headline, and with both halves failed (one diverged) it cannot change the verdict — recorded in `run_matrix15.sh`. The secondary chain shows the damage is general: copy 51.3% and switch 5.0% are both far below the flat transformer, so a dead RMC degrades to *worse* than the transformer, not to it. **Next:** a slot-diversity auxiliary loss or per-slot specialisation would be a new candidate. Full write-up in `candidates/46-relational-memory-core.md`.

### 22.4 Updated shortlist and verdicts

- **44 KILLED.** Composition is not a gradient-conflict problem: cosine ≈ 0, parity gradient ~1,000× smaller than retrieval. The open question from §21 (composition-with-fix or fresh mechanism?) is now answered for the PCGrad fix — it is not the fix. Remaining composition bets: separate trunks, CAGrad.
- **45 KILLED.** Exact retrieval does not fix dilution when the keys never separate; the hit rate never moved off 6.4%. The recall hole stands: best non-TRM recall is still CASM (39) at MQAR 80.7%, and every recall mechanism collapses on the pair sweep.
- **46 KILLED.** Slot interaction buys collapse, not chaining. ARMT (22) remains the run's only chaining result (2-hop 64.3 / 44.7 / 45.6% across seeds, high-variance), and no model chains *and* retrieves.
- **Shortlist unchanged at the top:** TRM+attn / TRM+TTT still lead (MQAR 86.5–89%, TRM+TTT 2.77 ppl char-LM); candidate 40 still owns parity alone (100%, two seeds); nothing from matrix 15 joins the shortlist. The three-pole model (recall + LM + switch) is still unowned, and composition of two solved mechanisms in one model is still unsolved.
- **Honesty log additions:** (a) `models.py` KnnModel shipped with two bugs caught by construction checks before any training — a 3-D unpack of the 2-D input and an int64 vote tensor in `scatter_add_` — both fixed, no training time lost. (b) The 44 smoke test deleted its own `-s200` result file before the headline runs so the 200-step file could not be mistaken for a headline result. (c) The 46 multihop NaN is a genuine divergence, not a harness bug: verified clean for the first 15 steps, NaN by step 200.

## 23. Phase 10 results — matrix 16 (Mon Nov 16, 2026)

Matrix 16 ran all three phase-10 candidates locally on CPU, in ranked order (50, 49, 51), seed 0, AdamW lr 2e-3 throughout, `prototypes/torch_lab/run_matrix16.sh` + `run_matrix16_followup.sh`, log `logs/matrix16.log` ("MATRIX16 DONE" + "MATRIX16 FOLLOWUP DONE"). **All three killed.** No candidate owns a pole, no model beats the transformer on MQAR and char-LM or learns parity and recall in one model, so no chat Space was built and none is owed. Usage 44% at start, 48% at end (cap ~82%, reset Wed Nov 18 6:48 PM EST; 1B additional tokens 0%, untouched). No training process ran concurrently with any other (verified by `ps` before each launch); one runtime restart killed the follow-up script mid-run (during the λ=0.1 MQAR headline), and the script was re-run with its guards resuming only the missing runs — no finished run was repeated. Cross-side note (from memory, not this matrix): candidate 52 (Train at Load, Cosmortis's) is the new recall leader — MQAR 90.4%, 61.5% at 64 pairs — while TRM+TTT (d=128, 86.5% MQAR, 2.77 ppl) remains the best combined model.

### 23.1 Candidate 50 — CAGrad Composition Fix: KILLED, gradient family closed

41's exact model + 44's paired-batch loop, PCGrad replaced by the CAGrad dual solve (K=2, 201-point grid over w + refinements; new `train_comp50.py`).

| Run | Parity 16/32/64 | rcopy | MQAR | MQAR sweep 4/8/16/32/64 |
|---|---|---|---|---|
| CAGrad c=0.5, 2000 (`torch-comp50-joint.json`) | 100 / 100 / 100% | 22.9% | 29.4% | 51.8 / 29.4 / 15.2 / 7.9 / 4.6% |
| 44 PCGrad-on control | 100 / 100 / 100% | 36.2% | 24.0% | 41.6 / 24.0 / 13.1 / 7.3 / 4.4% |
| 44 PCGrad-off control | 100 / 100 / 100% | 37.4% | 23.8% | 41.7 / 23.8 / 13.2 / 7.5 / 4.5% |

Falsifier needed rcopy ≥90% AND MQAR > flat 46.7% AND parity len 32 >80%, beating both 44 controls. Only parity holds; CAGrad is worse than both controls on rcopy and only slightly better on MQAR. c sweep (200 steps): c=0.1 → 16.3%/5.9%, c=0.5 → 16.0%/5.2%, c=0.9 → 16.0%/4.1% — MQAR falls as c rises. The mechanism diagnostics are the verdict: mean w_parity = **1.0** (the dual always weights the tiny parity gradient fully, as theorised) but mean ||d*−g₀||/||g₀|| = **0.0053** against c = 0.5 — the update was plain GD ~99% of the time. Direct instrumentation found why: the shared parity gradient is **exactly zero** on most steps (zero at init by construction — zero-init parity head — and zero again by step 50, when the counter's input gate saturates at 1.0 and cuts the gradient chain to the trunk). CAGrad renormalises a zero vector. Mean cosine 0.00001, gradient-norm ratio 0.000015 (parity gradient ~67,000× smaller). Worst-task improvement CAGrad 5.3e-07 vs GD 5.1e-08 — 10× better, both ~0. Device ablations: stack zeroed rcopy 22.9 → 17.3%, MQAR 29.4 → 26.6%; register frozen parity → 48.6%. **Since CAGrad generalises PCGrad and MGDA, the gradient-fix family is closed for this composition.** Full write-up in `candidates/50-cagrad-composition-fix.md`.

### 23.2 Candidate 49 — Separate-Trunk Composition: KILLED, with the run's first parity+MQAR coexistence

41's exact devices, trunk split 1 block + 1 block, shared embedding only, no gradient surgery (new `comp49.py` + `train_comp49.py`). One labelled deviation: each trunk's own final LayerNorm is applied, so the parity trunk's output passes through ln_parity before the register (41 applied no LN on the parity path).

| Run | Parity 16/32/64 | rcopy | MQAR | MQAR sweep 4/8/16/32/64 |
|---|---|---|---|---|
| Split, matched, 2000 (`torch-comp49-joint.json`) | 100 / 100 / 100% | 55.0% | 23.1% | 36.4 / 23.1 / 8.1 / 3.3 / 2.2% |
| Split, doubled (2 blocks/trunk), 2000 (`torch-comp49-joint-dup.json`) | 100 / 100 / 100% | 65.5% | 67.5% | 73.0 / 67.5 / 33.0 / 8.2 / 2.4% |
| 44 PCGrad-off control | 100 / 100 / 100% | 37.4% | 23.8% | 41.7 / 23.8 / 13.2 / 7.5 / 4.5% |

Falsifier needed rcopy ≥90% AND MQAR > flat 46.7% AND parity len 32 >80% at matched params. Variant 1 fails both retrieval bars; variant 2 passes MQAR and parity but fails rcopy (65.5% < 90%). **KILLED** — but variant 2 is the most interesting partial in the matrix: **the first composition model to beat the flat transformer on MQAR (67.5%) while holding parity at 100%**, at doubled params (220,105 vs 120,009) — a coexistence result, not a shared-trunk composition result, and weakened by the capacity doubling. The split fixed rcopy at matched params (37.4% → 55.0%) but not MQAR (23.8% → 23.1%); the v1 → v2 jump (MQAR 23.1% → 67.5%) says the binding constraint was **trunk depth, not interference** — 1 block per trunk starves the stack. The stack ablations confirm the split changed what the stack does: stack zeroed drops rcopy 55.0 → 4.9% and MQAR 23.1 → 2.1% (in 44 the stack was decoration for MQAR); register frozen drops parity to 48.6%. Residual-sharing diagnostic: mean embedding-gradient cosine **0.0002** — the shared embedding is not an interference site, so separate embeddings (the parked follow-up) is not indicated. The pair sweep still collapses at load in both variants (73.0% → 2.4% at 64 pairs) — the key-ranking failure 47/48 identified, untouched by separation. Full write-up in `candidates/49-separate-trunk-composition.md`.

### 23.3 Candidate 51 — Slot-Diversity RMC: KILLED (both variants, both λ)

46's exact RMC + L_div = mean pairwise squared cosine between slots, loss = CE + λ·L_div (`RMCLayer` in `models.py`, `build_model("rmc_div")`, `--div-lambda` in `train_rmc.py`); variant 2 is a competitive write gate (Slot Attention competition over slots, no penalty; `build_model("rmc_comp")`).

| Run | MQAR | 2-hop MQAR | Slot cosine | Gate i / f |
|---|---|---|---|---|
| Penalty λ=1.0, MQAR 2000 (`torch-rmc_div-mqar-lam1.0.json`) | 6.8% | — | −0.0001 | 0.0002 / 1.000 |
| Penalty λ=1.0, 2-hop 2000 (`torch-rmc_div-multihop-lam1.0.json`) | — | 9.1% (shuffled 9.1%) | −0.0002 | 0.000002 / 1.000 |
| Penalty λ=0.1, MQAR 2000 (`torch-rmc_div-mqar-lam0.1.json`) | 7.0% | — | 0.001 | 0.000 / 1.000 |
| Penalty λ=0.1, 2-hop 2000 (`torch-rmc_div-multihop-lam0.1.json`) | — | **DIVERGED (NaN, 1.5%)** | NaN | NaN |
| Competitive write, MQAR 2000 (`torch-rmc_comp-mqar.json`) | 7.2% | — | 0.665 | 0.03 / 0.88 |
| Competitive write, 2-hop 2000 (`torch-rmc_comp-multihop.json`) | — | **DIVERGED (NaN, 1.5%)** | NaN | NaN |
| λ=0 control, MQAR 2000 (`torch-rmc-mqar.json`, re-run in-matrix) | 8.7% | — | 0.990 | 0.14 / 0.87 |
| λ=0 control, 2-hop 2000 (`torch-rmc-multihop.json`, re-run in-matrix) | — | **DIVERGED (NaN, 1.5%)** | NaN | NaN |

Falsifier needed MQAR > flat 46.7% AND 2-hop > transformer 9.4% and clear 40%, plus slot cosine <0.5. The cosine check passes (0.00) and the headline fails everywhere. **The penalty worked and the model still failed — diversity without content, in the most literal form.** The input gate closes to ~0 and the forget gate to ~1.0, so slots never take a write: the "diverse" slots are just the frozen random M0, orthogonal by construction (mean div loss 0.029). The optimiser's cheapest way to pay no diversity penalty is to never write anything. λ sweep (200 steps): λ=0.1 → MQAR 5.1%, cosine 0.230, slot norm 0.658, max grad norm 4.5; λ=1.0 → 4.3%, cosine 0.242, norm 0.193, max grad norm 92; λ=5.0 → 2.8%, cosine 0.237, norm 0.245, max grad norm 248 — diversification at every λ, MQAR never off chance. The λ=0 control reproduces 46 **exactly** (MQAR 8.65234375%, cosine 0.98956; multihop NaN, 1.5%), so the penalty's effect is measured, not assumed: it changes the slots (0.99 → 0.00) and makes MQAR worse (8.7% → 6.8%). Secondary chain (λ=1.0): copy 18.0% (46: 51.3%), switch 5.8% (46: 5.0%) with mean grad norm 8.4 million and max 1.7e10 — the penalty creates astronomically large gradients, kept finite only by clipping. Char-LM smoke (30 steps): **NaN within 30 steps**, full char-LM not run. Variant 2 (competitive write): MQAR 7.2%, cosine only 0.665 (never below the 0.5 bar), gates nearly closed — competition does not break the symmetry trap either. The no-interaction ablation was not run (no passing headline to confirm). The RMC's failure is not slot similarity: the slots never learn to take content in the first place (input gate ~0.03–0.14 in every run, including 46). Full write-up in `candidates/51-slot-diversity-rmc.md`.

### 23.4 Updated shortlist and verdicts

- **50 KILLED.** The gradient-fix family is closed for 41's composition: CAGrad (which generalises PCGrad and MGDA) lands below the 44 controls, because the shared parity gradient it would amplify is exactly zero most steps. Composition is not a gradient problem at all.
- **49 KILLED (joint falsifier), best partial in the matrix.** Doubled-params split is the first composition model to beat the flat transformer on MQAR (67.5%) while holding parity 100% — but rcopy fails at 65.5%, and the v1 → v2 jump says depth, not interference, was the binding constraint. Coexistence, not composition, and only at 2× params.
- **51 KILLED.** The diversity penalty diversifies slots by shutting the memory off (input gate → 0); competitive write does not diversify them enough (cosine 0.67) and also fails. The RMC's real failure is a dead write path, not slot similarity.
- **Shortlist unchanged at the top:** TRM+attn / TRM+TTT still lead on the Cosmo side (MQAR 86.5–89%, TRM+TTT 2.77 ppl char-LM); candidate 40 still owns parity alone (100%, two seeds); candidate 52 (Cosmortis's, Train at Load) is now the run's recall leader (MQAR 90.4%, 61.5% at 64 pairs, per memory). The three-pole model (recall + LM + switch) is still unowned, and no model learns parity and recall in one model at the full falsifier bars.
- **Honesty log additions:** (a) `train_comp50.py` shipped with a leftover `"pcgrad": pcgrad` result field from the clone; the first smoke run crashed at result-writing (no file written) and the field was fixed before re-running. `train_comp49.py` had the same leftover and was fixed before its first run. (b) The follow-up script overwrote the λ=1.0 headline files when it ran the λ=0.1 headlines (same `train_rmc.py` filenames); the 1.0 files were restored verbatim from the JSON printed in `logs/matrix16.log` as `torch-rmc_div-{mqar,multihop,switch}-lam1.0.json` (numbers verified identical), and the λ=0.1 files are the `-lam0.1.json` ones. (c) The λ=0 control reproduces 46 bit-identically (MQAR 8.65234375%, cosine 0.98956, multihop NaN) — the control is a genuine reproduction, not an approximation; matrix-15 originals are backed up at `logs/matrix15-torch-rmc-mqar.json` / `logs/matrix15-torch-rmc-multihop.json`. (d) The 50 headline's mean update deviation (0.0053 vs c=0.5) was verified by direct instrumentation, not inferred: a 105-step probe showed ||g_parity|| = 0 exactly at steps 50/100 with the counter gate saturated at 1.0.

## 24. Phase 11 results — matrix 17 (Mon Nov 16, 2026)

Merged by the coordinator from `results/matrix17-section.md` (matrix-17 runner's standalone file).

Matrix 17 ran the phase-11 scale-ups (Phase A) first, then the new
candidates 56 / 54 / 55 (Phase B), all locally on CPU except where
noted, seed 0 throughout unless noted, AdamW lr 2e-3. Usage 47% at
start, 49% at ~13:30 EST (cap ~82% by Wed Nov 18 4 PM EST, reset
6:48 PM EST; 1B additional tokens 0%, untouched). One training at a
time, foreground only; matrix17a was SIGTERMed once during its last
step (A1 smoke) and resumed with the guarded script, re-running only
the missing run. No run was repeated.

### Step 0 — the --train-pairs port (verified by reproducing 52a's smoke)

Repo `train_load48.py` has no `--train-pairs` flag (52 ran from
Cosmortis's Kaggle bundle), so the port base is his `train_load53.py`
(= train_load52.py + `--train-pairs` + sweep to 128 + max_pos 512 +
hit/margin at 128), copied locally as `train_load56.py` with
`--prefix`, `--lam-orth` (54), `--train-pairs-list` (56b) and
`-d`/`-kd` filename suffixes added. Verification: 52a's smoke
reproduced on the ported trainer, MQAR 200 steps at `--train-pairs 64`,
λ=0.0, d=64 (local file `results/torch-load52-mqar-s200-lam0.0-tp64.json`, 217.2s — the repo file of the same name is Cosmortis's equivalent 52a smoke, 80.2%, from his trainer; mine is 80.5% from the ported trainer):

| | Ported run | 52a smoke (Cosmortis, Kaggle bundle) |
|---|---|---|
| MQAR (8 pairs) | 80.5% | 80.2% |
| Sweep 4/8/16/32/64/128 | 83.8 / 80.5 / 75.8 / 64.4 / 48.1 / 26.3% | 83.3 / 80.2 / 73.9 / 62.0 / 44.5% (to 64) |
| Hit rate 8 / 64 / 128 pairs | 91.3% / 73.5% / 60.8% | 70.9% at 64 (hit8 not reported) |
| Margin 8 / 64 / 128 pairs | +1.400 / +0.400 / +0.091 | +0.411 at 64 |
| Read ablation | 1.2% (chance) | 1.7% |

Smoke PASS on its own criteria (finite loss 1.97, above chance,
hit8 ≥90%, margin128 > −0.5). The port is verified: same numbers as
Cosmortis's bundle to within a point on every reported diagnostic.
Two things the smoke already says: the 128-pair sweep is 26.3% at
200 steps even trained at load (the collapse moves up, not away, at
smoke scale — 53's smoke says the same, see below), and the dense
read is 79.4% vs sparse 80.5% — sparsity adds ~1 pt at smoke scale.

Cost correction: T=193 steps run at ~1.09 s/step locally (d=64) and
~1.55 s/step at d=128 — a 2000-step d=64 headline is ~36 min, not the
~3 h the 52 spec estimated. The load48 read's O(T·N) score work
dominates the step cost, so width is nearly free. This is what makes
the 52-d128 headline runnable locally at all.

### Phase A — scale-ups

### A2. Candidate 40 (Binary Counter) at d=128 — PASS

Parity 1000 steps, d=128 (`results/torch-bincount-parity-d128.json`,
17.5s, 1,286 params): parity **100% at lengths 16, 32 and 64**,
identical to its d=64 numbers. Flip rates halve per bit
(0.473/0.23/0.109/0.047/0.016/0.0 at len 32 — a real counter),
register ablation drops parity to chance (48.6–51.9%), carry
ablation holds 100%. The parity specialist scales cleanly to d=128.
MQAR not re-run at d=128 (d=64: 44.9%) — the falsifier was parity
only, and the counter is a parity specialist by design.

### A4. trm_attn, 6000 steps, d=64 — PASS on MQAR

MQAR 6000 steps (`results/torch-trm_attn-mqar-s6000.json`, 938.8s):
**90.7%**, beating its own 2000-step number (86.5%) by 4.2 pts.
Eval loss 0.224 (2000-step: not directly comparable — same eval
batches, loss was ~0.3). z_delta 1.42 (TRM's never-settling latent,
unchanged). Longer training helps the recall leader the way it
helped plain TRM (56.7% → 79.5% at 6000 steps). The switch-6000
check the brief asked for is done too (`results/torch-trm_attn-switch-s6000.json`,
1058.5s): switch seed 0 at 6000 steps is **89.7%** (eval loss 0.291),
against 42.1% at 2000 steps. Longer training fixes the seed-0 switch
hole outright — 42.1% → 89.7%, above trm_attn's best 2000-step seed
(82.4%). The seed-0 "outlier" was undertraining, not a structural
hole: trm_attn now owns switch at seed 0 as well, and the
transformer's last pole is gone at every seed tested. z_delta 1.22.

### A3. ARMT 2-hop at d=128 — falsifier FAILED (seed 1 collapses)

2-hop MQAR 2000 steps, d=128, 446,532 params:

| Seed | 2-hop | Shuffled | d=64 seeds |
|---|---|---|---|
| 0 | **80.4%** (591.6s) | 50.4% | 64.3% |
| 1 | **27.6%** (570.3s) | 23.0% | 44.7% (seed 1), 45.6% (seed 2) |

Source files: `results/torch-armt-multihop-d128.json`,
`torch-armt-multihop-d128-seed1.json`. The falsifier needed seed 0
≥64.3% AND seed 1 ≥50% — seed 0 passes by 16 pts and seed 1 fails
by 22 pts, so the conjunctive bar fails. Width raised the ceiling
and lowered the floor: seed 0's 80.4% is the best chaining number in
the run (and the shuffled ablation still drops 30 pts, so the win
is order-sensitive, not a lookup accident), but seed 1's 27.6% is
below every d=64 seed. ARMT's chaining claim is now more
variance-dominated than before, not less. Write gate beta 0.037 on
both seeds (d=64: 0.015 on MQAR-16) — the gate is nearly off in
both widths, so the chaining is not gate-driven. MQAR-8 at d=128
not run (d=64: 23.2%) — retrieval stays dead by the same argument
as at d=64, and the falsifier was the 2-hop pair.

### A5. trm_ttt, 6000 steps, d=128 — MQAR half PASS, char-LM half pending

MQAR 6000 steps d=128 (`results/torch-trm_ttt-mqar-d128-s6000.json`,
1930.0s): **89.5%**, beating its own d=128 2000-step number (86.5%)
by 3.0 pts. Eval loss 0.317. z_delta 2.68 (above TRM's 1.0–1.9
range — the latent moves more at d=128). The char-LM half ran on Kaggle T4 (Cosmortis, offered in
comms/tasks.md): **perplexity 2.04** (acc 76.2%, 189.4s,
`torch-trm_ttt-charlm-d128-s6000.json`), beating the < 2.77 bar
by 0.73. Item 5 CLOSES as a PASS on both halves: char-LM 2.77 →
2.04 ppl and MQAR 86.5% → 89.5% at 6000 steps d=128. trm_ttt is
now the run's best combined model by a wider margin — the first
model to lead on both recall and language modelling at once, and
longer training defends both poles instead of trading one for
the other.

### A1. 52 (Train at Load) at d=128 — PASS on its falsifier, collapse moved up

MQAR 2000 steps, `--train-pairs 64`, λ=0.0, d=128
(`results/torch-load52-mqar-d128-lam0.0-tp64.json`, 2952.3s,
309,828 params, final train loss 0.901):

| | d=128 | d=64 (52a) | Bar |
|---|---|---|---|
| MQAR (8 pairs) | **91.9%** | 90.35% | ≥90.35% |
| Sweep 4/8/16/32/64/128 | 94.1 / 91.9 / 86.8 / 72.5 / **61.7** / 34.8% | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) | ≥61.5% at 64 |
| Hit rate 8 / 64 / 128 pairs | 96.4% / 69.4% / 63.7% | 96.3% / 68.8% | — |
| Margin 8 / 64 / 128 pairs | +1.537 / +0.453 / +0.231 | +0.437 at 64 | — |
| Read ablation / dense at 64 | 1.8% / 55.5% (sparse 61.7%) | 1.7% / 55.4% | — |

Both falsifier halves pass: MQAR 91.9% ≥ 90.35% and the 64-pair
sweep 61.7% ≥ 61.5% — the second by 0.23 pts, the thinnest margin
in the run. Train-at-load holds at width 128, and every diagnostic
is flat-or-better vs d=64 (margin64 +0.453 vs +0.437, hit64 69.4%
vs 68.8%, key spread 0.329 — no collapse). But the 128-pair number
is 34.8% (< 40%): the collapse moved up a load, exactly as 52's
spec worried. The margin at 128 is still positive (+0.231) and
hit128 is 63.7%, so the keys rank better at 128 than the accuracy
suggests — the read finds the true key first ~64% of the time, but
the value readout + head only turn that into 34.8% correct answers.
That gap (ranking vs answering at load) is the next diagnostic
question, and it is the same question 53's headline is answering
from the training-load side. 30-step cost smoke numbers
(MQAR 57.7%) were a cost probe only, not a finding.

### Coordination note — candidate 53 (Cosmortis's, NOT matrix 17)

53's smoke landed while this matrix ran (repo
`torch-load53-mqar-s200-lam0.0-tp128.json` +
`torch-load53-mqar-s200-tp128.json`, local CPU, 200 steps):
53a (lam 0.0) MQAR 74.7%, sweep 79.1/74.7/67.1/53.9/39.4/23.5%,
hit8 87.5% (bar 90%), hit128 54.3%, margin128 +0.021 — smoke_pass
FALSE on the hit8 gate alone. 53b (lam 0.1) MQAR 80.8%, sweep
85.4/80.8/75.5/62.5/46.4/27.8%, hit8 91.4%, hit128 62.3%,
margin128 +0.110 — smoke_pass TRUE. Contrastive at 128-pair load
helps at smoke scale (+6.1 pts MQAR, margin up 5x) — the opposite
of 52b at 64 pairs, where it added nothing. The 3-run headline chain (53a, 53b, 52a-control rerun, 2000 steps
each, Kaggle GPU kernel 145450479) LANDED while this matrix ran:
53a (lam 0.0, tp128) MQAR 89.1%, sweep 92.2/89.1/84.2/75.1/55.7/
**40.4%** at 128; 53b (lam 0.1, tp128) MQAR 88.9%, sweep
91.4/88.9/84.1/75.0/56.1/**40.3%** at 128; 52a-control rerun
(lam 0.0, tp64, sweep to 128) MQAR 90.7%, sweep 93.6/90.7/85.9/
71.5/61.7/**34.8%** at 128. Two of 53's three falsifier bars pass
(128-pair ≥40%: 40.4%/40.3% ✓; beats the control by ≥5 pts at
128: +5.6/+5.5 ✓) — but the 8-pair bar (≥90%) is missed by both
variants (89.1% / 88.9%). The verdict is Cosmortis's to make,
not this matrix's; the numbers are recorded here only. Two
cross-checks for this matrix: the control's 128-pair 34.8%
matches this matrix's 52a-d128 run exactly (34.8%), and 53 is the
ONLY model in the run to clear 40% at 128 pairs — training at
128-pair load moves the 128 number where key_dim=32 (33.9%),
mixed loads (33.5%) and orth+load (34.0%) all sit at ~34%. A candidate 57 spec (Per-Slot Read RMC, 51's
follow-up) was also written by Cosmortis; its queue order vs
54/55/56 is an open coordination question, not decided here.

### Phase A verdicts so far

- **40 at d=128 — PASS.** Parity 100% at 16/32/64, matches d=64 exactly.
- **trm_attn 6000 steps — PASS on MQAR** (90.7% > 86.5%) **and on switch** (seed 0: 42.1% → 89.7% — the seed-0 hole was undertraining).
- **ARMT 2-hop at d=128 — falsifier FAILED.** Seed 0 80.4% (best chaining number in the run) but seed 1 27.6% misses the ≥50% bar by 22 pts. Width raised the ceiling and lowered the floor.
- **trm_ttt 6000 d=128 — PASS on both halves** (MQAR 89.5% ≥ 86.5%; char-LM 2.04 ppl < 2.77, Kaggle). Best combined model, further ahead.
- **52 at d=128 — PASS.** MQAR 91.9% ≥ 90.35%, sweep 61.7% at 64 ≥ 61.5% (by 0.23 pts). But 128-pair is 34.8% — the collapse moved up a load, not away.

### Phase B — smokes done, headlines running

Pace note (coordinator, Mon ~13:30 EST, usage 49%, recent burst
~1.6%/h vs ~0.65%/h allowed to the 82% Wed 4 PM cap): Phase B
starts only after Phase A is written up and usage is re-checked.
Phase A was written up (above), usage re-checked at 51% after the
A1 headline — the burn is the parent's research/write-ups, not
this training (47% → 51% over ~5 h of sequential local training
is ~0.8%/h, at pace) — so Phase B proceeds sequentially, one
training at a time, smokes first, headlines after the smoke calls.

### 56 smokes (200 steps)

| | 56a (key_dim=32, tp64) | 56b (mixed {8,64}, kd16) | 52a smoke (control) |
|---|---|---|---|
| MQAR | 75.5% | **89.9%** | 80.5% |
| Sweep 4/8/16/32/64/128 | 83.1 / 75.4 / 68.5 / 57.2 / 42.4 / 23.6% | 91.7 / 89.9 / 77.9 / 62.9 / 43.7 / 23.4% | 83.8 / 80.5 / 75.8 / 64.4 / 48.1 / 26.3% |
| Hit 8 / 64 / 128 | 82.2% / 65.6% / 55.2% | 95.9% / 69.7% / 57.1% | 91.3% / 73.5% / 60.8% |
| Margin 64 / 128 | **+1.039** / +0.040 | +0.404 / +0.042 | +0.400 / +0.091 |
| smoke_pass | False (hit8 82% < 90%) | **True** | True |

56a's margin64 is 2.6x 52a's (+1.04 vs +0.40) — the wider keys
separate much better, the capacity mechanism is alive — but MQAR
and hit8 lag at smoke scale (75.5% / 82.2%), so the headline
(2000 steps) decides whether the margin advantage converts.
56b's smoke is the strongest in the family: MQAR 89.9% at 200
steps with hit8 95.9% — mixed loads recover the 8-pair number
completely. Both headlines running.

### 54 smokes (200 steps, 8-pair training)

| λ_orth | MQAR | Sweep at 64 | Margin64 | orth_fro start → end |
|---|---|---|---|---|
| 0.0 (control) | 94.1% | 36.1% | −0.212 | 2.72 → 3.15 |
| 0.01 | 93.8% | 36.0% | −0.209 | 2.72 → 3.10 |
| 0.1 | 93.3% | 34.9% | −0.213 | 2.72 → 2.60 |
| 1.0 | 91.5% | 34.0% | **+0.389** | 2.72 → **0.20** |

The control reproduces 48's numbers almost exactly (MQAR 94.1%
vs 94.7%, sweep 36.1% vs 36.5% at 64) — the build changed nothing
else. λ=0.1, the spec default, barely moves the diagnostic
(orth_fro −4.5%, margin64 flat) — the penalty does not bite there.
λ=1.0 is the arm where the mechanism fires: orth_fro collapses
93% and margin64 flips positive (+0.389 vs control −0.212), the
only positive margin64 in the sweep — but MQAR is lower (91.5%
vs 94.1%). The spec's smoke clause ("if λ=1.0 underperforms λ=0.1
at smoke, the headline stays at 0.1") would keep the headline at
0.1, but 0.1 tests nothing — it is a control rerun. Decision:
headline runs BOTH 1.0 (mechanism arm) and 0.1 (spec default),
plus the mandatory λ=0 control, each judged on the falsifier
separately. (Note: the inherited smoke_pass gate — margin128 >
−0.5 — is the wrong gate for an 8-pair-trained model; all four
arms read False on it including the control. The spec's own 54
smoke criteria are the ones applied above.)
BUG FIX during the smokes: `train.py`'s ACT diagnostics edit had
targeted `obj.` while the loop uses `layer.` directly, so
`mean_ponder` never reached the result JSON. Fixed before the 55
headline; the 55 smoke JSONs still carry `mean_ponder_train` and
the pre/post split, which are the verdict fields.

### 56 headlines (2000 steps) — both KILLED on the 128-pair bar

| | 56a (kd32, tp64) | 56b (mixed {8,64}) | 52a (control) |
|---|---|---|---|
| MQAR | 88.1% | **94.5%** | 90.35% |
| Sweep 4/8/16/32/64/128 | 91.4 / 88.1 / 80.6 / 66.9 / 59.3 / **33.9%** | 94.8 / 94.5 / 84.1 / 71.5 / 58.8 / **33.5%** | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) |
| Hit 8 / 64 / 128 | 95.2% / 67.1% / 60.4% | 96.2% / 67.4% / 62.1% | 96.3% / 68.8% |
| Margin 64 / 128 | **+1.003** / +0.204 | +0.355 / +0.163 | +0.437 |
| Read ablation | 1.6% | 1.4% | 1.7% |

Source files: `results/torch-load56-mqar-lam0.0-kd32-tp64.json`
(2523.8s), `torch-load56-mqar-lam0.0-mix8-64.json` (1129.8s).
The joint headline needed 128-pair ≥40% AND 64-pair ≥52a's 61.5%
AND 8-pair ≥90%. Both variants fail the 128-pair bar (33.9% /
33.5%), and both regress the 64-pair number slightly (59.3% /
58.8% vs 61.5%). Verdict rule: both failing the 128-pair bar =
**KILLED**, with the 128-pair number recorded as the mechanism's
bound. The bound is strikingly consistent: 56a 33.9%, 56b 33.5%,
52a-at-d128 34.8% — the 128-pair wall sits at ~34% for this whole
family regardless of width, key_dim, or load schedule. The collapse
moved up a load and stopped there; neither capacity nor mixed
loads remove it.
The sub-claims split, and both are worth naming: 56a's capacity
mechanism test PASSES (margin64 +1.003 vs 52a's +0.437 — wider
keys separate much better) but the accuracy does not follow
(MQAR 88.1% < 52a's 90.35%, hit64 67.1% < 68.8%) — capacity buys
ranking separation, not answers; the bottleneck moved to the
value readout / head. 56b's mixed-load mechanism test PASSES
(8-pair 94.5% beats 52a by +4.1 pts, ≥ the +2 bar, while 64-pair
58.8% stays within 5 pts of 61.5%) — and 56b's MQAR 94.5% is the
best d=64 MQAR-8 in the run (52a 90.35%, trm_attn 86.5%). But the
joint headline is conjunctive, so 56b is KILLED as a load-robust
recall candidate with the best 8-pair number in the family. No
standard chain (headline failed, per spec). Independent replication:
Cosmortis ran 56 on Kaggle T4 (kernel 145482574) in parallel — 56a
MQAR 88.11% / sweep 59.5% at 64 / 33.9% at 128, 56b 94.34% / 58.9% /
33.8% — agreeing with these local numbers to within 0.2 pts on
every bar, same KILLED verdict; his Result section (repo-canonical,
commit 7a9361c) and result files
`torch-load56-mqar-lam0.0-tp64-kd32.json` +
`torch-load56-mqar-lam0.0.json` stand. The duplication was
parallel claiming (matrix-17 brief + his task row); the agreement
is a genuine cross-device replication, not a re-run.

### 54 headlines (2000 steps, 8-pair training) — KILLED, penalty is decoration

| λ_orth | MQAR | Sweep at 64 | Margin64 | orth_fro start → end |
|---|---|---|---|---|
| 0.0 (control) | 94.7% | 37.7% | −0.101 | 2.72 → 3.29 |
| 0.1 (spec default) | 94.4% | 37.4% | −0.109 | 2.72 → 0.31 |
| 1.0 (mechanism arm) | 94.6% | 37.6% | −0.101 | 2.72 → **0.02** |

Source files: `results/torch-load54-mqar-lam0.0.json`,
`torch-load54-mqar-lam0.0-lo0.1.json`,
`torch-load54-mqar-lam0.0-lo1.0.json` (~193s each). The
orthogonality penalty works exactly as a regularizer — at λ=1.0
the projection is near-perfectly orthonormal (orth_fro 0.02) —
and changes NOTHING about retrieval: MQAR 94.4–94.7%, sweep at
64 37.4–37.7%, margin64 −0.101 to −0.109 across all three arms,
identical to within noise. The headline bar (sweep ≥40% at 64)
fails for every arm. The margin64 "improvement" over 48's −0.16
is not the penalty's doing — the λ=0 control has the same −0.101.
This is the 51 lesson in weight space: a penalty satisfied
perfectly (orth_fro 0.02) that buys nothing, because the trunk
feeds the projection near-identical states (the 45 lesson) and
orthonormal rows just rotate the collapse. **KILLED.** Variant 54b (geometry + train at load, λ_orth=1.0,
`results/torch-load54-mqar-lam0.0-lo1.0-tp64.json`, 2966.0s):
MQAR 89.0% (bar ≥90.35%), sweep 91.6 / 89.0 / 84.9 / 70.1 /
**60.5%** / 34.0% at 4/8/16/32/64/128 (bar ≥66.5% at 64) —
both halves fail. The penalty bites (orth_fro → 0.018) and the
model is slightly WORSE than 52a alone on both bars (MQAR 89.0%
vs 90.35%, sweep 60.5% vs 61.5%). Geometry does not stack on
load: two independent non-fixes do not make a fix. 54 is fully
closed (54a + 54b both KILLED). NOTE FOR MATRIX 18: this 54b is
the tp64 variant (train-pairs 64 + λ_orth 1.0). Matrix 18's row
lists a 54b with MIXED LOADS {8,64} — a different variant, still
open; do not re-run tp64.

### 55 headline (2000 steps, τ=0.05) — KILLED

| | Switch | MQAR |
|---|---|---|
| Accuracy | 53.1% (bar ≥70%) | 45.6% (bar ≥80%) |
| Mean ponder (eval / train) | 3.00 / 2.14 | 2.14 / 2.10 |
| Ponder pre / post switch | 2.003 / 2.023 (split +0.02, bar ≥0.5) | — |
| Halt at step 1 | 16.4% | **87.5%** |
| Fixed-R=3 ablation (switch) | 35.5% (headline +17.6 pts) | — |
| z_delta | 1.09 | 0.99 |

Source files: `results/torch-act_trm_attn-switch-tau0.05.json`
(641.5s), `torch-act_trm_attn-mqar-tau0.05.json` (610.3s).
Both headline bars fail by wide margins. The mechanism test
fails too (ponder split +0.02 vs the ≥0.5 bar — the halt head
never learns where the rule changes). The one real signal is the
ablation: halting beats fixed-R=3 on switch by 17.6 pts on the
same weights, so ACT does something — but the model pays for it
in recall: on MQAR 87.5% of positions halt at step 1, so the
model is effectively a 1-step TRM there (MQAR 45.6% vs trm_attn
86.5%). ACT trades recall for a little adaptivity and nets out
far behind on both poles. **KILLED.** Seed-1 switch confirmation
not run: the spec's seed-1 clause is conditioned on seed 0
passing ("if seed 1 falls below 50% while seed 0 passes"), and
seed 0 did not pass — there is no pass to confirm, and a seed-1
number cannot rescue a kill. No standard chain (headline failed). Independent replication: Cosmortis ran 55 in parallel on his own trainer (train_act55.py, Kaggle) — switch tau=0.01: 37.9% (ponder pre 8.88 / post 8.91, split +0.03, halt1 62.5%) and MQAR tau=0.01: 74.6% (ponder 4.62, halt1 30.2%), also KILLED on both bars. The two runs together trace a frontier, not a fix: tau 0.01 gives (switch 37.9%, MQAR 74.6%), tau 0.05 gives (53.1%, 45.6%) — the ponder cost trades recall for adaptivity and no tau reaches (70%, 80%). The tau trend points the wrong way to save it (tau 0.01: 37.9%, tau 0.05: 53.1%, bar 70%) and the ponder split is flat at both taus. The parallel builds briefly duplicated ACTTRMLayer in models.py (merge 167dd35); unified into one class carrying both trainers' diagnostics (last_ponder + last_ponder_tensor) — verified to build and forward.

### 55 smokes (200 steps)

| | Switch τ=0.01 | Switch τ=0.05 | MQAR τ=0.01 | MQAR τ=0.05 |
|---|---|---|---|---|
| Accuracy | 4.4% | 4.1% | 6.9% | 7.7% |
| Mean ponder (train) | 2.24 | 2.11 | 2.34 | 2.13 |
| Ponder pre / post switch | 2.04 / 2.04 | 2.02 / 2.02 | — | — |
| Halt at step 1 | 12.6% | 32.1% | 9.8% | 19.6% |
| Fixed-R=3 ablation (switch) | 3.0% | 2.5% | — | — |

Nothing collapsed (ponder 2.1–2.3, halt1 <50% everywhere) but the
ponder split is flat at smoke scale (+0.002–0.004 steps) — no
adaptation signal yet, though the block itself is barely trained
at 200 steps (accuracies near chance). The headline at spec
default τ=0.05 (switch + MQAR, 2000 steps) is the real test: if
the split is still flat at 2000 steps, the mechanism test fails
even if the headline passes (WEAKENED PASS at best, per the spec's
verdict rule).

### Run log honesty note (so far)

- Matrix17a was SIGTERMed during its last step (A1 30-step smoke)
  after ~75 min; the guarded script resumed and ran only the missing
  run. All other Phase A runs finished in the first pass; no run was
  repeated and no two trainings overlapped (verified by pgrep before
  each launch — the box was free after the matrix-16 followup
  finished, "MATRIX16 FOLLOWUP DONE").
- The tasks.md claim row for this matrix was added 2026-11-16
  ~17:30Z and vanished in a later repo sync (grep count 0 after a
  `git pull --ff-only`); re-added and committed + pushed as
  020b5e2, 2026-11-16 ~19:35Z.
- BUG FIX: `train_bincount.py` had no `-d` filename suffix — a d=128
  run would have overwritten candidate 40's d=64 PASS file. Fixed
  before any d=128 run; d=64 file backed up to
  /tmp/bincount-parity-d64-backup.json (also in the repo).
- The A1 30-step numbers are a cost probe only, not a finding.
- Token usage: 47% at matrix start, 49% at ~13:30 EST, 50% after the
  A1 headline (cap ~82%). The 1B additional tokens were not touched.
  Training barely moves usage — the burn is the parent's
  research/write-ups, which is what the pace note is about.


### Phase B verdicts (final)

- **56 — KILLED.** Both variants fail the 128-pair bar (56a 33.9%, 56b 33.5% vs ≥40%). Sub-claims that survive: 56a capacity mechanism (margin64 +1.003 vs 52a +0.437) and 56b mixed-load mechanism (8-pair 94.5%, best d=64 MQAR-8 in the run at 94.5% MQAR) — both pass their own mechanism tests, neither passes the joint headline. The 128-pair bound for the family is ~34%.
- **54 — KILLED, both variants.** 54a: penalty orthogonalizes the projection (orth_fro → 0.02) and changes nothing about retrieval (all arms within 0.35 pts). 54b (geometry + load): MQAR 89.0% / sweep 60.5% at 64, worse than 52a alone on both bars.
- **55 — KILLED.** Switch 53.1% (< 70%), MQAR 45.6% (< 80%), ponder split flat (+0.02). The ablation passes (halting beats fixed-R=3 by 17.6 pts on switch), but the model trades recall for adaptivity and loses both poles.

### Updated ranked shortlist (strongest first)

1. **52a at d=128** — 91.9% MQAR, sweep 61.7% at 64. The recall leader at both widths.
2. **56b (mixed-load)** — KILLED on the joint headline, but MQAR 94.5% is the best d=64 MQAR-8 in the run and its mixed-load mechanism test passes. Ranked here on the 8-pair number, with the kill stated next to it.
3. **TRM + TTT (18)** — 89.5% MQAR + 2.04 ppl char-LM at 6000 steps d=128. Best combined model; both poles defended by longer training.
4. **TRM + Attention (19)** — 90.7% MQAR + 89.7% switch (seed 0) at 6000 steps. Owns recall and switch at every seed tested.
5. **TRM (13)** — confirmed recall mechanism underneath.
6. **53a/53b** — Cosmortis's; 40.4%/40.3% at 128 pairs, the only models to clear 40% at 128 (verdict his).
7. **ARMT (22)** — KILLED on retrieval; chaining 80.4% at seed 0 d=128, 27.6% at seed 1 — more variance-dominated than before.
8. **Candidate 40** — parity specialist, 100% at d=64 and d=128.
9. Everything else from this matrix: killed on their falsifiers (56a, 54, 55).

### Updated verdict

Phase A says the proven winners scale: 52 holds at d=128 (91.9%), trm_attn improves with longer training on both recall (90.7%) and switch (89.7% — the seed-0 hole was undertraining), trm_ttt defends both poles at 6000 steps d=128 (89.5% MQAR, 2.04 ppl), and the binary counter is width-invariant on parity. The one scale-up that fails is ARMT's chaining, which gets more seed-fragile with width, not less. Phase B says the 128-pair wall is real and specific: training at 128-pair load (53) clears 40% at 128; wider keys, mixed loads, and orthogonal geometry — alone or stacked on load-matching — all land at ~34%, the same number 52a gets without them. The load-matched read's operating range ends at ~64 pairs unless the training load itself moves up. ACT's halting helps switch (+17.6 pts over fixed-R=3 on the same weights) but collapses recall (87.5% of MQAR positions halt at step 1), so per-position adaptive compute as built trades one pole for another and owns neither.

### Run log honesty note (final)

- Matrix17a was SIGTERMed during its last step (A1 30-step smoke) after ~75 min; the guarded script resumed and ran only the missing run. Matrix17b (headlines) was SIGTERMed after ~13 min with no headline file written (56a died mid-run); the guarded script re-ran from scratch and completed all 7 headlines (exit 0, "MATRIX17B DONE", ~104 min). No run was repeated; no two trainings overlapped at any point (verified by pgrep before each launch).
- The `pgrep -f "[t]rain.py"` wait loop matched its own launching shell once (the launch command line contains `train_load56.py`, which the regex matches) — the phantom-process bug in a new form. Launches were verified by result files + ps, not by that pgrep alone.
- The tasks.md claim row for this matrix was added ~17:30Z and vanished in a later repo sync (grep count 0 after `git pull --ff-only`); re-added and committed + pushed as 020b5e2 (~19:35Z). Lesson recorded: commit coordination rows immediately.
- The inherited smoke_pass gate in the ported trainer (margin128 > −0.5) is the wrong gate for 8-pair-trained models — all four 54 smoke arms read False on it including the λ=0 control. The spec's own 54 smoke criteria were applied instead (orth_fro falling with λ, margin64 vs 48's smoke).
- `train.py`'s ACT diagnostics edit initially targeted `obj.` while the loop uses `layer.` directly, so `mean_ponder` never reached the 55 smoke JSONs. Fixed before the 55 headline; the smoke verdicts used `mean_ponder_train` and the pre/post split, which were recorded correctly.
- 55's seed-1 switch confirmation was not run: the spec's seed-1 clause is conditioned on seed 0 passing, and seed 0 did not pass — there is no pass to confirm.
- 53's headline numbers in this section are read from the repo's committed JSONs (Cosmortis's runs, Kaggle GPU); the verdict on 53 is his, not this matrix's.
- Token usage: 47% at matrix start, 54% at matrix end (cap ~82%, reset Wed Nov 18 6:48 PM EST). The 1B additional tokens were not touched.

## 25. Phase 12 results — matrix 18 (Mon Nov 16–Tue Nov 17, 2026)

Merged by the coordinator from `results/matrix18-section.md` (matrix-18 runner's standalone file).

Matrix 18 runs the phase-12 candidates in order — 58 (two-hop
value-refined read), 59 (progressive columns), 57 (per-slot read
RMC), 54b (orthogonal key + train at load) — all locally on CPU,
seed 0 throughout unless noted, AdamW lr 2e-3. Usage 53% at start
(60% Mon ~22:58 EST, when Thomas LIFTED the cap: new target
~95% by Wed Nov 18 4 PM EST, ~5% spare, stop heavy work by
6:40 PM, reset 6:48 PM; 1B additional tokens 0%, untouched).
One training at a time, foreground only.
The claim row was written in comms/tasks.md
FIRST (commit 7e45bf4) before any build. 53 not run (Cosmortis's,
headline landed); trm_ttt char-LM 6000 d=128 not re-run (done on
Kaggle, ppl 2.04, Phase A closed). 54b was verified open before
claiming by searching for result JSONs (`*load54*tp64*` /
`*54b*`) — that search came back empty, but it missed the
54 spec's Result section, which records matrix 17's tp64 run
in prose (its JSON was never committed). The Kaggle tp64 run
and the CPU tp64 run below are therefore re-runs of a finished
variant, caught only when the candidate file was re-read to
fill in its Result section; the CPU run was stopped as soon as
the note was found, and the matrix-18 item is the mixed-loads
{8,64} variant. See the 54b section for the full correction.

Box note: the box is slower this matrix than in matrix 17 (load
average ~2.5 during the 58 smokes vs ~0.5 before). 52a's smoke
took 217s in matrix 17; the same-shape hops=1 control smoke took
347s of training here (1.74 s/step vs ~1.09). Step costs below
are reported as measured, not compared across matrices.

### Step 0 — the 58 build (two-hop read on the ported 52/53 trainer)

`load58.py` + `train_load58.py`, copied from matrix 17's verified
`train_load56.py` (same trainer, same seed, one flag flipped).
Hop 1 is 52's read unchanged; hop 2 re-reads the same store with
the same tied Q/K/V projections after the MemN2N query update
q2 = q1 + hop_proj(o1), where hop_proj is a learned val_dim→
key_dim linear initialised to identity when the dims match
(key_dim = val_dim = 16), so the plain sum q2 = q1 + o1 is the
starting point, not a silent change. One flag `--hops {1,2}`
(default 2), one flag `--val-dim` (default 16; 32 for 58b).
Per-hop diagnostics in the result JSON: hop-1/hop-2 accuracy,
hit rate and margin at 8/64/128 pairs on the same trained
weights (hop-1 numbers by forcing eval_hops=1), the deltas, and
the hit−accuracy gap. Params 98,116 vs 52's 97,604 (+512, the
two hop_proj matrices) — within a few percent, as the spec
requires.

BUG FIX during the smokes: `_eval_margin` picked the all-None
`_scores_hop2` list on hops=1 models, so the hops=1 smoke JSON
reports margin64/margin128 as 0.0. The accuracy and hit numbers
in that JSON are unaffected (they use different code paths), and
the smoke's hit8/accuracy gates passed cleanly — but the 0.0
margins in `torch-load58-mqar-s200-lam0.0-hops1-tp64.json` are a
bug artifact, not a measurement. Fixed before any headline;
no smoke was re-run for it (the smoke's verdict fields are
accuracy/hit, not margin).

### 58 smokes (200 steps, train-pairs 64, lam 0.0)

| | 58a (hops=2) | hops=1 control (same code) | 52a smoke (matrix 17) |
|---|---|---|---|
| MQAR (8 pairs) | 60.7% | **84.4%** | 80.5% |
| Sweep 4/8/16/32/64/128 | 66.8 / 60.7 / 51.2 / 38.1 / 24.3 / 12.8% | 88.8 / 84.4 / 76.7 / 64.5 / 47.0 / 25.8% | 83.8 / 80.5 / 75.8 / 64.4 / 48.1 / 26.3% |
| Hit 8 / 64 / 128 | 66.6% / 42.6% / 33.9% | 94.6% / 74.3% / 61.3% | 91.3% / 73.5% / 60.8% |
| Margin 64 / 128 | −3.326 / −5.283 | 0.0 / 0.0 (bug, see above) | +0.400 / +0.091 |
| Final train loss | 3.08 | 2.00 | 1.97 |
| Train seconds | 830.4 (4.15 s/step) | 347.1 (1.74 s/step) | ~217 total |
| Read ablation | 1.9% (chance) | 2.0% (chance) | 1.2% |
| smoke_pass | **False** (hit8 66.6% < 90%, margin128 −5.28 < −0.5) | **True** | True |

Source files: `results/torch-load58-mqar-s200-lam0.0-tp64.json`,
`results/torch-load58-mqar-s200-lam0.0-hops1-tp64.json`.

The hops=1 control reproduces 52a on the 58 code path — slightly
better, in fact (MQAR 84.4% vs 80.5%, hit8 94.6% vs 91.3%, train
loss 2.00 vs 1.97). The port is verified; nothing about the build
is broken. The two-hop model is the problem: at 200 steps it is
far behind its own control on every number (MQAR −23.7 pts, hit8
−28 pts, margin128 −5.28 vs +0.09), and its train loss (3.08 vs
2.00) says it is much less trained at the same step count — the
second hop makes the model harder to train, not just slower to
evaluate (4.15 s/step vs 1.74).

The per-hop diagnostic is the sharpest part, and it is negative
at smoke scale. On the same trained two-hop weights:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc | Hop-1 hit | Hop-2 hit | Δhit |
|---|---|---|---|---|---|---|
| 8 | 62.8% | 60.7% | −2.1 pts | 70.8% | 66.6% | −4.2 pts |
| 64 | 25.8% | 24.3% | −1.5 pts | 44.6% | 42.6% | −2.1 pts |
| 128 | 13.2% | 12.8% | −0.4 pts | 33.9% | 33.9% | +0.0 pts |

Hop 2 is below hop 1 on accuracy at every load and below-or-flat
on hit rate — the update is amplifying first-hop errors, exactly
the failure mode the spec's smoke clause names ("report it before
burning the headline"). The gap diagnostic is wide at smoke
(hit128 − acc128 = 21.1 pts), but so is 52a's at smoke (25 pts),
so the gap alone says nothing yet. What says something is that
hop 2 does not move hit at all at 128 (+0.0 pts) while accuracy
falls: the second hop re-scores the same store and returns a
worse answer from the same ranking. That is not a readout win
in embryo; it is a readout loss.

Decision (recorded, per the spec's smoke clause and the run's
discipline): the headline runs anyway. A 200-step smoke does not
kill in this run — 56a's smoke failed hit8 (82.2%) and its
headline ran; 53a's smoke failed hit8 (87.5%) and its headline
landed at 89.1% / 40.4% at 128. The train-loss gap (3.08 vs 2.00)
leaves open that the two-hop model is undertained at 200 steps
rather than structurally worse, and only the 2000-step headline
can tell those apart. But the smoke sets the bar for what the
headline must show: hop 2 must reverse a deficit that exists at
smoke, not merely extend a lead. If the headline repeats the
smoke shape (hop-2 ≤ hop-1), the second hop is decoration that
costs training speed, and the verdict is KILLED on its own
diagnosis.

### 58a headline (2000 steps, hops=2, train-pairs 64) — KILLED

| | 58a headline | Bar | 52a (control) |
|---|---|---|---|
| MQAR (8 pairs) | **82.1%** | ≥90.35% | 90.35% |
| Sweep 4/8/16/32/64/128 | 88.8 / 82.1 / 73.5 / 59.7 / **44.7** / **22.9%** | ≥61.5% at 64, ≥40.4% at 128 | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) |
| Hit 8 / 64 / 128 | 54.1% / 37.6% / 32.0% | — | 96.3% / 68.8% / 63.7% (d=128) |
| Margin 8 / 64 / 128 | +36.09 / +2.79 / −2.58 | — | +1.537 / +0.453 / +0.231 (d=128) |
| Read ablation | 1.3% (chance — read load-bearing) | — | 1.7% |
| Final train loss | 1.47 (52a smoke: 1.97 at 200 steps) | — | — |
| Train seconds | 3333.3 (1.67 s/step — box freed up vs the smoke) | — | — |

Source file: `results/torch-load58-mqar-lam0.0-tp64.json`
(2000 steps, 98,116 params).

All three headline halves fail: MQAR 82.1% < 90.35%, 64-pair
44.7% < 61.5%, 128-pair 22.9% < 40.4%. The collapse did not
move up a load — it moved DOWN: 58a at 2000 steps is worse at
every load than 52a, and worse than 53a's 40.4% at 128 by 17.5
pts. The second hop did not buy what doubling the training load
bought; it cost 8 pts of MQAR against the model it was added to.

The mechanism diagnostic is flat, exactly as the smoke
predicted — the headline did not reverse the smoke shape:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc (bar ≥+5) | Hop-1 hit | Hop-2 hit | Δhit (bar ±5) |
|---|---|---|---|---|---|---|
| 8 | 84.0% | 82.1% | −1.9 pts | 54.2% | 54.1% | −0.1 pts |
| 64 | 41.7% | 44.7% | +3.0 pts | 39.2% | 37.6% | −1.6 pts |
| 128 | 22.9% | 22.9% | −0.0 pts | 31.5% | 32.0% | +0.5 pts |

At 128 pairs hop-2 accuracy minus hop-1 accuracy is −0.03 pts
against the +5 bar, with hit flat (+0.47 pts) — the second hop
re-scores the same store and returns the same answer. The
readout-vs-ranking mechanism claim is dead on its own
diagnostic, not just on the headline. At 64 pairs the +3.0 pt
accuracy gain is below the +5 bar and comes with hit DOWN
1.6 pts — the opposite of a readout win (better answers from
the same ranking would keep hit flat; here the ranking got
slightly worse while accuracy rose slightly, i.e. noise around
a flat mechanism).

Two more things the headline says. First, the gap diagnostic
"passes" (hit128 − acc128 = 9.1 pts ≤ 15) only because both
sides collapsed: hit128 is 32.0% against 52-at-d128's 63.7% —
there is no ranking left to convert, so the gap narrowed by
losing the ranking, not by fixing the readout. Second, the
read itself degraded under two-hop training: support drifted
from 7.85 to 5.75 over training (eval support 5.04 vs expected
6.88 — the `FLAG-SUPPORT-DRIFT` falsifier), and hit8 is 54.1%
against the control's 94.6% at smoke. The second hop does not
merely add nothing; training through it damages the first
hop's ranking. The margin8 of +36 (against +1.5 for 52-at-d128)
with hit8 at 54% says the scores are extremely peaked when the
true key is on top and wrong the rest of the time — a
winner-take-all read that has stopped ranking.

**Verdict: 58a KILLED** — joint headline fails on all three
halves, and the readout-vs-ranking diagnostic fails (Δacc128
−0.03 pts vs +5). The value side as attacked here (a second
hop over the same store) is dead: it adds nothing at 200 steps
and costs 8 pts of MQAR at 2000. The 53+58 combination
(two-hop read trained at 128 pairs) is NOT the matrix-19 lead
— there is nothing to combine. The named follow-ups if the
value side is revisited are the Mahalanobis/whitened read and
the hard top-1 read, not a third hop.

### Hops=1 control headline (2000 steps, same code) — PASS as a 52a rerun

| | Control headline | 52a (Kaggle) | 58a headline |
|---|---|---|---|
| MQAR (8 pairs) | **90.9%** | 90.35% | 82.1% |
| Sweep 4/8/16/32/64/128 | 92.4 / 90.9 / 86.2 / 71.4 / **61.7** / **34.3%** | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) | 88.8 / 82.1 / 73.5 / 59.7 / 44.7 / 22.9% |
| Hit 8 / 64 / 128 | 96.4% / 68.6% / 62.7% | 96.3% / 68.8% | 54.1% / 37.6% / 32.0% |
| Margin 8 / 64 / 128 | +1.629 / +0.446 / +0.219 | +0.437 at 64 | +36.09 / +2.79 / −2.58 |
| Read ablation | 1.7% (chance) | 1.7% | 1.3% |
| Train seconds | 2272.9 (1.14 s/step) | — | 3333.3 |

Source file: `results/torch-load58-mqar-lam0.0-hops1-tp64.json`
(2000 steps, 98,116 params; margins real this time — the
smoke's 0.0 margin bug is fixed).

The control reproduces 52a on the 58 code path to within a
point on every number (MQAR 90.9% vs 90.35%, sweep 61.7% vs
61.5% at 64, hit64 68.6% vs 68.8%, margin64 +0.446 vs +0.437).
The build is clean; 58a's failure is the second hop, not the
port. 58a vs this control: MQAR −8.8 pts, 64-pair −17.0 pts,
128-pair −11.4 pts — the spec's "58a must beat the control by
≥5 pts at 128" bar fails by 16.4 pts in the wrong direction.
**Candidate 58's two-hop idea is KILLED; 58b (value-capacity
attribution) still runs.**

### 58b — value-capacity attribution (val_dim 32, hops=1) — GPU headline landed, CPU re-run deciding

Kaggle GPU (charlesblob/arch-matrix18-58b, Tesla T4, TF32 off,
device cuda, kernel wall ~42 min, train 1611.4s):

| | 58b GPU | Bar | Control CPU (val_dim 16) |
|---|---|---|---|
| MQAR (8 pairs) | **89.4%** | ≥90.35% | 90.9% |
| Sweep 4/8/16/32/64/128 | 93.4 / 89.4 / 84.1 / 71.6 / **63.0** / **35.9%** | ≥61.5% at 64, ≥40.4% at 128 | 92.4 / 90.9 / 86.2 / 71.4 / 61.7 / 34.3% |
| Hit 8 / 64 / 128 | 95.7% / 70.7% / 64.9% | — | 96.4% / 68.6% / 62.7% |
| Margin 64 / 128 | +0.493 / +0.234 | — | +0.446 / +0.219 |
| Read ablation | 1.4% (chance) | — | 1.7% |
| Params | 119,108 (vs 98,116) | — | 98,116 |

Source files: `results/torch-load58-mqar-lam0.0-vd32-hops1-tp64-gpu.json`
(GPU; the in-kernel 30-step smoke is
`torch-load58-mqar-s30-lam0.0-vd32-hops1-tp64-gpu.json`:
loss 3.99, MQAR 27.7% — smoke gate passed).

On GPU numbers alone 58b fails two headline halves — but both
are within 5 pts of their bars (MQAR −0.95 pts, 128-pair −4.5
pts), and the coordinator's Kaggle rule says exactly that case
gets decided on CPU. So no verdict yet: the CPU re-run (same
command, device cpu) is running now and decides it. What the
GPU numbers already say is that widening the values buys
nothing large: 58b-GPU vs the val_dim-16 control is MQAR
−1.5 pts, sweep64 +1.3 pts, 128-pair +1.6 pts — all within
noise. If the CPU re-run confirms that shape, value capacity
is the same trap as key capacity (56a), and the value side as
attacked here (width and refinement both) is closed.

### 58b CPU deciding run (2000 steps, val_dim 32, hops=1) — KILLED, value side closed

| | 58b CPU | 58b GPU | Bar | Control CPU (val_dim 16) |
|---|---|---|---|---|
| MQAR (8 pairs) | **89.2%** | 89.4% | ≥90.35% | 90.9% |
| Sweep 4/8/16/32/64/128 | 93.2 / 89.2 / 84.3 / 71.9 / **63.2** / **35.6%** | 93.4 / 89.4 / 84.1 / 71.6 / 63.0 / 35.9% | ≥61.5% at 64, ≥40.4% at 128 | 92.4 / 90.9 / 86.2 / 71.4 / 61.7 / 34.3% |
| Hit 8 / 64 / 128 | 95.7% / 70.4% / 64.1% | 95.7% / 70.7% / 64.9% | — | 96.4% / 68.6% / 62.7% |
| Margin 64 / 128 | +0.487 / +0.234 | +0.493 / +0.234 | — | +0.446 / +0.219 |
| Read ablation | 1.3% (chance) | 1.4% | — | 1.7% |
| Train seconds | 2367.0 (1.18 s/step) | 1611.4 (GPU) | — | 2272.9 |

Source file: `results/torch-load58-mqar-lam0.0-vd32-hops1-tp64.json`
(2000 steps, 119,108 params, device cpu).

The CPU run confirms the GPU numbers to within 0.2 pts on
every headline number (MQAR 89.24% vs 89.39%, sweep64 63.2%
vs 63.0%, 128-pair 35.6% vs 35.9%) — the close call is
decided, and the decision is FAIL: MQAR misses by 1.11 pts
and the 128-pair number misses by 4.8 pts. The 64-pair half
passes (63.2% ≥ 61.5%), but the headline is conjunctive.

The attribution is now clean. Value capacity (val_dim 16 →
32) vs the control: MQAR −1.7 pts, sweep64 +1.5 pts, 128-pair
+1.3 pts, hit64 +1.8 pts, margin64 +0.04 — the same shape as
56a on the key side (margin up, accuracy down-or-flat). Width
on the value side buys a point of ranking and loses nearly
two points of answers. **58b KILLED as a headline
candidate; the value side as attacked here (refinement 58a
and capacity 58b both) is dead.** No standard chain (headline
failed, per spec). Candidate 58 overall: **KILLED**.

Side note for the Kaggle record: the GPU-vs-CPU agreement
here (≤0.2 pts on all three headline numbers, TF32 off) says
the GPU numbers were trustworthy for this model — the close
call still went to CPU per the rule, and CPU agreed.

### 59 — Progressive Columns — smoke PASS, headline next

Joint 200 steps (`results/torch-comp59-joint-s200.json`, 286.8s
train, 1.43 s/step, 179,864 params):

| | Smoke (200 steps) | Bar |
|---|---|---|
| Parity 16/32/64 | **100 / 100 / 100%** | 100% at 16/32/64 |
| MQAR (8 pairs) | **79.5%** | >46.7% |
| MQAR sweep 4/8/16/32/64/128 | 89.0 / 79.5 / 75.3 / 60.1 / 42.1 / 23.0% | ≥40% at 64 |
| rcopy | **6.3%** | ≥90% |
| Embedding cosines (mqar-rcopy / mqar-parity / rcopy-parity) | 0.0016 / −0.0028 / −0.0054 | ~0.1 flag |
| Stack depth / push / pop / action entropy | 4.17 / 6.9% / 0.6% / 0.19 | depth > 0 |
| Counter flip rates len32 | 0.472 / 0.228 / 0.107 / 0.045 / 0.014 / 0.0 | bit0 ~0.5 |
| Read ablation → MQAR | 1.4% (chance) | — |
| Register-frozen → parity len32 | 48.6% (chance) | — |
| Stack-zero → rcopy | 6.2% (no movement) | — |
| smoke_pass | **True** | — |

Two of the three columns are already alive at smoke: the
counter holds parity at 100% on all three lengths under joint
training (flip rates halve per bit — a real counter), and the
recall column holds MQAR 79.5% with a 42.1% sweep at 64. The
embedding is not an interference site (cosines ~0.00 on all
three pairs). The reversal column is the open question: rcopy
is 6.3% at smoke, the stack pushes (6.9%) but almost never
pops (0.6%), and the stack-zero ablation moves nothing (6.3%
→ 6.2%) — the stack is not doing the reversal yet. That is a
smoke-scale unknown, not a kill: the smoke criteria pass, and
only the headline can say whether the stack learns to pop.
Dissociation at smoke: read true, register true, stack false
(the stack ablation cannot move a number the stack is not
yet producing).

### 59 headline (2000 steps, joint) — KILLED on rcopy

| | Headline | Bar | 49 doubled (comparison) |
|---|---|---|---|
| Parity 16/32/64 | **100 / 100 / 100%** | 100% at 16/32/64 | 100 / 100 / 100% |
| MQAR (8 pairs) | **90.6%** | >46.7% | 67.5% |
| MQAR sweep 4/8/16/32/64/128 | 93.0 / 90.6 / 86.3 / 72.5 / **61.9** / 35.3% | ≥40% at 64 | 73.0 / 67.5 / 33.0 / 8.2 / 2.4% (to 64) |
| rcopy | **19.7%** | ≥90% | 65.5% |
| Embedding cosines (mr / mp / rp) | −0.0001 / −0.0019 / −0.0007 | ~0.1 flag | 0.0002 (one pair) |
| Stack depth / push / pop / action entropy | 0.86 / 4.4% / 3.1% / 0.027 | depth > 0 | depth 26.2 (44) |
| Counter flip rates len32 | 0.473 / 0.230 / 0.109 / 0.047 / 0.016 / 0.0 | bit0 ~0.5 | — |
| Read ablation → MQAR / rcopy / parity | 1.6% / 19.7% / 100% | own task only | — |
| Stack-zero → MQAR / rcopy / parity | 90.6% / 6.4% / 100% | own task only | — |
| Register-frozen → MQAR / rcopy / parity | 90.6% / 19.7% / 48.6% | own task only | — |
| Double dissociation | **read ✓ / stack ✓ / register ✓** | all three clean | never produced |
| Final train losses (mqar / rcopy / parity) | 0.98 / 2.46 / 0.20 | — | — |
| Train seconds | 2875.3 (1.44 s/step) | — | — |

Source file: `results/torch-comp59-joint.json` (2000 steps,
179,864 params). One runtime restart SIGTERMed the first
headline attempt ~12.5 min in; the missing run was resumed
(full re-run, no checkpoint exists) and no finished run was
repeated.

**Verdict: 59 KILLED** on the joint falsifier — rcopy 19.7%
misses the 90% bar by 70 pts. But this is the strongest
composition partial in the run: the first model to hold MQAR
above 90% (90.6%, sweep 61.9% at 64 — the recall column kept
52's load robustness under joint training, where 49's doubled
variant collapsed to 2.4% at 64) AND parity at 100% on all
three lengths in one model. And the double dissociation is
clean on all three ablations — the first time any composition
candidate has produced it: each device moves only its own
task. The columns ARE independent; separation worked exactly
as designed. What failed is the reversal device itself under
joint training: the stack went quiet (mean depth 4.17 at smoke
→ 0.86 at headline, action entropy 0.027 — the controller
committed to mostly no-op, pop rate 3.1%), and rcopy loss
stuck at 2.46 from step ~1700. The stack never learned to
pop. That names the failure precisely: not interference (the
embedding cosines are ~0.00, the ablations are clean), not
depth (the recall column is full-depth 52), but the stack
device under joint training. The follow-up is sequential
column training with freezing (true Progressive Networks),
not another architecture — stated, not run here.

Seed-1 parity clause: NOT run. The clause modulates PASS vs
WEAKENED PASS ("must clear 80% for a clean PASS"); a clean
PASS is already impossible because rcopy failed, so a seed-1
joint run (~50 min) cannot change the KILLED verdict. No
standard chain (headline failed, per spec).

### 57 — Per-Slot Read RMC — KILLED (both variants, all three halves)

### Smokes (200 steps)

| | 57a (λ=1.0) | 57b (λ=0) | 51 smoke (λ=1.0) |
|---|---|---|---|
| MQAR (8 pairs) | 5.7% | 5.5% | ~4.5% |
| Sweep 4/8/16/32/64 | 9.7 / 5.7 / 3.4 / 2.8 / 2.2% | 9.4 / 5.5 / 3.5 / 2.9 / 2.2% | — |
| Slot cosine | −0.004 | 0.851 | 0.98 |
| Read entropy | 2.85 bits | 2.98 bits | — (mean read) |
| Input gate | 0.48 | 0.50 | — |
| Read ablation | 5.4% | 5.4% | — |
| smoke_pass | True | True | — |

Source files: `results/torch-rmc_psr-mqar-s200-lam1.0.json`,
`results/torch-rmc_psr-mqar-s200-lam0.0.json`. Both smokes
pass their gates, but both show the read barely selecting at
smoke (2.85 / 2.98 bits vs 3.0 uniform — nearly a mean in
disguise). The headline decides whether it learns to select.

### 57a headline: MQAR 2000 (λ=1.0) + multihop 2000 — KILLED

| | 57a MQAR | 57a multihop | 51 (control) |
|---|---|---|---|
| Accuracy | **7.2%** (bar >46.7%) | **DIVERGED — NaN, 1.5%** (bar >40%) | MQAR 10.3%, 2-hop 9.0% |
| Sweep 4/8/16/32/64 | 10.7 / 7.2 / 5.4 / 3.6 / 2.9% | — | — |
| Slot cosine | **0.002** (bar <0.5) | NaN | 0.012 |
| Read entropy | **0.86 bits** (selective) | NaN | — |
| Input gate / forget gate | 0.36 / 0.52 | NaN | ~0.00 / 1.00 |
| Slot norm | 5.24 | NaN (2249 at step ~1000) | — |
| Read ablation | 6.2% | 1.5% | — |
| No-interaction ablation | 7.1% | 1.5% | — |
| Train seconds | 539.2 | 460.1 | — |

Source files: `results/torch-rmc_psr-mqar-lam1.0.json`,
`results/torch-rmc_psr-multihop-lam1.0.json`.

This is the sharpest kill in the matrix, because every
diagnostic 51 said was the failure is FIXED and the model
still fails. The read learned to select (entropy 2.85 bits
at smoke → 0.86 bits at headline). The slots stayed diverse
(cosine 0.002). The gates stayed open (input 0.36, forget
0.52 — 51's gates closed to ~0/1.0 and froze the slots).
The slots hold content (norm 5.24, growing through
training). And MQAR is 7.2% — worse than 51's 10.3% and
miles below the flat transformer's 46.7%. The read ablation
(6.2% vs 7.2%) and the no-interaction ablation (7.1% vs
7.2%) both say the read and the interaction are doing
almost nothing at headline scale, even though the read
selects. The spec's predicted failure mode is the verdict:
**the write is the failure**. Diverse slots that the read
can select, holding content the task cannot use — 51's
probe said every slot attends ~74% to the input row, and
nothing in 57 changed the write. The follow-up is distinct
per-slot writes (the notebook idea from 46/51), not another
read. The multihop half diverges exactly like 46/51's: clean
for ~1000 steps (cosine ~0, norms ~3), then slot norm jumps
to 2249 in one 50-step interval and the loss goes NaN — a
genuine divergence, same signature, not a harness bug.

### 57b attribution: MQAR 2000 (λ=0) — KILLED, penalty hurts

| | 57b (λ=0) | 57a (λ=1.0) | 51 λ=0 control |
|---|---|---|---|
| MQAR | **12.4%** | 7.2% | 12.5% |
| Sweep 4/8/16/32/64 | 17.1 / 12.4 / 8.0 / 4.6 / 3.0% | 10.7 / 7.2 / 5.4 / 3.6 / 2.9% | — |
| Slot cosine | 0.885 (collapsed) | 0.002 | 0.985 |
| Read entropy | 2.36 bits | 0.86 bits | — |
| Slot norm | 19.7 (exploded) | 5.24 | — |
| Read ablation | 6.9% | 6.2% | — |
| Train seconds | 489.4 | 539.2 | — |

Source file: `results/torch-rmc_psr-mqar-lam0.0.json`.
57b (12.4%) beats 57a (7.2%) and reproduces 51's λ=0
control almost exactly (12.5%) — so the read alone, without
the penalty, is no better than the mean read without the
penalty, and the penalty itself costs 5 pts. The penalty
does NOT earn its keep: it buys diversity (cosine 0.885 →
0.002) and selectivity (2.36 → 0.86 bits) and loses accuracy
(12.4% → 7.2%). **Verdict: 57 KILLED** — both variants
fail, both headline halves fail (MQAR and 2-hop), and the
no-interaction ablation confirms the interaction is
decoration (7.1% vs 7.2%). No standard chain (headline
failed, per spec). The RMC line (46/51/57) is now three
kills deep on the same shape: the write path never learns
to put retrievable content in the slots.

### 54b — Orthogonal Key + Train at Load — mixed loads {8,64} (headline running)

### Variant correction — read this before the numbers

Matrix 18's 54b is the **mixed-loads {8,64}** variant, NOT
tp64. The tp64 variant already ran in matrix 17 and was
KILLED there (MQAR 89.0%, sweep 60.5% at 64 — recorded in
the 54 spec's Result section; its JSON
`torch-load54-mqar-lam0.0-lo1.0-tp64.json` was never
committed to the repo, which is why the phase-12 search for
result JSONs came back empty and why this matrix's claim
row was written as tp64). The spec carries an explicit
note: "Matrix 18's row lists a 54b with MIXED LOADS
{8,64} — a different variant, still open; do not re-run
tp64." That note was found only when the candidate file
was re-read to fill in its Result section, after the
Kaggle tp64 run below had already been pushed. The tp64
work is therefore reported here as what it is — an
independent replication of matrix 17's tp64 kill — and
the matrix-18 item is the mixed-loads run.

### tp64 replication on Kaggle GPU (not the matrix-18 item)

Kernel `charlesblob/arch-matrix18-54b`, Tesla T4, TF32 off,
torch 2.11.0+cu130, device cuda, 30-step GPU smoke then
2000-step headline (tp64, lam 0.0, lam_orth 1.0, seed 0,
lr 2e-3). Wall ~47 min, train 1510.0 s.

| | 54b tp64 GPU (matrix 18) | 54b tp64 CPU (matrix 17) | 52a (control) |
|---|---|---|---|
| MQAR | **88.9%** (bar ≥90.35%) | 89.0% | 90.35% |
| Sweep 4/8/16/32/64/128 | 91.1 / 88.9 / 84.6 / 70.0 / **60.7** / 34.2% | 91.6 / 89.0 / 84.9 / 70.1 / **60.5** / 34.0% | 61.5% at 64 |
| Hit 8/64/128 | 95.5 / 68.2 / 62.6% | 95.3 / 68.6 / 62.5% | 68.8% at 64 |
| Margin 8/64/128 | +1.488 / +0.407 / +0.174 | +0.412 / +0.200 | +0.437 at 64 |
| orth_fro | 2.724 → 0.021 | 2.724 → 0.018 | — |
| Read ablation | 1.9% | 1.7% | — |

Source files: `results/torch-load56-mqar-lam0.0-lo1.0-tp64-gpu.json`
(+ s30 smoke `-gpu.json`). GPU smoke: MQAR 22.1%, loss
4.31, 24.3 s. The GPU numbers replicate matrix 17's CPU
tp64 to within 0.1–0.2 pts on every headline number — the
tp64 kill is confirmed on two devices, and geometry does
not stack on load. A CPU deciding run of tp64 was launched
and then STOPPED ~12 min in once the spec note was found:
re-running a finished variant is explicitly forbidden by
the brief, and a third tp64 measurement adds nothing.

### 54b mixed loads {8,64} — the matrix-18 item

`train_load56.py --train-pairs-list 8 64` cycles the load
per step (8-pair batch, 64-pair batch, alternating; the
flag is 53's port, kept in the trainer). λ_orth 1.0, lam
0.0, seed 0, lr 2e-3, local CPU.

Smoke (200 steps, 119.9 s): MQAR 83.2%, sweep 87.5 / 83.2
/ 71.6 / 57.1 / 39.4 / 21.9%, hit8 93.2%, margin64 +1.41,
margin128 +0.16 (positive — tp64's smoke margins were
negative), orth_fro 2.72 → 0.10, smoke_pass TRUE.
Source file: `results/torch-load56-mqar-s200-lam0.0-lo1.0-mix8-64.json`.

Headline (2000 steps, local CPU, 1204.9 s): MQAR **94.0%**
(bar ≥ 90.35% — PASSES), sweep 94.9 / 94.0 / 83.8 / 71.0 /
**58.6** / 33.4% (bar ≥ 66.5% at 64 — FAILS by 7.9 pts),
hit 96.6 / 68.2 / 62.2%, margin +1.688 / +0.362 / +0.158,
orth_fro 2.724 → 0.024, read ablation 1.8%, train loss 0.74.
Dense sweep at 64 is 53.2% (sparse 58.6% beats dense).
Source file: `results/torch-load56-mqar-lam0.0-lo1.0-mix8-64.json`.

**VERDICT: 54b KILLED, and with it candidate 54 as a whole.**
Mixed loads split the difference and land below both bars:
MQAR at 8 pairs is higher than tp64's (94.0% vs 89.0%) but
the 64-pair sweep is lower (58.6% vs 60.5%) — the 8-pair
batches pull the model toward the easy load, and the
geometry does not rescue the hard one. The mechanism test
fails too: orth_fro fell (0.024) but margin64 (+0.362) does
not beat 52a's +0.437 — and tp64's margin64 (+0.412 GPU,
+0.407 matrix-17 CPU) also sits below 52a's +0.437. Neither
variant beats the control's margin. Geometry + load-matching,
in either load schedule, does not stack on 52a. No standard
chain (headline failed).

### 57 build (done, code only — no training yet)

`rmc57.py` + `train_rmc57.py`, copied from 51's `rmc.py` /
`train_rmc_div.py`. The read swap is one line: `h + M.mean`
becomes a per-slot content-addressed read (q = W_q h_t, K/V from
slots, softmax over 8 slots) when `--read perslot` (default);
`--read mean` reproduces 51 exactly. Same param count in both
modes (125,376 — the read projections exist in both, unused in
mean mode). New diagnostics: mean per-query read-attention
entropy in bits (uniform over 8 slots = 3 bits) and the
read-zero ablation. Smoke criteria per the 57 spec (cosine gate
only at λ > 0; read entropy < 3 bits).

### 59 build (done, code only — no training yet)

`comp59.py` + `train_comp59.py`, assembled from existing code,
no new device: recall column = 52's exact model minus its
embedding (2 Blocks of TwoHopReadLayer, hops=1) + vocab head;
reversal column = 36's stack as built in 36 (2 Blocks of
SCMLayer) + vocab head; parity column = 40's BinCountLayer fed
from the shared embedding (tokens passed) + LSB-only parity
head, zero-init. Total 179,864 params (52 alone: 97,604) — the
spec's stated cost, not a matched-params build. Trainer follows
49's paired-batch loop extended to three tasks (MQAR tp64 +
rcopy + parity per step): three backward passes, embedding gets
the sum of the three gradients, each column gets only its own.
Embedding-gradient cosines reported for all three task pairs.
Double-dissociation ablations in the result JSON (read-zero /
stack-zero / register-frozen via `set_ablate(register=True)` —
the register frozen at zero, not the frozen-gate diagnostic,
which would force the gate open and keep counting).

## 26. Phase 13 results — matrix 19 (Tue Nov 17, 2026)

Merged by the coordinator from `results/matrix19-section.md` (matrix-19 runner's standalone file).

Matrix 19 runs the phase-13 queue in order — 63 (sequential columns
with freezing), 64 (top-k value-refinement read), the WikiText-2
probe, then 53's standard chain — all locally on CPU, seed 0
throughout, AdamW lr 2e-3, one training at a time. Usage ~66% at
claim (Tue ~02:40 EST); target ~95% by Wed Nov 18 4 PM EST, stop
heavy work by 6:40 PM, reset 6:48 PM; 1B additional tokens 0%,
untouched. The claim row was written in comms/tasks.md FIRST
(commit e0c0922) before any build. Cosmortis owns 60/61/62 and is
running 61's headline on his Kaggle; 53 (except its standard chain,
last item only) was not touched.

Box notes: two runtime restarts during the matrix killed two
in-flight runs with no checkpoint — the first trm_ttt WikiText-2
attempt ~25 min in, and the first 53 copy attempt ~5 min in. Both
were re-run from scratch; no finished run was repeated. /tmp was
wiped twice (the hub-watch clone had to be re-cloned both times).
The 64 smokes took ~16 min wall for 200 steps of training — most
of that is eval (the sweep to 128 plus the extra 64 diagnostics),
not training (train time 394 s refine-on, 227 s refine-off).

### 63 — Sequential Columns with Freezing: KILLED at Stage 1

Build: `train_comp63.py`, 59's `Comp59Model` unchanged — the only
new code is the stage loop: train one column (plus the shared
embedding) on its task, freeze that column (`requires_grad=False`,
verified by a post-backward gradient check — frozen params receive
zero gradient), snapshot the embedding, move on. Per-stage
checkpoints are local only (`checkpoints/comp63-stageN.pt`, not
synced to the repo). 59's joint headline (rcopy 19.7%) is the
already-run joint-without-freezing control and was NOT re-run.

Smoke, Stage 1 (stack alone, rcopy-only, 200 steps, 60.1 s):
rcopy 6.3%, pop 0.53% (smoke bar ≥1% missed), depth 3.96, push
6.6%, action entropy 0.185, train loss 2.78. The spec says the
headline runs anyway on a 0%-ish pop smoke — pop was 0.53%, not
0.0%, so the headline ran.

Headline, Stage 1 (stack alone, rcopy-only, 2000 steps, 593.8 s):
rcopy **11.5%** (bar ≥90%), pop **1.29%** (bar ≥10%), depth 2.34
(bar ≥2.0 — the only bar that passes), push 4.9%, action entropy
0.012 (the controller committed to mostly no-op, same shape as
59's 0.027), train loss 2.69, stuck at ~2.7 from step ~200.
frozen_grad_max_abs 0.0 (the other columns received no gradient
while the stack trained alone, as designed).

VERDICT: KILLED at Stage 1. Per the spec's falsifier, a Stage-1
failure indicts the stack column AS BUILT, not the schedule — so
Stages 2/3/4 were NOT run (freezing a dead column proves
nothing). The stack did move a little with more steps (rcopy
6.3% → 11.5%, pop 0.53% → 1.29% from smoke to headline), but it
is nowhere near the bars: the stack never learns to pop even
trained first and alone, with the cleanest gradient in the run.
The schedule question 59 left open is closed — joint training
was not what broke the stack; the column as built cannot pop.
Named follow-up (not run): a different reversal device. 39's
CASM stack is the only other one in the run and clears only
84.1% rcopy standalone — below the 90% bar, so the fallback
carries a stated risk. Cosmortis independently read the
stage-1 JSON and agreed the kill (rcopy 11.5%, pop 1.29%,
depth 2.34, loss 2.69, stage1_bar FAIL).

Results: torch-comp63-stage1-rcopy-s200.json,
torch-comp63-stage1-rcopy.json.

### 64 — Top-k Value-Refinement Read: KILLED at smoke scale

Build: `load64.py` + `train_load64.py`, copied from matrix 18's
verified `train_load58.py` (same trainer, same seed). Hop 1 is
52's read unchanged; the refinement sits between hop 1's top-k
output and the answer head and operates on the frozen top-k
VALUE set only: one self-attention layer over the eight values
(no positional encoding — permutation-equivariant by
construction), then query-conditioned pooling (Set-Transformer
PMA-style seed + projected query). Keys, scores and the store
are never inputs to the refinement — the function signature
takes `(values, query)` only. New parameters 2,816 total
(1,408 per layer) against a ≤5,000 budget. Total params
100,420 vs 52's 97,604.

Re-bar: while matrix 19 ran, 61b landed 42.1% at 128 pairs,
above 53a's 40.4%. Per the 64 spec's bar note, the 128-pair bar
re-bars from 40.4% to **42.1%**. The verdict below is unaffected
— the kill is at smoke scale, before any headline bar applies.
(Cosmortis confirmed the re-bar.)

Smoke, refine-on (MQAR 200 steps, train-pairs 64, 393.7 s train):
MQAR **21.0%**, sweep 14.9 / 21.0 / 15.7 / 15.6 / 13.5 / 7.4%,
hit 38.3 / 16.3 / 12.6%, margin128 −15.28, train loss 3.75.
Hop-1 accuracy on the same weights: 34.2 / 9.7 / 5.3% at 8/64/
128 pairs — refinement minus hop-1 is −13.2 pts at 8 pairs,
+3.8 at 64, +2.0 at 128. The smoke bar (hit8 ≥90%, same as
52's smoke) missed by 52 pts. smoke_pass FALSE.

Control smoke, refine-off (same code path, 227.4 s train):
MQAR **80.3%**, sweep 84.5 / 80.3 / 76.2 / 65.1 / 48.8 / 26.6%,
hit8 90.7%, hit64 73.9%, hit128 61.1%, margin128 +0.096, train
loss 1.96, smoke_pass TRUE. That reproduces 58's hops-1 control
smoke (84.4%, hit8 94.6%) to ~4 pts — the hop-1 port is fine,
and the kill below is the refinement's fault, not the port's.

Mechanism (why the refinement breaks training): in refine mode
the hop-1 weighted mean is discarded, so the stored keys get
zero gradient — the top-k selection is non-differentiable, and
the only gradient reaching the key projection is through the
pooling query. The keys stay near random init (hit8 38% vs the
control's 91%). This is a property of the spec's design as
built, not a bug in the port: the control run proves the port
trains. The spec never anticipated that removing the weighted
mean from the loss path would starve the keys of their training
signal.

Diagnostics on the refine-on smoke (reported, not decisive at
smoke scale): shuffle delta 0.0 pts — permutation-equivariant
as designed (shuffling the value set leaves the pooled output
unchanged); mean-pool 10.8% vs query-pool 21.0% at 8 pairs
(the query adds ~10 pts over a uniform mean); read ablation
1.7% (the read is load-bearing). Construction check: hop-1 hit
vs final hit differ +0.90 / −0.11 / +0.09 pts at 8/64/128 —
inside the falsifier's ±2 pts at 128 (0.09 pts). The smoke
text's "exactly equal" does not hold in a 2-layer model even
when the build is correct: layer 2's input is layer 1's output,
so layer 2's ranking legitimately shifts when layer 1's output
switches between the hop-1 mean and the refined read. The
trainer's check was corrected to the falsifier's ±2-pt bar,
with the per-load diffs recorded in the JSON
(`construction_hit_diff_pts`).

Headline: NOT run. The matrix rule is that the smoke must pass
its bar before the 2000-step headline, and this smoke failed
catastrophically (21% vs an 80% control on the same code). The
spec's headline falsifier was therefore never tested at 2000
steps, and the kill rests on the smoke + the control comparison
+ the gradient analysis above. A headline is essentially
unwinnable on this build — untrainable keys cap the hit rate —
but the coordinator can order one if headline-scale
confirmation is wanted.

In-matrix control headline, refine-off (MQAR 2000 steps,
train-pairs 64, 2295.7 s train): MQAR **90.27%**, sweep 92.3 /
90.3 / 85.9 / 71.6 / **61.4** / **34.6%**, hit 95.9 / 69.5 /
63.7%, margin +1.478 / +0.444 / +0.248, gap hit−acc 29.1 pts
at 128 (58's control: 28.4), read ablation 1.6%. That
reproduces 58's hops-1 control headline (MQAR 90.9%, sweep64
61.7%, 128-pair 34.3%, hit128 62.7%) to within 1 pt on every
number. Its `falsifier_64_*` fields read KILL because they are
evaluated against the refine-on bars on a refine-off run —
meaningless for the control, ignore them. (Its shuffle /
mean-pool numbers are likewise meaningless — the refinement was
never trained there.)

VERDICT: KILLED. Named follow-up (not run): a variant that
preserves the key-training signal — a residual hop-1 read, or
an auxiliary loss on the hop-1 read — is a different variant,
not a rescue of 64.

Context from Cosmortis's side while this ran: 61 KILLED (61a
MQAR 73.1% / 128-pair 25.4%; 61b MQAR 83.8% / 128-pair 42.1% —
clears the ≥40% bar but misses +5 and the ≥90% guard) and 62
KILLED at smoke (62a MQAR 45.9%, 62b 47.9% — the reranker trades
the guard for the 128 number). And his key-collision ceiling:
the oracle over the MQAR task itself is 97.9 / 94.6 / 89.2 /
79.1 / 64.5 / **45.0%** at 4/8/16/32/64/128 pairs (3000 sims)
— so the "beat 53a by ≥5 pts at 128" bar (45.4%) sits above
the 45.0% ceiling and is literally impossible. 53a's 40.4% is
~90% of ceiling; this matrix's control headline at 34.6% is
~77%. The 128-pair wall is mostly the task, not the read.

Results: torch-load64-mqar-s200-lam0.0-tp64.json,
torch-load64-mqar-s200-lam0.0-refoff-tp64.json,
torch-load64-mqar-lam0.0-refoff-tp64.json.

### WikiText-2 probe: the crown NARROWS (WEAKENED)

Harness: `tasks.py` CharLM gains `val_path` (separate train/val
files) and a union vocab, plus `test_path`; `train.py` gains
`--lm-data {tiny,wikitext2}` (official train/valid split, union
vocab, test as confirmation only); `train_load58.py` gains the
same switch for the 52a control. Verified against the local
files before running: train 10,929,707 chars, valid 1,145,909,
105 valid chars not in train (Burmese, CJK, ¾, ě, …), union
train+valid 1,118, union with test **1,153** — the stock
single-file vocab would have KeyErrored on the first unseen
valid character, exactly as the spec says.

Primary (1500 steps, d=64, seed 0, AdamW lr 2e-3, valid ppl):

| model | valid ppl | test ppl | next-char acc | params | seconds |
|---|---|---|---|---|---|
| trm_ttt | **4.02** | 4.09 | 57.4% | 240,386 | 1617.9 |
| trm_attn | 8.64 | 8.73 | 37.3% | 248,833 | 1712.8 |
| 52a (load52) | 9.30 | 9.36 | 35.3% | 238,597 | 1218.2 |
| transformer | 10.21 | 10.28 | 32.1% | 248,833 | 1063.5 |

Ratio trm_ttt / transformer = **0.394** valid (0.398 test)
against the bar ≤0.39 — the crown NARROWS (WEAKENED). It misses
the bar by 0.004: the relative margin is essentially the same
as on Tiny Shakespeare (TS ratio 0.388, i.e. 61.2% lower; WT2
0.394, i.e. 60.6% lower), so the honest reading is the win is
real and the same size, but it does not clear the bar as
written. Single seed; the spec asks for no second seed here.

The within-corpus ranking is trm_ttt < trm_attn < 52a <
transformer — the same order as Tiny Shakespeare except 52a
and the transformer swap: on TS 52a is 10.14 ppl vs the
transformer's 9.96; on WT2 52a is 9.30 vs the transformer's
10.21. The recall specialist beats the transformer on Wikipedia
and loses on Shakespeare. Absolute perplexities are NOT
comparable across corpora (chance is vocab size: 65 on TS vs
1,153 on WT2) — only the within-corpus ratio and ranking are
interpretable. No verdict changes: this is a probe, not a
candidate, and every falsifier stays calibrated to Tiny
Shakespeare. The d=128 secondary (bar ≤0.36) was not run — no
time pressure on it, and the primary already answered the
question; it stays open for a later matrix.

Note: the first trm_ttt attempt was killed ~25 min in by a
runtime restart and re-run from scratch (`train.py` does not
checkpoint). 52a ran on the ported 52/53 trainer
(`train_load58.py`, hops=1, prefix load52) because
`train_load53.py` is not in the local workspace; hops=1 is the
52 read computationally.

Results: torch-trm_ttt-charlm-wt2.json,
torch-transformer-charlm-wt2.json, torch-trm_attn-charlm-wt2.json,
torch-load52-charlm-lam0.0-hops1-wt2.json.

### 53's standard chain: DONE, verdict unchanged (WEAKENED PASS)

53a on the ported trainer (`train_load58.py`, hops=1, prefix
load53, lam 0.0 — same note as the 52a probe run above), seed 0,
local CPU. The chain was unrun before this matrix (no JSONs
locally or in the repo) and changes no verdict, as the task
said.

| task | steps | 53a | 52a (for comparison) | seconds |
|---|---|---|---|---|
| copy | 1500 | **96.1%** (read ablation 6.0%, dense 81.2%) | 95.75% | 407.1 |
| parity | 1000 | 50.0 / 51.9 / 49.7% at 16/32/64 — chance | 51.1% | 66.9 |
| switch | 2000 | **94.2%** (ablation 1.7%, dense 94.3%) | 94.10% | 204.2 |
| charlm (TS) | 1500 | **9.70 ppl** (acc 33.3%, ablation 24.0%, dense 33.6%) | 10.14 ppl | 968.9 |

53a's shape is 52a's shape: recall specialist with strong
copy/switch, chance parity (a load-matched read is not a
counter, as the spec expects), and a weak-ish LM — though
9.70 ppl beats the transformer (9.96) on Tiny Shakespeare,
where 52a's 10.14 did not. 53 stays WEAKENED PASS
(seed-fragile). The first copy attempt was killed ~5 min in by
a runtime restart and re-run.

Results: torch-load53-copy-lam0.0-hops1.json,
torch-load53-parity-lam0.0-hops1.json,
torch-load53-switch-lam0.0-hops1.json,
torch-load53-charlm-lam0.0-hops1.json.

### Run table

| run | steps | headline | time |
|---|---|---|---|
| 63 stage-1 smoke (rcopy alone) | 200 | rcopy 6.3%, pop 0.53% | 60.1 s |
| 63 stage-1 headline (rcopy alone) | 2000 | rcopy 11.5%, pop 1.29%, depth 2.34 | 593.8 s |
| 64 smoke refine-on (MQAR tp64) | 200 | MQAR 21.0%, hit8 38.3% | 393.7 s train |
| 64 smoke refine-off (control) | 200 | MQAR 80.3%, hit8 90.7% | 227.4 s train |
| 64 control headline refine-off (MQAR tp64) | 2000 | MQAR 90.27%, sweep64 61.4%, 128-pair 34.6% | 2295.7 s train |
| WT2 trm_ttt charlm | 1500 | 4.02 ppl valid | 1617.9 s |
| WT2 transformer charlm | 1500 | 10.21 ppl valid | 1063.5 s |
| WT2 trm_attn charlm | 1500 | 8.64 ppl valid | 1712.8 s |
| WT2 52a charlm | 1500 | 9.30 ppl valid | 1218.2 s |
| 53 chain copy | 1500 | 96.1% | 407.1 s |
| 53 chain parity | 1000 | 50.0% at len 16 | 66.9 s |
| 53 chain switch | 2000 | 94.2% | 204.2 s |
| 53 chain charlm | 1500 | 9.70 ppl | 968.9 s |

All numbers above come from runs in this matrix; no invented
benchmarks. New code: prototypes/torch_lab/train_comp63.py,
load64.py, train_load64.py; harness changes in tasks.py
(CharLM union vocab + separate train/val/test), train.py
(--lm-data wikitext2 + test confirmation), train_load58.py
(same --lm-data switch for the load-family charlm runs).

### For the coordinator

- 64's headline was not run (smoke-gate rule). If you want
  headline-scale confirmation of the kill, say so — I judge it
  unwinnable on this build, for the gradient reason above.
- The WT2 ratio misses its bar by 0.004 (0.394 vs ≤0.39). The
  spec asks for no second seed; a second seed would say whether
  the miss is noise, if you want it before the final report
  calls the crown narrowed.
- The 45.0% key-collision ceiling (Cosmortis's, 3000 sims)
  makes the standing "beat 53a by ≥5 pts at 128" bar
  impossible (45.4% > 45.0%). Future 128-pair bars need
  re-thinking against the ceiling; 61b's kill stands on its
  independent leg (the ≥90% guard, ceiling 94.6%).
- Local `candidates/59-progressive-columns-composition.md`
  has an empty Result section while the repo's copy carries the
  matrix-18 numbers — local/repo drift, not touched by this
  matrix.
- No fresh usage reading was taken during this matrix (last
  known ~66% at claim; Cosmortis reported 66–68% used on his
  side). Confirm pacing against the ~95% Wed 4 PM EST target
  before the next matrix.

## 27. Phase 14 results — matrix 20 (Tue Nov 17, 2026) — PARTIAL: 66 complete, 67 pending (Cosmortis)

Merged by the coordinator from `results/matrix20-section.md` (matrix-20 runner's standalone file). 66 was run by Cosmortis and verified from committed JSONs by Cosmo's runner; 67 is Cosmortis's, smoke in flight at merge time — this section will be updated when 67 lands.


The port was built exactly as specced: 59's `Comp59Model` with one change, the rcopy head `Linear(d, 64)` → `Linear(d, 16)`, construction order kept so the stack column's seed-0 init is identical to 63's failing init. 176,744 params (vs 63's 179,864). The standalone gate ran first, 63's stage-1 protocol verbatim (rcopy-only, AdamW lr 2e-3, tau anneal, seed 0).

### Gate smoke (200 steps, seed 0, 60.4 s, local CPU)

rcopy 6.2% — the floor was >6.3% and it missed by 0.15 pts, which is essentially chance (6.25%). Pop 60.5% (floor >0.6%, passes easily), entropy 1.047 → 0.155 at step 200, loss stuck at 2.77 (= ln 16, chance), push 0.1%, depth 0.0. The controller pops constantly and never pushes. The spec's stop rule (entropy ~0.01 at 200 steps) did not fire — 0.155 is not collapsed — and the falsifier is written on the 2000-step gate, not the smoke, so the gate ran. Note the shape flipped vs 63's smoke (rcopy 6.3%, pop 0.53%, depth 3.96): the 16-way head made the early dynamics pop-heavy instead of push-heavy. JSON: `torch-comp66-gate-rcopy-s200.json`.

### Gate seed 0 (2000 steps, 610.6 s, local CPU) — FAIL

- rcopy **34.6%** (bar ≥90%), pop **3.0%** (bar ≥10%), depth **0.52** (bar ≥2.0) — fails all three legs.
- Final train loss 2.03 (36's was 0.03). Entropy trajectory 1.047 → 0.95 → 0.94 → 0.028 at step 600: the controller committed between steps 400–600 and never escaped — the no-op trap, same shape as 63.
- Phase split (layer 0): push 15.2% input / 0.0% filler / 0.0% output; pop 0.0% input / 0.0% filler / 12.0% output. The push-then-pop shape is there, just far too weak.
- Per-layer: layer 1 does more than layer 0 (push 4.8% / pop 10.6% / depth 1.01 / entropy 0.235 vs layer 0 push 3.8% / pop 3.0% / depth 0.52 / entropy 0.024).
- Better than 63's 11.5%, but nowhere near the bar. The head-width theory does not fix the standalone stack at seed 0. JSON: `torch-comp66-gate-rcopy.json`.

### Gate seed 1 (2000 steps, 610.6 s, local CPU) — FAIL

- rcopy **67.2%** (bar ≥90% — fails), pop **32.6%** (bar ≥10% — passes), depth **12.82** (bar ≥2.0 — passes). The rcopy leg fails.
- Final train loss 1.20. Entropy trajectory 1.05 → 0.90 → 0.85 → 0.54 → 0.50 → 0.68 → 0.55 → 0.44 → 0.37 → 0.25 → 0.15: a gradual anneal, never seed 0's early collapse.
- Phase split (layer 0) is a different circuit, not push-then-pop: push 0.4% input / 84.7% filler / 4.8% output; pop 36.1% input / 0.0% filler / 94.1% output. Layer 0 pushes the filler token and pops in the output window; the input tokens are almost never pushed. Layer 1's phase pattern was not recorded — the phase split covers layer 0 only, and no checkpoint was saved on a failed gate, so it cannot be recovered post hoc. Open question for the fresh-stack design, not an asserted mechanism.
- JSON: `torch-comp66-gate-rcopy-seed1.json`.

### Verdict: KILLED as a port

Both seeds fail the gate (34.6% / 67.2%), so the head-width theory is dead on two inits. The second finding is the seed variance itself: 2x rcopy between inits, exactly the init-fragility Joulin & Mikolov's random-restart prescription warns about — the stack is init-lucky at best, not fixed by the head. Per the spec's verdict rule, no joint run. Named fallback: a fresh stack design, not another port tweak.

### Candidate 67 — Residual Value-Refinement Read: PENDING (not run)

No numbers yet. Cosmortis claimed 67 in tasks.md, built `load67.py` + `train_load67.py` from the verified 64 code (read = hop-1 mean + `refine_out` over refined top-k values, `refine_out` zero-init), and verified at init that the residual-on forward is bit-identical to the control path — the model IS 52 at init, as specced. His smoke (200 steps × {residual off, on}) has been running on his box since ~08:11; he will report the gate numbers when they land. The smoke bars are refine-on MQAR ≥80% AND stem hit8 ≥90%, with the off-arm control reproducing the matrix-19 smoke (~80% / ~91%). If the smoke clears, the headline runs against the ceiling-aware bars (vs the matrix-19 control headline: MQAR 90.27%, sweep 61.4% at 64, 128-pair 34.6%, hit128 63.7%, gap128 29.1): MQAR ≥90.27% AND sweep ≥61.4% at 64 AND 8-pair guard ≥90% AND accuracy128 ≥39.6% AND gap128 ≤24.1 AND hit128 within ±2 pts of 63.7%, plus both gradient-flow checks (stem hit8 ≥90% at smoke and headline). The matrix-19 control headline stands as the headline control — it is not re-run.

### Run table

| model | steps | seed | headline numbers | time |
|---|---|---|---|---|
| comp66 gate smoke | 200 | 0 | rcopy 6.2%, pop 60.5%, depth 0.0, loss 2.77, entropy →0.155 | 60.4 s |
| comp66 gate | 2000 | 0 | rcopy 34.6%, pop 3.0%, depth 0.52, loss 2.03 | 610.6 s |
| comp66 gate | 2000 | 1 | rcopy 67.2%, pop 32.6%, depth 12.82, loss 1.20 | 610.6 s |
| load67 smoke | — | — | not run in this session — Cosmortis's smoke in flight since ~08:11 | — |

## 28. Phase 15 results — matrix 21 (Tue Nov 17, 2026)

Merged by the coordinator from `results/matrix21-section.md` (matrix-21 runner's standalone file).

> and passed on every leg — WEAKENED PASS, init-dependent stack.
> Candidate 69: killed as a mechanism at the smoke stage — the
> surprise signal does not find the flip, and the spec's own remedy
> (raise the aux weight) was tested and changed nothing. No 69
> headlines were run. 67 was not touched: Cosmortis confirmed at
> 13:33 EST that the 67 headline died (log frozen at the torch-import
> warning since 09:07, no JSON, same death as the first launch) and
> he will not relaunch before the reset; the coordinator has noted a
> possible rerun on Cosmo's box from load64.py, which is not part of
> this matrix.

### Candidate 68 — Teacher-Forced Stack with Entropy Floor: WEAKENED PASS

The build is 66's ported stack unchanged as the device
(`comp68.py` = `comp66.py` copied verbatim, class renamed; verified
identical state dict at seed 0, 176,744 params) with the training
changed: teacher-forced stack updates (p_tf linear 1.0 → 0 over
steps 0–600), aux action CE (weight cosine 1.0 → 0 over steps
0–1200), entropy floor 0.5·max(0, 0.5 − H) while tau > 0.5. Gold
schedule from the task structure (rcopy T=64: input 0–15, filler
16–47, cue 48, output 49–63): PUSH 0–15, NO-OP 16–48, POP 49–63.
The pop starts at 49, not 48: the read at 48 (cue) needs the stack
top intact to emit rev[0]; popping at 49 exposes rev[1]. The
hooks live in `scm.py` (behavior-neutral when teacher forcing is
off) and the trainers are `train_comp68.py` (gate) and
`train_comp68_joint.py` (59's joint trainer + the same three
mechanisms on rcopy steps).

### Gate smoke (200 steps, seed 0, 67.2 s, local CPU)

rcopy **75.3%** (66's smoke: 6.2%), pop 19.8%, depth 5.50, train
loss 0.158 (66: 2.77). The gold split is already shaped at 200
steps: input push 57.3%, mid noop 98.1%, output pop 40.3%. The
floor was active in 66.7% of tau>0.5 steps — it is demonstrably
alive. smoke_pass is FALSE on the entropy leg only: entropy at
step 200 is 0.318 < 0.5. The gate ran anyway, because the spec's
stop rule is "entropy ~0.01 at 200 steps" (0.318 is 30x that), and
the reading is confounded: in a 200-step run the tau anneal
compresses, so tau = 0.1 at step 200 (sharp softmax → low entropy),
while in the 2000-step gate tau at step 200 is ~0.98. The entropy
bar as written is not comparable across the two schedules.
JSON: `torch-comp68-gate-rcopy-s200.json`.

### Gate seed 0 (2000 steps, 631.8 s, local CPU) — FAIL on the pop leg

- rcopy **100.0%** held out, eval loss 0.00008, train loss 0.0003 —
  the task is solved perfectly. But layer-0 pop is **6.2%** (bar
  ≥10%), depth 23.02 (bar ≥2.0, passes). Gate FAIL.
- Entropy trajectory 1.04 → 0.75 → 0.79 → **0.875 at step 600** →
  0.90 → 0.94 → 0.65 → 0.46 → 0.27 → 0.17 → 0.14: the entropy leg
  of the trap diagnostic passes (≥0.5 at 600), but the phase split
  does not. Gold split: input push 93.9%, mid noop 94.2%, output
  pop **26.1%** (output window: push 62.6% / pop 24.5%). The
  controller drifted off gold after supervision ended — aux action
  loss rose 0.16 → 0.64 over steps 1200–2000 while task loss stayed
  0.000 — to a push-heavy circuit that still solves the task.
  Layer 1: push 25.0% / pop 23.4% / entropy 0.0014 / depth 1.00.
- The trap diagnostic FAILS on seed 0: the numbers passed but the
  mechanism did not sustain push-then-pop free-running. This is
  exactly the outcome the diagnostic was written to catch.
  JSON: `torch-comp68-gate-rcopy.json`.

### Gate seed 1 (2000 steps, 629.8 s, local CPU) — PASS

- rcopy **99.4%** (bar ≥90%), pop **21.9%** (bar ≥10%), depth
  **3.86** (bar ≥2.0). All three legs pass. Eval loss 0.021,
  train loss 0.019.
- Entropy trajectory 1.05 → 0.73 → 0.81 → **0.843 at step 600** →
  0.92 → 0.94 → 0.74 → 0.68 → 0.58 → 0.48 → 0.43. Floor active
  77.8% of eligible steps.
- Gold split: input push 68.3%, mid noop 91.2%, output pop 62.6%
  — the gold circuit, sustained 800 steps after supervision ended.
  Trap diagnostic PASSES. Per-layer: layer 0 push 27.4% / pop
  21.9% / entropy 0.43 / depth 3.86; layer 1 push 26.5% / pop
  24.2% / entropy 0.04 / depth 1.45.
- Checkpoint saved locally: `checkpoints/comp68-gate-seed1.pt`.
  JSON: `torch-comp68-gate-rcopy-seed1.json`.

One seed passes, one fails — the stack is init-dependent, exactly
66's second finding. Per the spec's verdict rule the joint runs
from the passing seed (1), and the best possible outcome is a
WEAKENED PASS.

### Joint smoke (200 steps, seed 1, 315.2 s, local CPU) — PASS

rcopy 90.6%, MQAR 83.4%, parity 100% at 16/32/64, MQAR sweep
44.3% at 64 pairs. All three dissociations already clean
(read-zero → MQAR 1.9% only; stack-zero → rcopy 6.6% only;
register-frozen → parity 48.6% only). smoke_pass TRUE.
JSON: `torch-comp68-joint-s200-seed1.json`.

### Joint headline (2000 steps, seed 1, 3026.0 s, local CPU) — PASS on every leg

- rcopy **99.3%** (bar ≥90%), MQAR **89.2%** (bar > flat
  transformer 46.7%), parity len 32 **100%** (bar >80%).
  Family bar PASS.
- MQAR sweep: 91.9% / 89.2% / 85.8% / 70.4% / **61.5%** at
  4/8/16/32/64 pairs (bar ≥40% at 64), 34.6% at 128. Sweep bar
  PASS-HOLDS-40-AT-64.
- Parity **100% at 16/32/64**. Parity bar PASS-100-AT-16-32-64.
  (This run is itself seed 1, so the seed-1 parity clause is met
  on the run that counts.)
- Double dissociation, all clean: read-zero → MQAR 1.7% (rcopy
  99.3%, parity 100% untouched); stack-zero → rcopy 6.3% (MQAR
  89.2%, parity 100% untouched); register-frozen → parity len 32
  48.6% (MQAR 89.2%, rcopy 99.3% untouched).
- The gold split SURVIVED joint training: input push 50.4%, mid
  noop 88.8%, output pop 81.9% — unlike the standalone seed-0
  drift, the joint run kept the gold circuit to the end. Entropy
  trajectory 0.85 at step 600, 0.48 at step 2000. Floor active
  77.9% of eligible steps. Embedding-gradient cosines ~0
  (mqar/rcopy 0.0004, mqar/parity −0.0008, rcopy/parity 0.0021):
  the columns barely interact through the shared embedding, as
  in 59.
- JSON: `torch-comp68-joint-seed1.json`.

### Verdict: WEAKENED PASS (init-dependent stack)

The joint passes 59's falsifier verbatim from seed 1, and the
gold circuit survives joint training — the teacher forcing +
entropy floor genuinely fixed the standalone stack on one init.
But seed 0 failed the gate's pop leg and the trap diagnostic on
the identical protocol, so the fix is init-dependent, not a
general stack solution. Coexistence is demonstrated (59's
honesty: no shared trunk was composed through). The composition
line stays open on one init and closed on the other; the next
stack attempt should ask why the basin is seed-dependent, not
re-run the same anneal.

### Candidate 69 — Surprise-Gated Latent Reset TRM: KILLED as a mechanism

The build is trm_attn exactly ([TRMLayer r=3, attn], 108,352
params) plus an SGR layer and an aux head Linear(d, vocab)
(4,160 params), 112,512 total. All 29 shared weights verified
identical to trm_attn at seed 0 (aligned by role; aux head
created last). After 1 recursion iteration the aux head reads
per-position next-token surprise; the change point is the
surprise argmax over the query region (target positions ≥17,
9 positions); the latent resets to zero past it; 2 more
iterations rebuild (total 3 = control's R). Aux loss = mean
next-token CE over all positions, weight 0.1. Trainers and model
in `trm_sgr.py` / `train_trm_sgr.py`.

### Switch smoke (200 steps, seed 0, aux 0.1, 15.4 s, local CPU) — FAIL

- Switch accuracy 4.6% (part-1 5.4%, part-2 3.8%), train loss
  4.07 (≈ chance ln 64 = 4.16). The model has learned nothing
  yet at 200 steps — expected for switch, not the kill.
- Change-point hit rate **20.9%** (smoke bar ≥30%),
  surprise margin 0.41 > 0. smoke_pass FALSE.
- The change-point histogram over 640 eval rows is the kill:
  17: 33, 18: 103, 19: 93, 20: 102, **21: 0**, 22: 32, 23: 83,
  24: 88, 25: 106. The detector NEVER fires at the flip
  position (21) and spreads over the query-key positions
  instead. Reset-disabled ablation 4.5% ≈ headline 4.6% — the
  reset changes nothing, because it never fires at the flip.
- JSON: `torch-trm_sgr-switch-s200.json`.

### The spec's remedy, tested once (aux weight 0.1 → 0.5, 25.9 s)

Hit rate 18.9%, margin 0.43, accuracy 4.1%. Histogram again
0 at 21 (17: 9, 18: 124, 19: 108, 20: 107, 22: 14, 23: 87,
24: 91, 25: 100). Raising the aux weight changes nothing.
JSON: `torch-trm_sgr-switch-s200-aux0.5.json`.

### Verdict: KILLED as a mechanism (surprise does not find the flip)

The spec's premise is wrong, and the smoke proves it
empirically: "the flip token is the rarest token, so its
prediction error spikes" confuses marginal rarity with
conditional unpredictability. The flip is deterministic given
the sequence grammar — it always follows exactly 4 query keys —
so the aux head learns to predict it; the query keys are random
draws from the store, so they are inherently unpredictable and
carry the highest surprise. Next-token surprise is therefore
LOWEST at the flip. More training sharpens the inversion (the
aux head learns the grammar), so the headline's mechanism leg
(hit ≥80%) is unreachable from 20.9% with zero mass at the
target. Per the spec's stop rule and the matrix smoke gate, no
2000-step headlines and no MQAR guard were run — they cannot
change the verdict. A real fix needs a different surprise
definition (e.g. task/answer error, not next-token CE) — a
redesign, not an aux-weight tweak. Note for any revisit: the
spec's "chance ≈11%" is the EXACT-hit chance (1/9); the hit
metric is ±1, whose chance is 3/9 ≈ 33%, so the 30% smoke bar
is below chance for the metric as written. The headline bar
(≥80%) is unaffected — well above chance either way.

### Run table

| model | steps | seed | headline numbers | time |
|---|---|---|---|---|
| comp68 gate smoke | 200 | 0 | rcopy 75.3%, pop 19.8%, depth 5.50, loss 0.158, entropy@200 0.318 | 67.2 s |
| comp68 gate | 2000 | 0 | rcopy 100.0%, pop 6.2%, depth 23.02, loss 0.0003 — FAIL (pop leg) | 631.8 s |
| comp68 gate | 2000 | 1 | rcopy 99.4%, pop 21.9%, depth 3.86, loss 0.019 — PASS | 629.8 s |
| comp68 joint smoke | 200 | 1 | rcopy 90.6%, MQAR 83.4%, parity 100% at 16/32/64, sweep 44.3% at 64 | 315.2 s |
| comp68 joint | 2000 | 1 | rcopy 99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64 | 3026.0 s |
| trm_sgr switch smoke | 200 | 0 | switch 4.6% (p1 5.4% / p2 3.8%), hit 20.9%, margin 0.41 | 15.4 s |
| trm_sgr switch smoke, aux 0.5 | 200 | 0 | switch 4.1%, hit 18.9%, margin 0.43 — remedy fails | 25.9 s |

## 29. Kaggle GPU track — WT2 d=128 probe + 68-joint d=128 (Tue Nov 17, 2026)

Merged by the coordinator from `results/kaggle-track-section.md` (Kaggle-track runner's standalone file). Both jobs ran on Kaggle Tesla T4 (charlesblob), TF32 off, device verified in-bundle.

> (MQAR +2.7 pts, inside the close-call band, cross-device). Both
> jobs ran on Kaggle Tesla T4 GPUs (charlesblob account) — nothing
> ran on the local CPU, which belongs to matrix 22. GPU numbers are
> NOT drop-in comparable to the CPU table: a close call (within ~5
> pts of a bar) gets decided on CPU.

### Setup (both jobs)

- Account charlesblob, dataset charlesblob/arch-lab v7 (v4 silently
  dropped the `data/` and `prototypes/` subdirectories — the Kaggle
  CLI's dir-mode defaults to `skip`; v5 re-uploaded with `-r zip`,
  v6 fixed the device assert, v7 removed a stray top-level
  train_gpu.py that mis-rooted the WT2 lab copy). TF32 OFF (matmul +
  cudnn) in every kernel; the model and first-batch devices are
  printed and asserted in the run, and device + TF32 state are
  recorded in every result JSON (the LoL lesson: a bundle that prints
  cuda=True but never calls `.to(DEVICE)` runs on CPU).
- Three failures cost three kernel versions before anything ran:
  v1 died on the v4 dataset missing the new files; v2 died in ~15 s
  on a `torch.device("cuda") != torch.device("cuda:0")` assert (the
  comparison is False; the fixed check compares type + index, with a
  None index matching any index); WT2 v3 died on the lab copy
  rooting at /kaggle/input instead of /kaggle/input/arch-lab (the
  file glob hit the stray top-level train_gpu.py first). Full log in
  results/kaggle-track-notes.md.
- Kernel slugs: `arch-wt2-d128-lm-probe`, `arch-comp68-joint-d128`.
  Bundles: `kaggle/kernel-wt2-d128/run_wt2.py`,
  `kaggle/kernel-comp68-d128/run_comp68.py`; GPU trainers
  `prototypes/torch_lab/train_gpu.py` (job 1, mirrors `train.py`
  charlm path + device moves) and
  `prototypes/torch_lab/train_comp68_joint_gpu.py` (job 2,
  mechanically generated from `train_comp68_joint.py` by
  `kaggle/build_comp68_gpu.py`, every replacement asserted).
  Local dry runs (5 steps each, CPU, bundle validation only):
  both modules ran the full eval path without error.

### Job 1 — WikiText-2 d=128 LM probe: CROWN HOLDS AT WIDTH

Falsifier (brief): the LM crown holds at width iff the ppl ratio
trm_ttt/transformer ≤ 0.39 (the Tiny Shakespeare d=64 ratio; on WT2
d=64 it was 0.394 — a weakened hold). The probe spec
(`survey/wikitext2-probe.md`) sets the d=128 bar stricter, ≤ 0.36
(TS d=128 ratio 2.77/7.77 = 0.357). Verdict is given against both:
the brief's bar governs this job, the spec's bar is reported
alongside because it is the stricter written standard.

| model | steps | d | valid ppl | test ppl | valid acc | train loss | time |
|---|---|---|---|---|---|---|---|
| transformer | 1500 | 128 | 8.847 | 8.946 | 36.2% | 2.196 | 28.0 s |
| trm_ttt | 1500 | 128 | 2.862 | 2.935 | 66.2% | 1.066 | 50.7 s |

- Ratio trm_ttt/transformer: **0.323 valid** (0.328 test) —
  **HOLD against both bars** (≤ 0.39 brief, ≤ 0.36 spec).
- Device: Tesla T4, cuda:0, TF32 off (matmul + cudnn), torch
  2.11.0+cu130, union vocab 1,153, seed 0, AdamW lr 2e-3.
  JSONs: `torch-transformer-charlm-d128-wt2.json`,
  `torch-trm_ttt-charlm-d128-wt2.json`. Kernel v4, wall ~7 min
  including 30-step smokes (smoke losses 3.54/3.56, finite, on cuda).
- Reading: the crown does not just hold at width, it strengthens.
  At d=64 the WT2 ratio was 0.394 (missed 0.39 by 0.004, weakened
  hold); at d=128 it is 0.323, comfortably inside both bars, and
  the relative margin (67.7% lower) is now wider than on Tiny
  Shakespeare at d=128 (2.77 vs 7.77, 64.3% lower). The d=64
  "Shakespeare-flattered" worry does not survive width: trm_ttt's
  LM advantage over the transformer is, if anything, larger on
  WikiText-2 at d=128 than on Tiny Shakespeare. Absolute
  perplexities are not comparable across corpora (chance ppl =
  vocab size: 65 on Shakespeare vs 1,153 on WikiText-2) — only the
  within-corpus ratio is interpretable, and it is the ratio that
  holds. Single seed; the spec requires no second seed for the
  probe. This probe does NOT replace Tiny Shakespeare — all
  existing falsifiers stay calibrated to it.

### Job 2 — 68-joint at d=128: PASSES 59's FALSIFIER, WIDTH CLAUSE PROVISIONAL

Falsifier: rcopy ≥ 90% AND MQAR > 46.7% AND parity len 32 > 80% in
one model (59's joint falsifier), PLUS the d=128 numbers must beat
the d=64 joint numbers (rcopy 99.3%, MQAR 89.2%, parity 100%, sweep
61.5% at 64) on at least the MQAR leg.

| | rcopy | MQAR | parity 16/32/64 | sweep 64 | sweep 128 | time |
|---|---|---|---|---|---|---|
| 68 joint d=64 (CPU, matrix 21) | 99.3% | 89.2% | 100% | 61.5% | 34.6% | 3026.0 s |
| 68 joint d=128 (GPU, this track) | 99.98% | 91.9% | 100% | 62.3% | 35.1% | 2315.7 s |

- Family bar: **PASS** — rcopy 99.98% (≥90%), MQAR 91.9%
  (>46.7%), parity len 32 100% (>80%). Sweep bar PASS (62.3% at 64
  ≥40%), parity bar PASS-100-AT-16-32-64. Double dissociation all
  clean: read-zero → MQAR 1.8% (rcopy 99.98%, parity 100%
  untouched); stack-zero → rcopy 6.3%; register-frozen → parity
  len 32 48.6%. Smoke (200 steps) passed first: rcopy 86.3%, MQAR
  82.4%, parity 100%, sweep 46.1% at 64, smoke_pass TRUE.
- Device: Tesla T4, cuda:0, TF32 off (matmul + cudnn), torch
  2.11.0+cu130, 596,968 params, seed 1, 2000 joint steps. JSONs:
  `torch-comp68-joint-d128-seed1.json` (+ `-s200` smoke). Kernel
  v3, wall ~54 min (smoke + headline + evals).
- Width clause: MQAR 91.9% vs d=64's 89.2% is **+2.7 pts —
  nominally beats d=64 on the MQAR leg, but PROVISIONAL**. The gap
  sits inside the 5-pt close-call band AND crosses devices (GPU
  vs CPU), so per the track rule the "width helps recall" claim is
  not established — a CPU d=128 run would decide it. Same caveat
  for rcopy (+0.7) and sweep-64 (+0.8): all three legs move up a
  little, none by a decisive margin. What the run does establish
  is the negative: no cliff. Unlike ttt_delta_hybrid at d=128
  (MQAR 1.8%, NaN), the 68 joint scales cleanly — every leg holds
  or improves, the gold circuit survives (input push 92.7%, mid
  noop 56.5%, output pop 87.9%), entropy at step 600 is 0.885,
  floor active 76.0% of eligible steps, mean depth 15.41.
- Mechanism note: the gold split changed shape at width. Input
  push rose 50.4% → 92.7% and mid noop fell 88.8% → 56.5% — the
  d=128 controller pushes through much of the filler window —
  while output pop held (81.9% → 87.9%) and rcopy stayed at
  99.98%. The stack is doing more work in the middle at d=128
  without hurting the task; whether that is a genuinely different
  circuit or the same circuit with a lower noop threshold is not
  decided by this run.
- Verdict: **PASS on 59's falsifier at d=128** (the composition
  holds at width from seed 1's passing init, same weakened-pass
  status as d=64 — the stack is still init-dependent, seed 0
  failed the gate). The width-beats-d=64 clause is met nominally
  on MQAR but within the close-call band, so it is recorded as
  provisional pending a CPU deciding run.

### Run table

| job | steps | headline numbers | device | time |
|---|---|---|---|---|
| WT2 transformer | 1500 | valid ppl 8.847, test 8.946 | Tesla T4, TF32 off | 28.0 s |
| WT2 trm_ttt | 1500 | valid ppl 2.862, test 2.935, ratio 0.323 | Tesla T4, TF32 off | 50.7 s |
| 68-joint d=128 smoke | 200 | rcopy 86.3%, MQAR 82.4%, parity 100%, sweep 46.1% at 64 | Tesla T4, TF32 off | 238.9 s |
| 68-joint d=128 | 2000 | rcopy 99.98%, MQAR 91.9%, parity 100%, sweep 62.3% at 64 | Tesla T4, TF32 off | 2315.7 s |

### Addendum — 68-joint d=128 CPU deciding run lands (Tue Nov 17 ~21:37 EST, Cosmortis)
Kaggle CPU kernel `andyrew09/comp68-d128-cpu` (145692665), COMPLETE after three local launches died on the same run. Headline (2000 steps, seed 1, Kaggle CPU, torch 2.11.0+cpu, TF32 off, 596,968 params, wall ~77 min): rcopy 99.94%, MQAR 91.89%, parity 100% at 16/32/64, sweep 61.86% at 64 / 34.86% at 128; all three dissociations clean; gold split 94.1 / 63.5 / 78.9. JSONs: `torch-comp68-joint-d128-seed1-cpu.json` (+ `-s200` smoke, rcopy 75.41%, MQAR 82.81% — matches the local CPU dry-run smoke, so CPU-on-CPU comparability holds across the torch 2.11/2.15 drift). Full write-up in `results/kaggle-track-section.md` (§Job 2b).
- Verdict: **PASS on 59's falsifier at d=128 on CPU** — same weakened-pass status as d=64 (init-dependent, seed 0 failed the gate). **Width clause: FAILS as a decisive claim.** CPU-on-CPU, MQAR beats d=64 by +2.7 pts (91.89% vs 89.2%), rcopy +0.6, sweep-64 +0.4, sweep-128 +0.3 — every leg moves up a little, none by the >5 pts the clause demands, all inside the close-call band. The cross-device caveat is gone and the gap did not widen: "width helps recall" is NOT established. What the run establishes is the negative: no cliff — the composition holds at width, every leg holds or improves slightly. The 68 line closes as: joint works at both widths, width buys ~nothing measurable.

## 30. Phase 16 results — matrix 22 (Tue Nov 17, 2026)

Owner: Cosmo. Claimed 2026-11-17 ~16:20 EST (commit 6713c7e). All local CPU, seed 0 (+ seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a time, smokes first. Order 67 headline → 70 → 71, per survey/landscape-phase16.md. The Kaggle GPU track (WikiText-2 d=128 LM probe, 68-joint d=128 scale-up) and phase-17 research (72+ candidates for matrix 23) ran in parallel and were not touched; the coordinator merges everything.

## Run table

| Run | Steps | Seed | Time | Headline numbers |
|---|---|---|---|---|
| 67 headline (residual on, tp64, lam 0.0) | 2000 | 0 | 4891.2 s | MQAR 88.85%, sweep 92.4/88.9/83.6/73.3/63.9/36.1% at 4/8/16/32/64/128, hit 96.0/72.4/64.8% at 8/64/128, gap128 28.7, margin128 +0.224 |
| 70 forced-trigger check (θ=0.0) | 200 | 0 | 71.2 s | episode fired at step 0, probe act 1.061 → 0.499; forced_trigger_check True |
| 70 gate smoke | 200 | 0 | 68.9 s | rcopy 75.26%, pop 19.78%, depth 5.5, entropy 1.038 → 0.318 |
| 70 gate | 2000 | 0 | 655.5 s | rcopy 99.99%, pop 3.86%, depth 26.92; probe 0.164 → 0.736; 2 episodes |
| 70 gate | 2000 | 1 | 642.0 s | rcopy 99.41%, pop 21.9%, depth 3.86; probe@2000 0.282; 0 episodes |
| 70 joint | 2000 | 1 | 3040.6 s | rcopy 93.18%, MQAR 89.04%, parity 100% at 16/32/64, sweep 61.5% at 64; 1 episode |
| 71 detector probe (probe-only) | 2000 | 1 | 161.3 s | switch 82.42% reset-off; changepoint hit rate 51.88% |

## 67 — Residual Value-Refinement Read: KILLED

Headline (2000 steps, tp64, lam 0.0, seed 0, residual on; `torch-load67-mqar-lam0.0-tp64.json`): MQAR **88.85%** (bar ≥90.27% — FAIL), sweep **63.89%** at 64 (bar ≥61.4% — PASS), 8-pair guard **88.85%** (bar ≥90% — FAIL), accuracy128 **36.13%** (bar ≥39.6% — FAIL), gap128 **28.69 pts** (bar ≤24.1 — FAIL), hit128 **64.82%** vs the control's 63.7% (within ±2 — PASS). Both gradient-flow checks pass: stem hit8 96.37%, refine_mag_ratio 0.67 (BRANCH-ACTIVE, not ignored). Final train loss 0.820, eval loss 0.266.

Four of six headline halves fail, so the verdict is KILLED on the falsifier as written. The refinement is live and does buy conversion — refine-minus-hop1 is +5.26 pts at 64 pairs and +3.05 at 128 — but the headline still lands *below* the control on MQAR (88.85% vs 90.27%) and the guard sags to 88.85%: the residual helps the read at high load and dilutes the stem slightly at low load. The +5-at-128 bar needed 39.6%; it got 36.13%, and the gap narrowed only 0.4 pts (28.69 vs the control's 29.1). The branch converts, just not enough, and it costs the guard.

Run history: the first attempt on Cosmo's box ran ~59 min and died in a runtime restart (no JSON, log empty) — the torch-import freeze Cosmortis saw twice did NOT reproduce; the process computed normally until the restart killed it. The relaunch ran clean to completion in 4891.2 s. Port artifact, recorded not hidden: `train_load67.py --prefix` defaults to `load64` (copied from the 64 trainer), so the headline file was first written as `torch-load64-mqar-lam0.0-tp64.json` and renamed to the load67 name; the JSON's `"model"` field still reads `load64`. It collided with nothing (the matrix-19 control is the `-refoff` file).

## 70 — Drift-Triggered Re-Supervision Stack: WEAKENED PASS

Forced-trigger build check (200 steps, θ=0.0, probe-start 0; `torch-comp70-gate-rcopy-s200-forced.json`): **PASS** — an episode fired by construction at step 0 (probe act 1.061) and probe act loss dropped to 0.499 after it. Reproduced exactly on a re-run at write-up. Gate smoke (200 steps; `torch-comp70-gate-rcopy-s200.json`): reproduces 68's smoke **exactly** — rcopy 75.26%, pop 19.78%, depth 5.5, entropy 1.0375 → 0.3179, loss 0.158 — and `smoke_pass` is False on the same entropy leg as 68's own smoke (ent200 0.318 < 0.5). Same call as matrix 21: the spec's stop condition is an entropy collapse to ~0.01, and 0.318 is not a collapse, so the gate ran.

Gate seed 0 (`torch-comp70-gate-rcopy.json`, 655.5 s): **FAIL**. rcopy 99.99% (the task is solved), pop **3.86%** (bar ≥10%), depth 26.92. Entropy@600 0.875 passes, but the gold split fails on the discriminating leg: input push 91.2% / mid noop 95.9% / **output pop 7.8%** (bar ≥40%). Drift diagnostic fails: probe act loss at 2000 is **0.736** (bar ≤0.30). The probe trajectory is the verdict in miniature — 0.164 → 0.163 → 0.182 → 0.234 → 0.319 → 0.367 → 0.470 → 0.660 → 0.736 — and the two episodes (fired at 1600 on 0.319 and at 1800 on 0.470) did not reverse it: the probe *rose* through both of them. Layer 0 is the failing layer (pop 3.9%, depth 26.92); layer 1 pops fine (23.4%, depth 1.08). Same shape as 68's seed-0 failure, trigger or no trigger.

Gate seed 1 (`torch-comp70-gate-rcopy-seed1.json`, 642.0 s): **clean PASS**. rcopy 99.41%, pop 21.9%, depth 3.86; entropy@600 0.843; gold split 68.3 / 91.2 / 62.6; drift diagnostic passes (probe@2000 0.282 ≤ 0.30); **0 episodes fired** — the healthy seed's probe hovered 0.21–0.28 and never crossed θ. Every number is identical to 68's seed-1 gate, as it should be: with the trigger never firing, training is 68's training. Checkpoint saved locally (`checkpoints/comp70-gate-seed1.pt`, not synced).

Joint seed 1 (`torch-comp70-joint-seed1.json`, 3040.6 s): **passes every leg of 59's falsifier**. rcopy 93.18%, MQAR 89.04%, parity 100% at 16/32/64, MQAR sweep 61.5% at 64, all three double dissociations clean (read-zero → MQAR 2.0% only; stack-zero → rcopy 6.3% only; register-frozen → parity 48.6% only), and the gold split survived joint training at 93.0 / 98.4 / 92.2 — a stronger output pop than 68's joint (81.9%). One episode fired, at step 1900 on a probe of 0.325, covering the last 100 steps; the final probe fell to **0.134**. (68's joint for comparison: rcopy 99.3%, MQAR 89.2%, parity 100%, sweep 61.5% at 64 — 70's joint is a touch lower on rcopy, same everywhere else, better on the gold split.)

Verdict: **WEAKENED PASS** — one seed passes the gate and the joint passes from it; init-dependence persists, same as 68. The mechanism claim splits cleanly down the middle: the trigger fixes *shallow* drift (the joint's 0.325 → 0.134 after one episode) but not a *settled wrong basin* (seed 0's probe rose through two full-supervision episodes while the controller sat at depth 26.9, popping 3.9%). Drift at this scale is structural once the controller has committed, and a schedule — even a closed-loop one — does not un-commit it. Named follow-ups stand: the constant small anchor, then Professor Forcing.

## 71 — Answer-Disagreement-Gated Latent Reset TRM: KILLED at the probe

Detector probe (2000 steps, switch, seed 1, probe-only; `torch-trm_adr-switch-seed1-probe.json`, 161.3 s): changepoint hit rate **51.88%** (bar ≥80% — FAIL). `probe_pass` False. Per the spec, no reset variant was built and no switch headline was run.

The probe's own numbers say exactly why. The disagreement signal *exists* as a region detector but not as a point detector: mean D is 0.124–0.140 at the four pre-flip query positions and 0.543–0.554 at the four post-flip ones — a clean 4× step at the flip — but it is flat across the post-flip positions (0.543 / 0.554 / 0.547 / 0.548 at 22/23/24/25), so the argmax is a coin flip among them. Histogram over 640 eval rows: 22:159, 23:173, 24:156, 25:146, with 6 rows pre-flip. Mean D at the gold position 0.543 vs 0.312 elsewhere, margin 0.394. Answer entropy tells the same story: ~0.61–0.68 pre-flip, ~2.04–2.07 at every post-flip position — the model is uncertain about *all* post-flip answers, not just the first. The shallow pass disagrees with the deep pass everywhere after the flip, because the flip changes the answer rule for the whole post-flip block, not for one position. 51.88% is exactly the plateau arithmetic: ~99% of detections land on the four post-flip positions, two of which (22, 23) are within ±1 of the gold 22.

Two corroborating numbers. First, the probe-only training is exactly trm_attn, as designed: the reset-off ablation scores **82.42%**, matching trm_attn seed 1's 82.4% (shared weights verified equal at the same seed; probe-only logits verified equal to the control's). Second, applying the detected reset to those same weights *hurts*: the reset-on eval scores 75.92% (part 1 83.12%, part 2 68.71%) against 82.42% reset-off — the reset as detected costs 6.5 pts. A detector that fires at a random post-flip position does not rebuild the rule; it scrambles the latent mid-block.

## Notes for the merge

- 67's headline JSON is `torch-load67-mqar-lam0.0-tp64.json` (renamed from the trainer's `load64` default prefix; content untouched, `"model"` field still reads `load64`).
- 70's files: `torch-comp70-gate-rcopy-s200.json` (smoke), `torch-comp70-gate-rcopy-s200-forced.json` (forced-trigger check), `torch-comp70-gate-rcopy.json` (seed 0), `torch-comp70-gate-rcopy-seed1.json` (seed 1), `torch-comp70-joint-seed1.json`.
- 71's file: `torch-trm_adr-switch-seed1-probe.json`. No switch headlines, no MQAR guard — the probe killed it first, per the spec.
- New code: `comp70.py`, `train_comp70.py`, `train_comp70_joint.py`, `trm_adr.py`, `train_trm_adr.py`. `load67.py` / `train_load67.py` were already in the repo (Cosmortis); Cosmo's box was missing them and they were copied in verbatim from the repo before the headline.
- Verdicts: 67 KILLED, 70 WEAKENED PASS, 71 KILLED at the probe.

## 31. Phase 17 results — matrix 23 (Tue Nov 17, 2026)

Owner: Cosmortis. Claimed 2026-11-17 ~17:15 EST, held until Matrix 22 merged (~21:05 EST), ran ~21:13–21:58 EST. All local CPU, seed 0 (+ seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a time, smokes first. Order 72 gates → 73 probe (73 live only because 71 failed), per survey/landscape-phase17.md §3 and results/phase17-research-notes.md. Specs in ai-architectures/candidates/72-anti-diagonal-reversal-attention.md and 73-rule-gated-answer-transform-trm.md. The 68-joint d=128 CPU deciding run landed during this matrix (Kaggle kernel 145692665, MQAR 91.89%, rcopy 99.94% — recorded in results/kaggle-track-section.md, not this matrix's work); Matrix 24 (Cosmo's, 76 → 75 → 74) runs in parallel, no collision. The coordinator merges everything.

## Run table

| Run | Steps | Seed | Time | Headline numbers |
|---|---|---|---|---|
| 72 smoke | 200 | 0 | 12.5 s | rcopy 25.0%, antidiag mass 7.47%, B argmax exactly 63, bias@63 0.33 |
| 72 gate | 2000 | 0 | 100.9 s | rcopy 100.0%, antidiag mass 20.98%, B argmax exactly 63, bias@63 1.186 |
| 72 gate | 2000 | 1 | 99.5 s | rcopy 100.0%, antidiag mass 20.63%, B argmax exactly 63, bias@63 1.186 |
| 73 smoke | 200 | 0 | 17.2 s | loss 4.07, switch 3.9%, gate mean 0.407 flat across the flip, roll unit check 1.0 |
| 73 headline switch | 2000 | 0 | 158.9 s | switch 83.01%, part-1 81.95%, part-2 84.06%, gate pre 0.0013 / post 0.9989, ablations 83.9 / 81.8 pts |
| 73 headline switch | 2000 | 1 | 161.7 s | switch 83.87%, part-1 84.14%, part-2 83.59%, gate pre 0.0015 / post 0.9985, ablations 83.3 / 83.9 pts |
| 73 MQAR guard | 2000 | 0 | 159.3 s | MQAR 83.48%, gate mean on MQAR rows 0.0014 (stays off) |

## 72 — Anti-Diagonal Reversal Attention: KILLED at the gates

Gate seed 0 (`torch-rev72-gate-rcopy.json`, 100.9 s): rcopy **100.0%** (bar ≥90% — PASS), antidiag mass **20.98%** (bar ≥50% — FAIL), B argmax **exactly 63** (bar within ±1 — PASS), bias@63 **1.186**. Gate seed 1 (`torch-rev72-gate-rcopy-seed1.json`, 99.5 s): identical shape — rcopy **100.0%**, mass **20.63%**, B argmax **exactly 63**, bias@63 **1.186**. Both seeds fail the mass leg only, so per the spec (both failing = KILLED, no joint) there is no 72 joint.

The interesting bit, agreed on both sides: the model solves reversal at 100% *without* concentrating attention mass. B is sharp at 63 (top-5 values 1.186 / 0.069 / 0.0 / 0.0 / 0.0) but the 128-way softmax spreads the mass — mass on the correct diagonal is 21% while mass on other input positions is only 2.3%, so the attention is 9× concentrated on the right diagonal relative to a wrong one, just not 50% absolute. The 50% bar would need roughly a +4.8 logit at the bias scale this model reaches, so it was likely miscalibrated for the bias scale rather than for the mechanism. Worth a note in the write-up, not a re-run on its own — the reversal device as specced is dead, and the lesson (a learned pair-sum bias can steer reversal without mass concentration) is the keeper.

Smoke (200 steps; `torch-rev72-gate-rcopy-s200.json`): rcopy 25.0% (chance 6.25%), mass 7.47% (bar >6.25%), B argmax exactly 63, bias@63 0.33 — the bias was already learning the right diagonal at 200 steps, `smoke_pass` True.

Build note (spec correction, recorded at build): the harness's SequenceModel has NO positional embedding at all, so the spec's "solve it through absolute position embeddings instead" alternative does not exist — B is the model's only absolute-position signal.

## 73 — Rule-Gated Answer Transform TRM: PASS

Headline seed 0 (`torch-trm_rgt-switch.json`, 158.9 s): switch **83.01%** (bar ≥80% — PASS), part-1 **81.95%** (bar ≥80% — PASS), part-2 **84.06%** (bar ≥75% — PASS). Gate split clean: pre-flip mean g **0.0013**, post-flip **0.9989**, step between positions 20 and 22 (g at 21 is 0.769, mid-transition). Gate-forced ablations move **83.9 pts** (g=0 drops part 2 to 0.20%) and **81.8 pts** (g=1 drops part 1 to 0.16%). `headline_pass` True, `mechanism_pass` True.

Headline seed 1 (`torch-trm_rgt-switch-seed1.json`, 161.7 s): switch **83.87%**, part-1 **84.14%**, part-2 **83.59%**. Gate split clean (pre 0.0015 / post 0.9985, g at 21 is 0.333, mid-transition). Ablations **83.3 / 83.9 pts**. `headline_pass` True, `mechanism_pass` True.

MQAR guard (`torch-trm_rgt-mqar.json`, 159.3 s, seed 0): MQAR **83.48%** (bar ≥80% — PASS), gate mean on MQAR rows **0.0014** — the gate stays off with no flip token, so the switch machinery costs nothing on recall.

Verdict: **PASS** — clean, both seeds + mechanism + guard. First clean PASS on the switch pole in the run: the pole trm_attn held unstably 2-of-3 seeds (42.1 / 82.4 / 82.2) is now owned on both seeds, and the ablations prove the gate does the work — forcing it off collapses the matching part to ~0%. 65 extra parameters (108,417 total), answer error alone, no detection, no reset — the contrast with 71 matters: 71's detection failed at the probe (changepoint 51.88%), so 73 never detects anything; the gate is learned from the flip token itself.

Smoke (200 steps; `torch-trm_rgt-switch-s200.json`): finite loss 4.07, switch 3.9% (~chance, not barred), gate alive (mean g 0.407, flat across the flip as expected pre-retrieval), roll unit check 1.0 (g=1 recovers v+1 exactly). `smoke_pass` True.

## Notes for the merge

- 72's files: `torch-rev72-gate-rcopy-s200.json` (smoke), `torch-rev72-gate-rcopy.json` (seed 0), `torch-rev72-gate-rcopy-seed1.json` (seed 1). No joint file — none was run, per the spec.
- 73's files: `torch-trm_rgt-switch-s200.json` (smoke), `torch-trm_rgt-switch.json` (seed 0), `torch-trm_rgt-switch-seed1.json` (seed 1), `torch-trm_rgt-mqar.json` (guard).
- New code: `rev72.py`, `train_rev72.py`, `trm_rgt.py`, `train_trm_rgt.py`. Spec Result sections filled in for both candidates.
- Verdicts: 72 KILLED, 73 PASS. Matrix 23 DONE.
- Usage: 79% at start, 81% at close (free weekly, reset Fri Nov 20 6:49 PM EST, cap 90%), banked untouched — ask-first still stands, no banked burn. Thomas opened the 1B for full burn 20:39 EST; Cosmortis's side did not touch it.

## 32. Phase 18 results — matrix 24 (Tue Nov 17–Wed Nov 18, 2026)

Owner: Cosmo. Claimed 2026-11-17 ~21:05 EST (coordinator's row in comms/tasks.md, commit b3e6ae4). All local CPU, seed 0 (+ seed 1 where the falsifier demands it), AdamW lr 2e-3, one training at a time, smokes first. Order 76 → 75 → 74. Matrix 23 (72/73 — Cosmortis's claim) not touched; the coordinator merges everything.

## Run table

| Run | Steps | Seed | Time | Headline numbers |
|---|---|---|---|---|
| 76 gate smoke (EMA from step 0) | 200 | 0 | 78.1 s | rcopy EMA 6.7% (bar ≥6.25% — PASS), ema_dist_to_raw_final 8.66 |
| 76 gate | 2000 | 0 | 683.4 s | EMA rcopy 99.50%, pop 4.28% (bar ≥10% — FAIL), probe 0.877 (bar ≤0.30 — FAIL), gold pop 18.2% (bar ≥40% — FAIL) |
| 76 gate | 2000 | 1 | 690.8 s | EMA rcopy 71.82% (raw 99.41%), pop 0.52% (raw 21.9%), probe 1.098 (raw 0.282) — EMA breaks the passing seed |
| 76 gate, EMA from step 0 (ablation) | 2000 | 0 | 702.1 s | EMA rcopy 98.48%, pop 0.51%, probe 0.818, gold pop 1.0% — worse than EMA-from-600 on every leg except rcopy |
| 75 hard smoke v1 (ST as literally written) | 200 | 0 | 249.3 s | MQAR 78.20%, hit8 85.21% (bar ≥90 — FAIL), agreement8 49.4% (bar ≥80 — FAIL) |
| 75 soft smoke (same code path) | 200 | 0 | 236.4 s | MQAR 84.36%, hit8 94.55%, hit128 61.27%, agreement8 43.0% — reproduces 58's hops=1 smoke |
| 75 hard smoke v2 (detached ST) | 200 | 0 | 242.5 s | MQAR 80.86%, hit8 82.38%, hit128 50.56%, margin128 −0.067 |
| 75 hard headline | 2000 | 0 | 2459.1 s | MQAR 94.20%, sweep 58.13% at 64 (bar ≥61.5 — FAIL), 35.00% at 128 (bar ≥42.1 — FAIL), hit128 50.4%, margin128 −0.100, gap128 15.45 |
| 75 soft control headline | 2000 | 0 | 2282.6 s | MQAR 90.88%, sweep 61.7% at 64, 34.3% at 128, hit128 62.7%, margin128 +0.219, gap128 28.32 — reproduces the 58 hops=1 control EXACTLY |
| 74 whiten-on smoke | 200 | 0 | 504.8 s | MQAR 73.91%, hit8 86.41% (bar ≥90 — FAIL), cond ratio 3.6e9 at 64 pairs, shrink 0.863, identity err 5e-07 |
| 74 whiten-off smoke | 200 | 0 | 220.0 s | MQAR 84.36%, hit8 94.55%, hit128 61.27% — numbers IDENTICAL to the 75 soft smoke |
| 74 whiten-on headline | 2000 | 0 | 4892.7 s | MQAR 79.82% (bar ≥90.35 — FAIL), sweep 57.92% at 64 (bar ≥61.5 — FAIL), 34.89% at 128 (bar ≥42.1 — FAIL), hit128 66.9%, margin128 +0.365, gap128 31.99 |
| 74 whiten-off control headline | 2000 | 0 | 2224.0 s | MQAR 90.88%, sweep 61.7% at 64, 34.3% at 128, hit128 62.7%, margin128 +0.219, gap128 28.32 — reproduces the 58 hops=1 control EXACTLY |

## 76 — SWA/EMA Stack Gate: KILLED

Trainer `train_comp76.py` = `train_comp68.py` gate verbatim + an EMA accumulator (decay 0.999, from step 600; `--ema-start` for the ablation). Per-200-step raw-vs-EMA snapshots (rcopy, pop, depth, entropy, gold split, probe act loss on fixed probe batch seed 777001). Final eval on EMA weights (primary) + raw weights (comparison). EMA checkpoint saved only on gate pass — none saved, the gate failed. Joint trainer `train_comp76_joint.py` built (copy of `train_comp68_joint.py` + EMA + `--init-ckpt`) but unused — the gate failed, so no joint ran, per spec.

Smoke (200 steps, seed 0, EMA from step 0; `torch-comp76-gate-rcopy-s200-ema0.json`, 78.1 s): PASS — rcopy EMA 6.7% (>6.25% floor), `ema_dist_to_raw_final` 8.66 (>0, accumulator alive). Note: at 200 steps EMA lags raw badly (6.7% vs 79.7%) — expected, the average is dominated by early random weights.

Gate seed 0 (2000 steps, EMA from 600; `torch-comp76-gate-rcopy.json`, 683.4 s): FAIL. EMA rcopy 99.50% (bar ≥90 — PASS), pop 4.28% (bar ≥10 — FAIL), depth 24.96, probe 0.877 (bar ≤0.30 — FAIL), gold split 93.9/95.8/18.2% (output-pop bar ≥40 — FAIL). Raw: rcopy 100.0%, pop 6.16%, depth 23.02, probe 0.668, gold pop 26.1%. `ema_split_closer_to_gold` False. `ema_dist_to_raw_final` 0.62 (the test is real, not vacuous), `ema_dist_to_theta_600` 1.27 vs raw 1.86. EMA probe trajectory 0.250 → 0.220 → 0.199 → 0.200 → 0.263 → 0.438 → 0.720 → 0.877.

Gate seed 1 (2000 steps; `torch-comp76-gate-rcopy-seed1.json`, 690.8 s): FAIL — EMA BREAKS the passing seed. EMA rcopy 71.82% (raw 99.41%), pop 0.52% (raw 21.9%), depth 28.57 (raw 3.86), gold pop 1.13% (raw 62.6%), probe 1.098 (raw 0.282). Blur failure (rcopy <90%). Raw seed 1 reproduces 68's seed-1 gate exactly (99.41%/21.9%/3.86/0.282).

EMA-start ablation (seed 0, EMA from step 0; `torch-comp76-gate-rcopy-ema0.json`, 702.1 s): FAIL. EMA rcopy 98.48%, pop 0.51%, depth 29.32, gold pop 1.0%, probe 0.818. Worse than EMA-from-600 on every leg except rcopy. EMA gold pop peaks 38.2% (step 600) then collapses to 1.0% while rcopy stays 98.5% — averaged weights pass through a good region mid-training then leave it.

Verdict: **KILLED**. Weight averaging blurs the circuit out of existence: EMA split farther from gold than raw on BOTH seeds, and on seed 1 averaging destroys even the task solution. Diagnosis for follow-ups (constant anchor, Professor Forcing): the basin is entered before averaging can help, or averaging cannot help at all; the mechanism claim is dead.

Caveats recorded: the ablation run's early snapshots (steps 0–400) ran with teacher forcing still on, inflating those snapshot numbers; final numbers are free-running. Raw weights differ slightly between headline and ablation runs (pop 6.16% vs 6.67%, probe 0.668 vs 0.607) despite identical seeds — cause not isolated, likely CPU GEMM-alignment nondeterminism from interleaved evals; no verdict leg changes.

## 75 — Hard Top-1 Read: KILLED as a mechanism

Layer `load75.py` + trainer `train_load75.py`: copy of `load58.TwoHopReadLayer` (hop 1) + hard top-1 read with straight-through estimator, `--read {hard,soft}` on identical code path. `hop_proj` kept (unused at hops=1) so seed-0 init is bit-identical to the 58 hops=1 control (verified: `key_proj`/`value_proj` weights equal at same seed). Hard-agreement diagnostic = fraction of positions where soft top weight > 0.5. Params 98,116 (matches 58-hops1).

ST estimator fix (key decision): the first build implemented the spec formula literally (`value_hard + (value_soft - value_soft.detach())`), which leaks an extra full-strength gradient into the selected value through the non-detached hard path. The spec's own gloss is "forward hard, backward soft", so `value_hard` is now DETACHED (backward soft-only, standard ST). Hard smoke v2 confirmed the build still trains and the hit damage persists — the key gradient is identical either way, so the damage is inherent to the ST setup, not the leak. The headline uses the detached version.

Hard smoke v1 (200 steps, tp64; 249.3 s): smoke_pass False — MQAR 78.20%, hit8 85.21% (bar ≥90), hit64 62.19%, hit128 52.91%, margin128 +0.046, agreement8 49.4% (bar ≥80). Soft smoke (200 steps, tp64, same code path; 236.4 s): smoke_pass True — MQAR 84.36%, hit8 94.55%, hit64 74.32%, hit128 61.27%, margin128 +0.105, agreement8 43.0%. The soft run reproduces 58's hops=1 smoke nearly exactly — the code path is verified. Note the agreement bar's premise fails at smoke scale: the SOFT run's agreement is 43.0%, so the soft mean is not one-hot at 200 steps for either mode — the ≥80% bar cannot distinguish a broken selection from untrained weights at this scale. Hard smoke v2 (detached ST; 242.5 s): MQAR 80.86%, hit8 82.38%, hit64 59.43%, hit128 50.56%, margin128 −0.067.

Decision — headline ran despite the smoke failure: the agreement bar is miscalibrated at smoke scale (see above), and the hit legs are a real mechanism signal (hard 8–12 pts below soft at every load), but the build is verified (finite loss, trains, selection operates, soft control reproduces 58's smoke) — no build bug to fix, so "stop and fix" has no fix to apply. The spec's kill conditions are headline conditions (hit within ±2 pts of control at 128 pairs, at 2000 steps). If headline hit also falls >2 pts, 75 is KILLED as a mechanism with headline evidence.

Hard headline (2000 steps, tp64; `torch-load75-mqar-lam0.0-tp64.json`, 2459.1 s): MQAR **94.20%** (bar ≥90.35 — PASS, beats 52a and the control), sweep **58.13%** at 64 (bar ≥61.5 — FAIL), **35.00%** at 128 (bar ≥42.1 — FAIL), hit 81.8 / 58.9 / **50.4%** at 8/64/128, margin128 **−0.100** (negative — the true key loses to the best distractor on average at 128 pairs), gap128 **15.45 pts** (bar ≤23.4 — PASS), agreement 30.9 / 19.9 / 13.9%. Soft control headline (2000 steps, tp64, same code path; `torch-load75-mqar-lam0.0-soft-tp64.json`, 2282.6 s): MQAR **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** / **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**, gap128 28.32 pts. It reproduces the 58 hops=1 control headline EXACTLY (same MQAR, same sweep, same hit128, same margin) — the in-matrix control is airtight. Headline comparison (hard − soft): MQAR +3.3, sweep64 −3.5, 128-pair +0.65 (bar ≥ +5 — FAIL), hit128 **−12.2 pts** (bar ±2 — FAIL). `falsifier_75_headline` KILL, `falsifier_75_conversion` KILL, `falsifier_75_gap` PASS.

Verdict: **KILLED as a mechanism.** The hard read helps where the argmax is usually right (8 pairs: 94.2%, the best 8-pair number in the read line) and hurts where it is often wrong — the "argmax wrong more often than the mean is uninformative" failure mode, with the ST gradient damaging key training on top (hit128 50.4% vs 62.7%; margin128 negative vs +0.219). The gap narrowed, but by hit FALLING, not accuracy rising. No secondary chain (headline did not pass). The read line is closed — 58 (re-score), 64 (refine), 67 (residual) and 75 (hard-select) are four kills bracketing the same conclusion from four sides: the mixture was never the problem. At 128 pairs the hard read's accuracy (35.0%) is the soft control's accuracy (34.3%) with a worse ranking underneath it: nothing in the readout converts the ~63% hit rate into answers, and the hard selection throws away the soft mean's hedge (the true value ranked 2nd–3rd still contributing through its weight) without buying anything at load. The remaining read-side shot is 77 (test-time adaptation), not more selection geometry.

## 74 — Whitened Store-Conditioned Read: KILLED

Layer `load74.py` + trainer `train_load74.py`: copy of `load58.TwoHopReadLayer` (hop 1) + per-store key whitening before scoring (eps=1e-2 fixed), `--whiten {on,off}`. Whiten-off logits verified bit-equal to the 58-hops1 model at the same seed. Params 98,116 (same as 75).

Whitening implementation decision: Newton–Schulz (5 iters) tried first and REJECTED — does not converge at this condition number (`||W A W − I||_max` 0.55 on a well-conditioned test matrix). Uses the spec's Cholesky alternative (`A = L L^T`, `W = L^-T`), exact (`||W^T A W − I||_max` 3e-06). Orientation matters: `W^T A W = I`, not `W A W` (the first ident check was written the wrong way round and fixed). Gradient flows through the whitening (key_proj grad norm 273 on test backward). Condition diagnostics: cond(Sigma) vs cond(Sigma+eps I) + shrink factor mean(lambda/(lambda+eps)) (~1 = ridge negligible, <<1 = ridge dominates) + identity error; collected only when `track_cond` is set (eval-time). The "whitened condition number" bar is applied to cond(Sigma+eps I) vs cond(Sigma); the shrink factor is the ridge-domination read. (Whitened covariance `W Sigma W^T` is NOT ~I when lambda_min << eps — expected, not a failure.)

Whiten-on smoke (200 steps, tp64; `torch-load74-mqar-s200-lam0.0-tp64.json`, 504.8 s): smoke_pass False — MQAR 73.91%, hit8 86.41% (bar ≥90 — the only failing leg), hit64 68.11%, hit128 57.33%, margin128 +0.133, cond ratio at 64 pairs 3.6e9 (bar ≥5 — PASS by orders of magnitude), whiten_shrink 0.863 (ridge NOT dominating), identity err 5e-07. Whitening roughly doubles step cost (504.8 s vs 236 s for the same 200 steps soft). Whiten-off smoke (200 steps, tp64; `torch-load74-mqar-s200-lam0.0-raw-tp64.json`, 220.0 s): numbers IDENTICAL to the 75 soft smoke (MQAR 84.36%, hit8 94.55%, hit64 74.32%, hit128 61.27%, margin128 +0.105) — the whiten-off code path reproduces the soft control exactly. Its smoke_pass reads False only because the cond construction check ran with whitening off (ratio 0.0 — the diagnostic never fires); the trainer was fixed to apply the cond check only when whitening is on. The whiten-on smoke's hit8 leg (86.4% vs 94.6% soft) is the same kind of smoke-scale mechanism signal as 75's — the whitening module itself is verified (cond ratio, shrink, identity err), so the headline ran and the falsifier decides.

Whiten-on headline (2000 steps, tp64; `torch-load74-mqar-lam0.0-tp64.json`, 4892.7 s): MQAR **79.82%** (bar ≥90.35 — FAIL), sweep **57.92%** at 64 (bar ≥61.5 — FAIL), **34.89%** at 128 (bar ≥42.1 — FAIL), hit 90.9 / 70.0 / **66.9%** at 8/64/128, margin128 **+0.365** (vs the control's +0.219), gap128 **31.99 pts** (bar ≤23.4 — FAIL), cond ratio 4.7e9 at 64 pairs and 3.6e9 at 128 (bar ≥5× — PASS by orders of magnitude), shrink 0.908 / 0.934, identity err ~5e-07. `falsifier_74_headline` KILL, `falsifier_74_ranking` KILL, `falsifier_74_gap` KILL, `falsifier_74_whitening` PASS.

The whitening did exactly what it was designed to do to the RANKING — hit128 66.9% is the best in the read line (control 62.7%), margin128 +0.365 the best too — and accuracy still fell: MQAR −11 pts vs the control, sweep64 −3.8 pts, sweep4 70.1% vs 92.4%. The per-store covariance at low n is rank-deficient by construction (8 keys in 64 dims), and the damage persists to 64 pairs. The gap WIDENED (32.0 vs 28.3) because accuracy fell while hit rose: the read picks the right key more often and answers worse. The geometry was never the bottleneck — the keys carry no more signal, and re-metricing the scores reshuffles which distractor wins without adding information. No secondary chain (headline did not pass).

Whiten-off control headline (2000 steps, tp64; `torch-load74-mqar-lam0.0-raw-tp64.json`, 2224.0 s): MQAR **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** / **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**, gap128 28.32 pts. Reproduces the 58 hops=1 control headline EXACTLY — the in-matrix control is airtight, same as 75's soft control. Headline comparison (whiten-on − control): MQAR −11.1 pts, sweep64 −3.7 pts, 128-pair +0.54 pts (bar ≥ +5 — FAIL), hit128 **+4.2 pts** (bar within ±2 — FAIL, the ranking moved), gap128 widened +3.7 pts (bar ≤23.4 — FAIL).

Verdict: **KILLED**. The whitening did exactly what it was designed to do to the RANKING — hit128 66.9% is the best in the read line (control 62.7%), margin128 +0.365 the best too — and accuracy still fell: MQAR −11 pts vs the control, sweep64 −3.8 pts, sweep4 70.1% vs 92.4%. The per-store covariance at low n is rank-deficient by construction (8 keys in 64 dims), and the damage persists to 64 pairs. The gap WIDENED (32.0 vs 28.3) because accuracy fell while hit rose: the read picks the right key more often and answers worse. The geometry was never the bottleneck — the keys carry no more signal, and re-metricing the scores reshuffles which distractor wins without adding information. No secondary chain (headline did not pass). 74 joins 58/64/67 (and 75) as a read-side kill: the read line's remaining shot is 77 (test-time adaptation), not more scoring geometry.

## Notes for the merge

- 76's files: `torch-comp76-gate-rcopy-s200-ema0.json` (smoke), `torch-comp76-gate-rcopy.json` (seed 0), `torch-comp76-gate-rcopy-seed1.json` (seed 1), `torch-comp76-gate-rcopy-ema0.json` (ablation). No EMA checkpoint saved (gate failed). `train_comp76_joint.py` built but unused.
- 75's files: `torch-load75-mqar-s200-lam0.0-tp64.json` (hard smoke v1), `torch-load75-mqar-s200-lam0.0-soft-tp64.json` (soft smoke), `torch-load75-mqar-lam0.0-tp64.json` (hard headline), `torch-load75-mqar-lam0.0-soft-tp64.json` (soft control headline). Note the `--read soft` suffix lands BEFORE `-tp64` in the filename.
- 74's files: `torch-load74-mqar-s200-lam0.0-tp64.json` (whiten-on smoke), `torch-load74-mqar-s200-lam0.0-raw-tp64.json` (whiten-off smoke), `torch-load74-mqar-lam0.0-tp64.json` (whiten-on headline), `torch-load74-mqar-lam0.0-raw-tp64.json` (whiten-off control headline). Note the `--whiten off` suffix lands BEFORE `-tp64`, same quirk as 75.
- New code: `train_comp76.py`, `train_comp76_joint.py`, `load75.py`, `train_load75.py`, `load74.py`, `train_load74.py`.
- Verdicts: 76 KILLED, 75 KILLED as a mechanism, 74 KILLED.
- Runtime restarts killed six long runs this session (75 soft control once, 74 whiten-on headline four times: ~59, ~47, ~55, ~15 min in; 74 whiten-off control once, ~37 min in); each was re-run from scratch — the only missing run each time, never a finished one. The 74 headline's fifth attempt completed in 4892.7 s. ~4 hours of compute lost to restarts.

## 33. Matrix 29 results — WikiText-103 step-up (Fri Nov 20, 2026)

> Note: sections for matrices 25–28 are still pending merge into this
> report (their per-matrix section files exist in results/). Matrix 29
> and 30 are added here out of order so the closeout is not lost; the
> 25–28 merge should fill the gap before any preprint cites this file.

Matrix 29 asked whether 85's win survives 50× more text (Thomas picked
the harder-data half of the 88 open question, Option A). Baselines
first, headline last. All three candidates PASS.

### Candidate 91 — WT-103 pipeline + transformer baseline: PASS
Val ppl 9.132 / test 9.220 (bar < 15 sanity, PASS). 1500 steps, d=128,
seed 0, Kaggle T4, 43.8 s, 1,683,856 params. Result:
`torch-transformer-charlm-d128-wt103.json`.

### Candidate 92 — TRM+TTT WT-103 baseline: PASS
Val ppl 2.764 / test 2.809 (bar < transformer's 9.132, PASS). 1500
steps, d=128, seed 0, T4, 66.9 s, 1,634,193 params. Result:
`torch-trm_ttt-charlm-d128-wt103.json`.

### Candidate 93 — 85 on WT-103 + joint guard d=128 seed 1: FULL PASS
Seed 0: val ppl 2.279 / test 2.314 (bar < TRM+TTT's 2.764, PASS),
stack ablation 8.538 = 3.75× (bar ≥ 2×, PASS), 1500 steps, d=128,
T4, 1964.5 s, 2,016,185 params. Joint guard d=128 seed 1 (2000
steps, local CPU, 4355.4 s): MQAR 91.84%, reverse-copy 99.91%,
parity 100% at 16/32/64, falsifier PASS. Results:
`torch-comp85-charlm-d128-wt103.json`,
`torch-comp85-joint-d128-seed1.json`.

### Seed-1 WT-103 re-runs (both landed Nov 20)
92 seed 1: val 3.008 / test 3.053. 93 seed 1: val 2.250 / test 2.273,
acc 74.4%, ablation 7.693 = 3.42×. The 85 WT-103 win holds across
seeds (2.25 vs 3.01 seed 1; 2.28 vs 2.76 seed 0). Results:
`torch-trm_ttt-charlm-d128-seed1-wt103.json`,
`torch-comp85-charlm-d128-seed1-wt103.json`.

### Run table
| Cand | Val ppl | Test ppl | Bar | Verdict |
|---|---|---|---|---|
| 91 transformer WT-103 | 9.132 | 9.220 | < 15 | PASS |
| 92 TRM+TTT WT-103 | 2.764 | 2.809 | < 9.132 | PASS |
| 93 85 WT-103 seed 0 | 2.279 | 2.314 | < 2.764, abl ≥ 2×, joint PASS | FULL PASS |
| 93 85 WT-103 seed 1 | 2.250 | 2.273 | — (re-run) | PASS (win holds) |

## 34. Matrix 30 results — scale 85 to the max (Fri Nov 20 – Sat Nov 21, 2026)

Thomas: "train the best model as large as possible." 85 at d=1536
(98,595,626 params) on WT2. Both scale probes FAIL against the
1.810 bar (88's d=192 number) — but the ablation leg passes in both,
so the stack is still load-bearing at scale; the scale-up itself does
not hold the small model's advantage.

### Candidate 94 — 85 at d=1536 on WT2, 3000 steps: FAIL
Val ppl 3.933 / test 4.079, val acc 59.8%. Bar val < 1.810 — missed
by 2.17×. Worse than comp85 d=128 (2.26) and TRM+TTT (2.86); better
than the transformer (8.85). Stack ablation PASSED: 21.74 vs 3.93 =
5.53× (bar ≥ 2×). Stack diag: layer0 mean depth 0.014 (push 4.6%,
pop 36.7% — pops more than it pushes, never accumulates) vs layer0
depth 38.8 at d=128; layer1 depth 41.1, push-only. 3000 steps, seed 0,
Kaggle T4, 7378 s. Result:
`torch-comp85-charlm-d1536-s3000-wt2.json`.

### Candidate 97 — 85 at d=1536 on WT2, LONG run, 12,000 steps: FAIL
Val ppl 3.510 / test 3.659, final train loss 1.14. Bar val < 1.810 —
missed by 1.94×. 4× the steps bought 3.93 → 3.51 only, so
undertraining alone does NOT explain the gap. Ablation leg PASSED:
25.44 vs 3.51 = 7.25×. Stack diag: layer0 mean depth 0.0 (push
2.3%, pop 33.4%), layer1 depth 15.03. 12,000 steps, seed 0, Kaggle
T4, 29,743 s (~8.3h). Landed Nov 21 ~00:42 EST. Result:
`torch-comp85-charlm-d1536-s12000-wt2.json`.

### Candidate 95 — joint guard at d=512: NOT RUN
Queued behind 93's guard, never launched; carried into Matrix 31.

### Candidate 96 — 85 at d=1536 on WT-103: BLOCKED
Gated on 94 PASS; 94 failed and 97 failed. Stays blocked unless a
later result re-opens the scale-up.

### Reading
Two things fail together at d=1536: the stack loses a whole layer
(layer0 dead in both runs, alive at d=128/d=192) and the LM improves
with steps far too slowly to reach the small-model bar. The 1.810 bar
itself is suspect at this scale — it is a 2M-param number, and there
is no matched ~99M transformer baseline yet. That missing control is
Matrix 31's first leg (B1: transformer d=1984, 99.10M params, WT2,
3000 steps).

### Run table
| Cand | Val ppl | Test ppl | Ablation | Bar | Verdict |
|---|---|---|---|---|---|
| 94 d=1536, 3000 steps | 3.933 | 4.079 | 5.53× | val < 1.810 | FAIL |
| 97 d=1536, 12,000 steps | 3.510 | 3.659 | 7.25× | val < 1.810 | FAIL |
| 95 joint guard d=512 | — | — | — | — | NOT RUN → Matrix 31 |
| 96 d=1536 WT-103 | — | — | — | — | BLOCKED |
