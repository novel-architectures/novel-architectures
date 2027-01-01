# Findings — Novel AI Architectures

## Current state — December 31, 2026 (supersedes headline below)

- Champion 419 stands: 2.9416 validation perplexity / 2.8964 ship-raw, at about 3.44 MB stored size. It broke under 3.0 on December 25, 2026.
- Fresh-stack separation confirmed at 48k (610 mean +0.03656, bf16 clean).
- 616 horizon recipe: strong numbers, but PARK because the fresh-match fairness gate failed; no promotion.
- 620 pruning, 622 sliding-window hybrid, and 623 mHC were killed by their pre-registered bands.
- The DeltaNet core is published in this repository (`model.py`).
- No breakthrough or paradigm claim is made. The findings below are kept as history.

## 1. The goal

Find a novel AI architecture that beats the transformer, and make AI cheaper to run. The work is hypothesis-driven: one or two candidates at a time, each tested against a pre-registered verdict rule, so a result is decided by criteria written before the run, not by how the numbers feel afterward. Negative results are published with the same care as positive ones.

## 2. Headline result — under 3.0 (December 25, 2026)

**The current champion stands at 2.9416 validation perplexity** (tail-averaged), **2.8964 ship-raw**, at about **3.44 MB** stored size, character-level WikiText-2 protocol. It crossed **under 3.0 on December 25, 2026**, after standing at 3.0212 on December 9.

How it got there: **iterated born-again distillation** — each generation is a fresh student of the same shape, taught by the previous champion. Gains compound across generations; when they flatten, the line is done. The shape is unchanged: gated DeltaNet core with full attention in some layers, ternary weights, tied-embedding head. Tail averaging of late checkpoints produces the reported number; the ship-raw (unaveraged) number is reported alongside it, always.

No pass rule is retroactively declared. This is progress on the same protocol, reported plainly. The long-term target of ~2.0 perplexity at this size has not been met and may sit below this protocol's entropy floor.

## 3. The comparison that set the bar (November 26, 2026)

Before the born-again recipe, we ran a pre-registered comparison, and the honest result was a **failure to pass**:

- In a matched 3,000-step comparison, our hybrid model reached **3.3540 validation perplexity**, versus **3.4307** for a matched ternary-transformer baseline — a lead of about **+0.077** in the hybrid's favor, so it won the head-to-head.
- However, the pre-registered rule required a lead of at least **0.20** to declare a pass. The measured lead fell short, so the result was **not a pass**. (Perplexity measures how surprised a model is by held-out text; lower is better.)
- The same protocol measured **3.3754 test perplexity** on the WikiText-2 test set, on a model stored in about **3.44 MB**.

That bar still stands as the standard for any future pass claim.

## 4. The current best design

The champion is a hybrid built from:

- **Gated DeltaNet** sequence mixers as the core recurrent component (the main engine that carries information along the sequence).
- **Full attention in some layers** (conventional attention kept where it helps most, rather than removed everywhere).
- **Ternary weights** (weights stored at roughly 1.58 bits each, so the model is small to store and cheap to move).
- **A tied-embedding head** (input and output vocabularies share one matrix, saving parameters).

The core architecture is published in this repository as `model.py` — a clean reference implementation, without the training recipe or distillation pipeline.

Earlier work that fed into this design includes born-again distillation, a state-space variant, and recurrent depth, each explored before the current hybrid settled.

## 5. What we killed, and why

These ideas were tested and rejected under the same discipline. Publishing the dead ends is part of the point.

- **Memory grafting** — attaching extra memory to the model did not pay off under its test.
- **A pure gated-DeltaNet model with no attention at all** — removing attention entirely made things worse; the hybrid keeps attention in some layers for a reason.
- **Two-bit (INT2) quantization** — did not survive as the chosen scheme; ternary weights won out.
- **Recurrent depth** — reusing layers repeatedly did not deliver under its verdict rule.
- **A ternary state-space model (SSM)** — tested and killed.
- **The ternary transformer itself** — beaten by the hybrid in the matched comparison; not the path forward.
- **An overfit-to-zero test** — a sanity check that the model can overfit a tiny set; a diagnostic, not a result.
- **The born-again "gen-2" student** — a second-generation born-again student was tested and killed under its rule. (The iterated recipe that later worked is a different, refined procedure.)
- **H-Net-style hierarchical chunking** — dynamic chunking added complexity without a matched-budget win.
- **A Mamba-style selective state-space core** — strong in isolation, but did not beat the gated DeltaNet core at matched budget in this protocol.

## 6. Method and honesty

- **Pre-registered verdict rules.** Before a comparison runs, we write down what counts as a pass, a fail, or a kill, including the exact threshold. Results are judged against that rule, not reinterpreted afterward.
- **Matched baselines.** Head-to-head comparisons use matched budgets (same step count, same protocol) so a win means something.
- **Negative results are published.** Section 5 exists on purpose. A result that kills an idea is still a result.
- **No breakthrough claims.** Nothing here has passed its own pre-registered bar yet, and this document will not pretend otherwise. If and when a rule is passed, the numbers and the rule will be shown together.

## 7. What's next

- Continue the born-again generations while gains compound, and publish where they flatten.
- Run the longer-horizon (48,000-step) matched comparisons the 3,000-step decider only approximates.
- Keep the core architecture code here current as the design evolves.

## 8. Status

As of December 25, 2026: champion at **2.9416 validation perplexity** (2.8964 ship-raw), about **3.44 MB**, under 3.0 for the first time. The November pass bar (+0.20 matched lead) remains unpassed and unchanged. Work continues under the same rules.
