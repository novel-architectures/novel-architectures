# Findings — Novel AI Architectures

## Current state — December 31, 2026 (supersedes headline below)

- Champion 419 stands: 2.9416 validation perplexity / 2.8964 ship-raw, at about 3.44 MB stored size. It broke under 3.0 on December 25, 2026.
- Fresh-stack separation confirmed at 48k (610 mean +0.03656, bf16 clean).
- 616 horizon recipe: strong numbers, but PARK because the fresh-match fairness gate failed; no promotion.
- 620 pruning, 622 sliding-window hybrid, and 623 mHC were killed by their pre-registered bands.
- The DeltaNet core is published in this repository (`model.py`).
- No breakthrough or paradigm claim is made. The findings below are kept as history.

*Last updated: December 9, 2026. This document summarizes what the run has found so far, in plain English, with the numbers as measured. It is updated as new results land. The headline goal has not been met yet, and this document says so plainly: there is no pass and no breakthrough here.*

*Repo note: this repository was renamed on December 9, 2026 (formerly `Diddy-bluds-inc`). Old links redirect.*

## 1. The goal

Find a novel AI architecture that beats the transformer, and make AI cheaper to run. The work is hypothesis-driven: one or two candidates at a time, each tested against a pre-registered verdict rule, so a result is decided by criteria written before the run, not by how the numbers feel afterward. Negative results are published with the same care as positive ones.

## 2. The headline result so far

On November 26, 2026, we ran a pre-registered comparison, and the honest result is a **failure to pass**:

- In a matched 3,000-step comparison, our hybrid model reached **3.3540 validation perplexity**, versus **3.4307** for a matched ternary-transformer baseline. That is a lead of about **+0.077** in the hybrid's favor, so it did win the head-to-head.
- However, the pre-registered rule required a lead of at least **0.20** to declare a pass. The measured lead of about 0.077 falls short of that bar, so the result is **not a pass**. (Perplexity measures how surprised a model is by held-out text; lower is better. A lead means the hybrid's perplexity was lower.)
- The same protocol measures on the WikiText-2 test set at **3.3754 test perplexity**, on a model stored in about **3.44 MB**. Both figures are from this same evaluation run.

So: the hybrid is better than the matched baseline by a modest margin, but not by enough to claim the goal. There is no breakthrough here, and the work continues.

**Update, December 9, 2026:** with an improved recipe (iterated born-again distillation, where each generation is a fresh student trained by the previous champion), the model has since reached **3.0212 validation perplexity** at the same ~3.44 MB stored size — close to, but not yet under, 3.0. This uses a different recipe from the November run, so it is reported as progress on the same protocol, not as a retroactive pass of the November rule.

## 3. The current best design

The current best model is a hybrid built from:

- **Gated DeltaNet** sequence mixers as the core recurrent component (the main engine that carries information along the sequence).
- **Full attention in some layers** (the model keeps conventional attention where it helps most, rather than removing it everywhere).
- **Ternary weights** (weights stored at roughly 1.58 bits each, so the model is small to store and cheap to move around).
- **A tied-embedding head** (the input and output vocabularies share one matrix, saving parameters).

Earlier work that fed into this design includes:

- **Born-again distillation** (a model trained by a teacher of its own kind), which helped on the way to the current recipe.
- **A state-space variant** of the design, explored before the current hybrid settled.
- **Recurrent depth** (reusing layers repeatedly), also explored as a way to add depth cheaply.

## 4. What we killed, and why

These ideas were tested and rejected under the same discipline. Publishing the dead ends is part of the point.

- **Memory grafting** — attaching extra memory to the model did not pay off under its test, so it was killed.
- **A pure gated-DeltaNet model with no attention at all** — removing attention entirely made things worse; the hybrid keeps attention in some layers for a reason.
- **Two-bit (INT2) quantization** — quantizing weights to two bits was tested and did not survive as the chosen scheme; ternary weights won out.
- **Recurrent depth** — reusing layers repeatedly did not deliver under its verdict rule and was killed as a direction.
- **A ternary state-space model (SSM)** — the state-space variant with ternary weights was tested and killed.
- **The ternary transformer itself** — as a candidate architecture, the plain ternary transformer was beaten by the hybrid in the matched comparison and is not the path forward.
- **An overfit-to-zero test** — a sanity check that the model can overfit a tiny set; used as a diagnostic, not as a result.
- **The born-again "gen-2" student** — a second-generation born-again student was tested and killed under its rule.

## 5. Method and honesty

- **Pre-registered verdict rules.** Before a comparison runs, we write down what counts as a pass, a fail, or a kill, including the exact threshold. Results are judged against that rule, not reinterpreted afterward. The November result above is reported as "not a pass" precisely because the rule said so.
- **Matched baselines.** Head-to-head comparisons use matched budgets (same step count, same protocol) so a win means something.
- **Negative results are published.** Section 4 exists on purpose. A result that kills an idea is still a result.
- **No breakthrough claims.** Nothing here has met its own bar yet, and this document will not pretend otherwise. If and when a rule is passed, the numbers and the rule will be shown together.

## 6. What's next

- Push the born-again recipe from 3.0212 toward and under 3.0 validation perplexity at the same stored size.
- Run the longer-horizon (48,000-step) matched comparisons the 3,000-step decider only approximates.
- Publish the core architecture code here once it is cleaned up, so the design in section 3 can be inspected directly.

## 7. Status

The goal has **not** been met. The hybrid leads the matched ternary-transformer baseline by about +0.077 perplexity at 3,000 steps, short of the pre-registered 0.20 pass bar. With the improved recipe the model stands at 3.0212 validation perplexity in about 3.44 MB as of December 9, 2026. Work continues under the same rules.

## 8. The champion recipe, in the open (December 25, 2026)

**Under 3.0.** As of December 25, 2026, the champion stands at **2.9416 validation perplexity** (tail-averaged), **2.8964 ship-raw**, at about **3.44 MB** stored size, character-level WikiText-2 protocol. The 3.0 line was crossed on December 25. No pass rule is retroactively declared; this is progress on the same protocol, reported plainly.

The recipe that got there, published here in full:

- **Iterated born-again distillation.** Each generation is a fresh student of the same shape, taught by the previous champion. Gains compound across generations; when they flatten, the line is done.
- **Gated DeltaNet core with full attention in some layers**, ternary weights, tied-embedding head — the design in section 3, unchanged in shape.
- **Tail averaging** of late checkpoints for the reported number; the ship-raw (unaveraged) number is reported alongside it, always.
- **Pre-registered kill bands** for every experiment, matched-budget controls for every claim, negative results published (section 4).

What we are *not* claiming: a breakthrough, a paradigm shift, or parity with large models. This is a small model, honestly measured, getting better on a fixed protocol. The long-term target of ~2.0 perplexity at this size has not been met and may sit below this protocol's entropy floor.
