# Gemini review of the preprint draft — 2026-11-20 ~22:40 EST

Reviewer: Gemini 3.6 Flash (custom.gemini connector), prompted as a blunt independent reviewer.
Draft reviewed: `~/workspace/goals/pre-reset-novel-ai-architecture-burn/files/preprint-draft/stack-ttt-trm-preprint-draft.md`

## Cosmo's notes on the review — read this first

Two of Gemini's hits are misunderstandings, but both point at real presentation gaps in the draft:

1. **"Perplexity 2.26 is mathematically impossible" — WRONG, but the draft is at fault.** Our models are CHARACTER-level LMs (WT2 vocab 1153 chars, WT-103 5008 chars). Char-level ppl of ~2.3 is normal. The draft does not state character-level tokenization prominently enough, so a reviewer will trip on exactly this. Fix: say "character-level perplexity" everywhere a number appears, with vocab sizes.
2. **"Ablation 3.7x contradicts Table 5.2 (2.26 → 2.86 = 1.26x)" — WRONG comparison, but again the draft is unclear.** The 3.7x is a WITHIN-model stack kill (85 with its stack zeroed). 2.86 is TRM+TTT, a different model with no stack by design. The draft must make that distinction explicit, or a human reviewer will make the same mistake.

The rest is legit and mostly already on the open-checks list, except the missing math formalism for the hard stack and the TTT loop — that's new and important: the draft never explains how discrete push/pop is trained by gradient descent (STE? REINFORCE? hard thresholding?) or the TTT inner-loop loss/lr/steps. That has to be written before submission.

Full review below, unedited.

---
Here is a blunt, unsparing review of the draft.

---

### 1. Numbers That Look Wrong, Inconsistent, or Unsupported

* **Absurdly Low WikiText Perplexities Without Context (Abstract & Section 5.2, Table 5.2)**
  * *Quote:* `WikiText-2 (perplexity 2.26 vs 8.85) and on WikiText-103 (2.28 vs 9.13)`
  * *Issue:* Standard word-level WikiText-2 perplexity for state-of-the-art 2M parameter models is typically in the 50–100+ range; subword/BPE models typically land between 15–40. A perplexity of **2.26** is mathematically impossible for standard word-level language modeling unless you are using a tiny custom vocabulary, character-level tokenization, or byte-level evaluation without converting bits-per-byte (BPB) to perplexity. Without disclosing vocabulary size, tokenization scheme, and context window, these perplexity numbers are uninterpretable and look like an evaluation bug or severe data leakage during TTT.

* **Inconsistent Ablation Numbers (Abstract vs. Section 5.2 vs. Table 5.2)**
  * *Quote 1 (Abstract):* `removing it makes perplexity jump 3-6x.`
  * *Quote 2 (Section 5.2):* `in Candidate 85 it jumps 3.7x`
  * *Quote 3 (Table 5.2):* Table 5.2 reports Candidate 85 PPL is `2.26` and TRM+TTT (no stack) is `2.86`. 
  * *Issue:* A jump from 2.26 to 2.86 is a **1.26x** increase (a 26% increase), not 3.7x or "3-6x". If removing the stack makes PPL jump 3.7x, the non-stack perplexity would be **8.36**, which directly contradicts the reported `2.86` in Table 5.2.

* **Missing / Non-Quantitative Table Entries (Section 5.1, Table 5.1 & Section 5.3, Table 5.3)**
  * *Quote (Table 5.1):* `Transformer | ~46.7% | — | fails`
  * *Quote (Table 5.3):* `Candidate 85 (Candidate 93) | 2.28 | —`
  * *Issue:* Entering `—` and `fails` in formal tables is unacceptable. Provide the exact accuracy/pass-rate percentage for reverse-copy and parity for the Transformer, and provide the exact test set perplexity for Candidate 93.

* **Acknowledged Unresolved Data Discrepancy (Open Checks #2)**
  * *Quote:* `WikiText-2 number for Candidate 85: 2.26 vs 2.35. The Matrix 27 record says 2.26; the breakdown doc written November 20 says 2.35.`
  * *Issue:* The authors admit in the internal notes that they do not know which WikiText-2 number is correct or whether they are mixing validation and test splits.

---

### 2. Overclaims

* **Premature Hand-Waving of 99M Scale Failure (Abstract & Section 6)**
  * *Quote (Abstract):* `diagnose as undertraining rather than a scaling failure; a 12,000-step run (Candidate 97) is in progress and will settle that question`
  * *Quote (Section 6):* `We do not read that as proof the idea fails to scale... undertraining rather than a scaling failure`
  * *Issue:* Candidate 94 achieved a PPL of 3.93—significantly worse than the 2M model's 1.81. Claiming this is "undertraining rather than a scaling failure" before the follow-up experiment (Candidate 97) has even finished is pure speculation. Furthermore, Section 6 admits that `One of the two stack layers went dead at this size`. A dead stack layer is a structural architectural breakdown, not just an issue of insufficient training steps.

* **Novelty Claim Without Literature Verification (Abstract & Section 1)**
  * *Quote (Section 1):* `We combine three ideas that have not been put together before: a hard, discrete stack memory, test-time training (TTT), and a TRM-style recurrent backbone...`
  * *Issue:* Novelty cannot be claimed by simply taking three existing mechanisms and asserting nobody has chained them together, particularly when the draft contains meta-notes indicating the prior-art check is incomplete (see Open Checks #7: `Re-run the prior-art check right before submitting`).

---

### 3. Missing Citations and Prior Work

* **Placeholder Citations Throughout (References Section)**
  * *Quote:* `[Verify full citation before submission.]` appended to Yogatama, Arora, StackTrans, Sun, and TRM.
  * *Issue:* The manuscript relies on incomplete placeholder citations in the main text and bibliography.

* **Missing Canonical Memory and Stack Literature (Section 2)**
  * *Issue:* The related work attributes stack-augmented networks almost entirely to Yogatama et al. (2018). It completely omits foundational work on neural discrete/differentiable memory structures:
    * Joulin & Mikolov (2015), *Inferring Algorithmic Patterns with Stack-Augmented Recurrent Nets*.
    * Grefenstette et al. (2015), *Learning to Transduce with Unbounded Memory*.
    * Graves et al. (2014/2016), *Neural Turing Machines* / *Differentiable Neural Computers*.
  * Furthermore, the concept of hard/discrete stack manipulation without backpropagation through soft weights requires citing discrete optimization techniques in neural networks (e.g., Straight-Through Estimator, REINFORCE, or Gumbel-Softmax). None are cited.

---

### 4. Method Descriptions Unreproducible from Text

* **Complete Absence of Mathematical Formalism (Section 3)**
  * *Quote (Section 3):* `Push and pop are discrete operations, so the model either learns the stack discipline or fails. There is no soft middle ground to hide in.`
  * *Issue:* There is zero explanation of how non-differentiable (hard/discrete) push and pop operations are trained via gradient descent. Are gradients routed using Straight-Through Estimators (STE), RL (REINFORCE), discrete state enumeration, or hard thresholding? A reader cannot implement this stack.

* **Undefined Test-Time Training (TTT) Implementation (Section 3)**
  * *Quote (Section 3):* `During inference the model takes small gradient steps on the input it is reading, so its memory updates as the context grows.`
  * *Issue:* What is the auxiliary loss function used during test-time training? What parameters are updated (all weights, stack parameters, or backbone projections)? What is the inner-loop learning rate, optimizer, and step count per token? 

* **Undefined Backbone Architecture (Section 3)**
  * *Quote (Section 3):* `a TRM-style recurrent network that loops over its own output`
  * *Issue:* "TRM-style" is an informal label. The text does not provide layer dimensions, loop iteration counts, hidden dimensions, activation functions, dynamic stopping criteria, or parameter counts per sub-module.

---

### 5. Reviewer Gaps (Ranked by Severity)

1. **CRITICAL: Writing a Paper Around an Unfinished Run (Section 6 & Appendix A)**
   * *Section 6:* `[TBD — fill in when Candidate 97 finishes, expected late evening November 20, 2026:]`
   * *Impact:* The paper relies on an uncompleted experiment (Candidate 97) to rescue its failed 99M scaling story. Submitting a manuscript containing active `[TBD]` blocks for core experimental outcomes will cause an immediate desk reject.

2. **CRITICAL: Unexplained/Non-Standard Evaluation Metrics (Section 5.2)**
   * *Impact:* Perplexities below 2.5 on WikiText-2/103 are red flags for data leakage (e.g., TTT overfitting to evaluation target sequences) or non-standard tokenization (character-level or micro-vocabularies). Without reporting standard Bits-Per-Byte (BPB) or full vocabulary details, these numbers cannot be validated by any reviewer.

3. **MAJOR: Disconnected Ablation Reporting (Abstract, Section 5.2, Table 5.2)**
   * *Impact:* Claiming a "3-6x" perplexity degradation on ablation when the primary results table shows a jump from 2.26 to 2.86 (1.26x) destroys confidence in the paper's data handling.

4. **MAJOR: Architectural Breakdown Hand-Waved as Undertraining (Section 6)**
   * *Impact:* A "dead stack layer" at 99M scale indicates vanishing gradients, representation collapse, or improper initialization in the discrete stack routing. Dismissing this as purely a step-count budget issue is scientifically unconvincing.

5. **MODERATE: Missing Baseline Details and Non-Quantitative Table Cells (Section 4.3, Section 5.1)**
   * *Impact:* Describing baselines merely as "a parameter-matched transformer" without presenting its layer counts, attention heads, context window, or specific test scores (using `—` and `fails`) prevents fair baseline comparison.

---

### Verdict

**Major Rework.** This draft is far from ready for submission or preprint posting. It contains active `[TBD]` placeholders for unfinished experiments, contradictory internal ablation figures, an unexplainable perplexity scale on standard benchmarks that strongly suggests an evaluation or tokenization error, zero mathematical formalization of its discrete stack or TTT loop, and incomplete references. The authors must complete Candidate 97, audit their perplexity calculation and tokenization setup, write out the explicit mathematical formulation of the hard stack and TTT updates, and resolve all internal metadata checks before this can be evaluated as a serious research manuscript.
