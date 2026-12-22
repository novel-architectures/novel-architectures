# Findings — Novel AI Architectures

*Last updated: December 9, 2026. This document summarizes what the run has found so far, in plain English, with the numbers as measured. It is updated as new results land. The headline goal has not been met yet, and this document says so plainly: there is no pass and no breakthrough here.*

*Repo note: this repository was renamed on December 9, 2026 (formerly `Diddy-bluds-inc`). Old links redirect.*

## 1. The goal

Find a novel AI architecture that beats the transformer, and make AI cheaper to run. The work is hypothesis-driven: one or two candidates at a time, each tested against a pre-registered verdict rule, so a result is a finding or a kill — never a maybe.

The target is around **2.0 perplexity** on WikiText, with below 3.0 as the near-term goal. Lower is better.

## 2. Headline result

**H-Net is still the best model on the standard proof: validation perplexity 3.3109, test perplexity 3.3992, at d=256 and 16,000 steps, measured December 1, 2026.** No candidate since has beaten it.

The best screen-level configuration is 169(c) (seq-64 5.9423 / seq-256 6.3479 on the small-scale screen), and the best long-sequence screen number is 163(c) at seq-256 6.3043. Neither has survived the jump to proof scale: 163(c)'s GPU proof at d=128 / 1500 steps closed as a fail, two-seed mean validation 3.8167 / test 3.9374 against a bar of 3.713 and a matched control of 3.6932.

On code next-character prediction, comp101 beats H-Net by 0.22 (2.4695 vs 2.6910) — but next-character prediction on standard-library code is not code generation, so that does not mean comp101 is better at coding.

## 3. What we know works

These are located findings: real, measured effects that survived their falsification checks. None of them is a pass — each is a piece of the picture, not a new architecture.

### 3.1 Depth is real, and it is depth, not parameters (163)

Decoder depth moves perplexity at tokens-matched scale. 163(c) beats the matched H-Net control by 0.330 at seq-64 and beats the widened, parameter-matched control (d) by 0.1008 — the gain is depth, not parameter count. The effect is narrow (the (c)-vs-(d) gap clears the 0.10 threshold by 0.0008) and it did not transfer to proof scale (see §2).

### 3.2 Code data helps, and phasing matters more than mixing (188, 189, 190, 191)

Training on code and evaluating on WikiText transfers something, but not what was hoped:

- **188** — A 50/50 WikiText+code mixture beats the half-token WikiText-only control by 0.5236 at seq-256. But the gain is uniform across positions, not concentrated late in the sequence, so code does not teach long-range structure — it just helps. And the mixture still loses to plain WikiText by about 0.92. There is no practical mixture win here.
- **189** — At a 25% code dose the gain collapses to 0.0566, inside the pre-registered inconclusive band; a paired re-screen measured +0.0259, a tie that could not be called. The dose curve is sub-linear: 25% of the code buys about 11% of the gain.
- **190** — A concentrated code phase followed by WikiText (a curriculum, not a mixture) beats the half-token control by 0.9322 at seq-256 — and beats the interleaved mixture by 0.4086 at the same 50/50 split. Phasing matters: the same tokens, delivered in sequence rather than mixed, transfer about 0.41 perplexity more.
- **191** — The curriculum gain scales with dose: a 25% sequential code phase keeps about 45% of 190's gain (0.4192 vs 0.9322). The dose × phasing table is complete: sequential 0.9322 at 50% / 0.4192 at 25%; interleave 0.5236 at 50% / 0.0566 at 25%.

### 3.3 Length order is real (194, 196, 198)

Training short sequences first, then long ones, beats the reverse order:

- **194** — Short→long beats long→short by 0.3550 at seq-64 and 0.3745 at seq-256. But the curriculum claim itself is unproven: the winning arm loses to the single-phase control at seq-64 by 0.2697 (the "give-back"), so this is an order gap, not a curriculum win.
- **195** — The schedule alone is dead: a two-phase schedule at one length loses to the single-phase control at both lengths. The length change was doing the work in 194, not the learning-rate restart.
- **196** — The order gap survives a single smooth cosine with no restart, at roughly half to two-thirds size (+0.2393 / +0.1803). Order is the mechanism; the restart amplifies it rather than creating it.
- **198** — With a 75/25 split (a shorter long phase), about 95% of 194's gain is retained (+0.6661 vs +0.7020) but the give-back barely shrinks (0.2487 vs 0.2697) — it is structural, a short-phase token deficit, not damage from the long phase. And the order gap itself collapses (+0.0130 / −0.0023): the order effect needs its full 50/50 dose even though the gain does not.

### 3.4 The measurement itself (166)

Candidate 166 located the seq-64 screen gap as a tokens gap, not an architecture gap: short-sequence legs were training on far fewer tokens than long-sequence legs. The protocol was fixed to tokens-matched legs (see §6), and a fairness audit of 39 earlier verdicts found 32 stand, with the damage concentrated in the depth family 159–164 — which was then re-measured and adjudicated (161 stands, 163 located, 164 stands).

## 4. What does not work

These axes are closed at screen scale. Each was tested against a pre-registered rule, with ablation checks, and failed. A common pattern: the mechanism engaged exactly as designed and still bought nothing — engagement is not evidence of a win.

**Mixing and state.** A new mixing primitive as a mixer replacement, in any position: attention, delta-rule scan, Hyena long convolution, selective SSM as a standalone trunk, mLSTM matrix memory (the state collapses toward rank-1), chunkwise TTT, two-timescale memory, learned state reset, scope-exit decay, content-partitioned state, cross-window state carry-over (which actively hurts), HGRN2 hierarchy, Mesa scaffold, GDN. The perblock control's local attention is hard to beat at short horizons, and no long-range replacement has bought anything yet.

**Capacity.** Mixture-of-experts at screen scale (experts genuinely specialised and still lost — the model is undertrained, not capacity-limited, at 200 steps), and wider feedforward. At this scale the bottleneck is optimisation, not capacity.

**Training dynamics.** Optimiser swaps (Muon), focal loss reweighting (both directions tested, both lose), multi-horizon auxiliary loss (gradient dilution), position-weighted loss, late-position gradient amplification (the bucket profile does not move), dynamic copy channels, adaptive compute time per token (the halting unit learns to halt immediately), looped transformers with shared memory (the loop refines, but the trunk it refines is weak).

**Input and readout.** Bigram-conditioned input embeddings (the pair signal is real and buys about 0.1 — the input is not the bottleneck), lattice readout on H-Net (the readout gain does not transfer), pointer-copy heads (the model already copies at ~0.55 via its own state), VQ chunk bottlenecks (quantisation hurts versus the same continuous bottleneck), bidirectional chunk encoders (engages, buys nothing), nGPT normalisation (full normalisation collapses the trunk: perplexity 24.69 vs control 6.27), content-addressed local retrieval in both positions, dynamic hyper-connections, and a local-convolution parallel branch (199: the branch is live and buys about 0.04 — local detail is not the bottleneck either).

**Data and curriculum.** A two-phase learning-rate schedule on its own; stacking curricula (197: a code phase underneath the length order reverses the order gap — the two curricula spend the same transfer budget, they do not add); the 50/50 interleave as a mixture win (transfer only, §3.2); and verified self-rewrite on code at current scale (192/193 — see §5).

**Salvageable pieces, not standalone candidates.** Selective SSM as H-Net's global-stage replacement (not as a trunk); the vector-state mLSTM mixer (the best mixer swap measured so far); MoE as a scale mechanism, where each expert would see far more tokens.

## 5. Inconclusive and deferred

- **172** — Whether the 168 reversal is position or length: inconclusive, grey zone. A paired re-screen tightened the instrument 2.4× and still could not call it.
- **189 / 189-paired** — The 25% code dose: inconclusive, tie unresolved (§3.2).
- **192 / 193** — Verified self-rewrite, the transferable idea from Tencent's Terminal-RSI paper: deferred, generation-infeasible, not killed. The model's own generations pass the verifier at 2.2% (192) and 4.97% of lines (193), while real code passes at 27–29%; throughput is 37.63 and 82.14 chars/s against an 800 chars/s need, projecting about 276 hours for 192 and 166 minutes for 193 against a 60-minute budget. The idea is untested, not disproven — a different generator, not a different verifier, would be needed.
- **101** — The 1.201 validation perplexity at the LM gate was a leak, not a result: the TTT fast weight was updated on the full 16-token chunk before the chunk's queries read it, so queries saw future tokens. The gate was held, not passed, and the causal fix (read before the within-chunk update) was built and smoke-validated. Do not quote 1.201 anywhere as a result.

## 6. How we test

- **Protocol v2 (since candidate 166).** Every screen is tokens-matched: seq-64 legs run 800 steps, seq-256 legs run 200 steps, batch 8, 409,600 characters per leg. Screen bars are the re-measured control minus 0.5: seq-64 5.7737, seq-256 6.4980. A candidate must beat the bar and its matched control to earn a GPU proof.
- **Fair testing, standing rules.** Every GPU proof gets a short learning-rate probe first, then the full run at that learning rate. Close calls (within about 0.15 of the bar) get a second seed before closing. Scores are compared at matched step counts, never against a different-step bar.
- **Leak gates.** Every build passes a causality gate (worst difference must be exactly 0.0) with a leaky control that must fail. When a score looks too good, it is checked for a leak before it is called a result — that is how the 101 leak was caught.
- **Anchors.** Every screen reproduces its control anchors exactly (matched H-Net 6.2737 / 6.9980; 169(c) 5.9423 / 6.3479). If the anchors move, the screen is not trusted.
- **Pre-registration.** Each candidate's verdict rule is written before it runs. A kill is a kill even when the mechanism worked.

## 7. Cost and scale

- AWS spend: about **$80.95 of the $200 cap** (December 9, 2026), about $119 remaining. Kaggle's free 30 GPU-hours per week is used first; AWS only for runs that cannot run on Kaggle.
- About **2,482 result files**; candidates screened through 199, with 200 in progress.
- At larger scale, the comp85 stack passed its own pre-registered bars at its scale (d=192 probe: validation 1.7348 against a 1.810 bar; d=1536 retune probe: validation 1.8956 against a 3.93 bar). Those are a different model family and recipe from the H-Net proof, not a better architecture than H-Net, and the 12,000-step follow-up that would have settled the scale question was stopped before completion. They are recorded here for completeness, not as a win.

## 8. What is next

Candidate 200 (iterative energy retrieval, stage-0 MQAR prototype) is in progress, and the next design batch starts at 201. The live leads are the curriculum findings in §3.2 and the length-order findings in §3.3 — both real effects that have not yet produced a better architecture. The paper is on hold until a model actually beats H-Net.
