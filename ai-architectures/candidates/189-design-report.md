# Design report — batch 189 (candidates 189 + 190)

Dec 8, 2026. Design agent, local only. Two candidates this round —
189 (mixed-corpus dose, 25% code) and 190 (code as a curriculum
phase). This report is why two, not one, and what was considered and
rejected.

## Why two candidates this round

The 187/188 precedent is single-candidate when no second hypothesis
survives scrutiny. Here the second survives, and the reason is
specific: the two candidates test two different variables of the
same 188 finding, and neither can answer the other's question.

- 189 varies the DOSE at fixed phasing (interleave). Its product is
  the shape of the dose-response curve — the number that decides
  whether any mixture can ever beat full WikiText training (linear
  → no dose wins, gain/cost ≈ 0.54 < 1 at every dose; concave → a
  smaller dose may win). 190 cannot answer this: it fixes the split
  at 50/50.
- 190 varies the PHASING at fixed dose (50/50 split). Its product
  is the sequential-vs-interleave adjudication plus the bucket
  profile — whether a concentrated code phase teaches durable
  long-range structure that the interleave did not (188's gain was
  uniform; a late-concentrated curriculum gain would revive the
  structure claim in a new form). 189 cannot answer this: it never
  sequences.

They share infrastructure (the 188 mixed loader, the 169(c) base,
the (b)/(d) anchors — 190's (d) IS 188's (d), re-measured), so the
marginal cost of the second is one screen (~$1.30–1.80). Neither
confounds the other: 189 holds phasing fixed, 190 holds dose fixed.

## Why the chosen candidates survive

**189 (dose).** The hypothesis is grounded in 188's own numbers,
not a paper claim: one measured point (0.5236 @ 50%) plus the
measured token-cost yardstick (1.4442 @ 50%) plus the token law
(α ≈ 0.22–0.28) together predict three separable outcomes at 25%
(linear ~0.26, concave ≥ 0.40, threshold ~0), separated by ≥ 0.14
against a two-seed mean SE of ~0.03–0.04. The falsifiable prediction
is the gap itself, and each branch has a pre-registered consequence
(concave → 10% dose follow-up; linear → mixture axis closes as a
practical question; threshold → axis closes). A screen whose every
outcome closes or opens a named next step is the opposite of a
wasted test under the Dec 3 principle.

**190 (curriculum).** The hypothesis survives despite strong
counter-evidence, and the counter-evidence is stated in the spec
rather than hidden: 166 measured sequential transfer at 37%
efficiency. It survives because 166's transfer was same-domain,
cross-length — its pretrain and fine-tune were the same distribution,
so it measured length transfer, not content transfer — while 190
measures cross-domain content transfer at fixed length, which 166
says nothing about. And because its falsifier differs: the bucket
profile (late concentration ≥ 0.03) tests the long-range-structure
claim 188's interleave failed, so the screen can produce a new
mechanism finding, not just a re-measure of 166's number. The prior
is weak and the spec says so; the screen is cheap and its kill
closes the curriculum form with a measurement (166 same-domain +
this cross-domain), which is a closure the run does not yet have.

## What was considered and rejected, with reasons

- **50/50 re-test:** 188 measured it. A repeat.
- **10% dose as the primary (instead of 25%):** the linear
  prediction (0.10) sits exactly on the verdict threshold and
  inside seed noise — unresolvable. 25% is the smallest dose whose
  branches separate; 10% is the follow-up if concave fires.
- **75% code dose:** token cost explodes in the wrong direction
  (≈ 1.9× the 50% cost by the same token-law arithmetic) while the
  gain can only saturate. If 25% is concave the follow-up goes
  DOWN in dose, not up.
- **Reverse curriculum (WikiText first, code last):** the eval is
  on WikiText, so a code phase last would hurt WikiText val
  directly. The only sensible order is code first — not a missing
  arm, a wrong arm.
- **Block-alternating curriculum (e.g. 4 blocks of code/WikiText):**
  interleaving at coarser granularity; confounds phase with
  interleave. The clean contrast is pure sequential vs pure
  interleave.
- **Position-gated mixer:** closed. 172-paired refuted the
  positional branch on all four conditions (gap biggest in bucket
  1, opposite the prediction) and the verdict is INCONCLUSIVE grey
  zone with the explicit instruction: no position-gated mixer
  design off this diagnostic (STATE.md Dec 8 ~10:51 entry).
- **Top-down feedback (global-stage summary conditioning the fine
  encoder):** 188's rejection stands — 135 showed the top stage's
  output is barely read where it IS available (stage2 read share
  0.02–0.05), and 165 showed information is not the constraint at
  the decoder. A path most likely unread, with no new
  discriminator.
- **Learned upsampler:** 165 closed the decoder-information
  question on both placements; a learned upsample is a third
  placement of the same closed claim.
- **Soft chunking:** router axis closed (151: features engage,
  chunking moves, val goes the wrong way; 126: boundaries 95%
  bigram-predictable).
- **186(c) embed-only nGPT on the 169(c) stack:** 188's rejection
  stands — a data point, not a located finding (beats matched
  H-Net by 0.172 at seq-256, fails the bar by 0.328, LOSES at
  seq-64 by 0.465). Stacking it would carry the seq-64 loss into
  the best config.
- **RF29 local conv as a component on 169(c):** 187 tested the
  stacking — (c) tied (b) at both screens. The RF29 gain does not
  stack with the depth stack.
- **Label smoothing / EMA / dropout / schedule-shape changes:**
  training interventions with the 0-for-4 record (155 repetition/
  LongCE inert, 134 aux dilution, 136 focal loss, 176 position
  weighting) and no run evidence for a ≥ 0.10 gain.
- **Focal reweighting as a fine-tuning phase (136 salvage):**
  untested, but no run evidence for a ≥ 0.10 gain, a training
  intervention with the 0-for-4 record behind it, and no
  connection to 188's lead. The batch leads from 188; this would
  be a different batch's candidate.
- **Content-selected sparse attention (deep-research Idea 10):**
  ranked "very thin for quality" in its own report, and it sits in
  the global stage, which 149 showed is unread (tower read gap
  ~0.000).
- **Distillation from the proof-scale H-Net, BPE/subword unit,
  diffusion LM, MoE at proof scale, distance curriculum, bigram
  router features, t+2 head as training signal:** all rejected
  with the same reasons as 187 (teacher checkpoint not available
  locally; protocol project, not a candidate; metric mismatch;
  scale claim, not screen-scale; premise killed by 155/151/134).
  Not re-proposed.
- **169(c) Kaggle proof leg (d=128/1500, bar 3.713):** not a
  candidate — a proof of an existing config, and the 163(c) proof
  just failed (two-seed mean 3.8167 vs bar 3.713, Dec 7). A
  driver/Thomas decision, not a design. Noted so it is not lost.
- **A new architecture axis off the 188 lead (e.g. a fresh trunk
  family):** the brief leads from 188, and the data domain is the
  axis with unmeasured ground under it. The two mixture questions
  are the batch; a new trunk would be a different batch's design,
  not this one.

## Numbers the design rests on (all from the run's own measurements)

- 188: (a) 6.2737 / 6.9980; (b) 5.9423 / 6.3479; (c) 6.8667 /
  7.2685; (d) 6.7972 / 7.7921; bars 5.7737 / 6.4980. (c)−(d):
  +0.5236 seq-256 (per-seed 0.4873 / 0.5598), −0.0695 seq-64.
  (b)−(d): −0.8548 / −1.4442. Buckets [0.0467, 0.0760, 0.0789,
  0.0766], late-vs-bucket-2 diff 0.0017.
- Token-law dose arithmetic (DEEP-FORMULATIONS §1, α ≈ 0.22–0.28):
  cost at 25% ≈ 0.57 seq-256 / ≈ 0.34 seq-64, robust to α; cost
  at 10% ≈ 0.20. Linear gain at 25% = 0.26; first-order
  gain/cost ≈ 0.54 < 1 at every dose if linear.
- 166: sequential transfer 37% efficient same-domain; pretrain
  bought ≈ 153,600 chars-equivalent from 409,600; `--init-from`
  weights-only + fresh moments; router stays connected at screen
  scale (superchunks 4.25 / 3.9).
- 175: 169(c) on code 4.3220 / 4.9041 at full tokens (190's
  phase-1 diagnostic reference).
- Union vocab 1207 (overlap 170, code-only 54); 188 (c) params
  1,190,918; step cost 2.56×, bound 3.0×.

## Deliverables

- `candidates/189-mixed-corpus-dose-25.md` — spec for 189.
- `candidates/190-code-curriculum-wikitext.md` — spec for 190.
- QUEUE.md rows: Q-impl-189, Q-screen-189, Q-impl-190,
  Q-screen-190 (appended at the bottom).
- `logs/design-189.md` — progress record.

No AWS touched, no screen launched, no state files edited
(STATE.md, METRICS.md, DRIVER-LOG.md, LESSONS.md untouched by this
design).
