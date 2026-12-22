# Non-transformer landscape — phase-11 update, Nov 16, 2026

What is new since `landscape-phase10.md`. Research only — no training run in
this phase. Sources actually read via arXiv abstracts this session: ACT
1603.08983 (Graves, abstract), orthogonality regularizations 1810.09102
(Bansal et al., abstract), pause tokens 2310.02226 (Goyal et al., abstract).
Papers read in earlier phases and cited again here are flagged as such
(PCGrad 2001.06782, CAGrad 2110.14048, Landmark Attention 2305.16300, RMC
1806.01822, Slot Attention 2006.15055, Barlow Twins 2103.03230, InfoNCE /
Oord et al. 2018). Vendor numbers are flagged as vendor numbers; numbers
taken from secondary write-ups rather than the paper itself are flagged as
such. Nothing here is a claim about a run in this workspace.

Context: phase 10 closed with matrix 16 still running (50 CAGrad KILLED —
parity 100%, rcopy 23.0%, MQAR 29.7%, closing the gradient-fix family;
49/51 in flight at the time of writing), and Cosmortis's side has since
produced the run's first recall PASS. This survey writes 56, 54, 55 and the
matrix-17 scale-up plan. It runs in parallel with matrix 16, so the specs
must be ready the moment matrix 16 finishes — no waiting, no polling.

## 0. Numbering correction — 52 was already taken, and it PASSED

The phase-11 brief expected 52 to be free. It is not: Cosmortis wrote
`52-train-at-load.md` (renumbered from 49 after Cosmo's phase-10 research
claimed 49/50/51 first) and already ran it to a **clean PASS** — MQAR
90.35%, pair sweep 91.6 / 90.4 / 85.7 / 71.1 / 61.5% at 4/8/16/32/64
pairs, margin64 +0.437, hit64 68.8%, hit8 96.3% (Kaggle T4, 2000 steps,
`--train-pairs 64`; verified in
`ai-architectures/results/torch-load52-mqar-lam0.0-tp64.json`). 52b
(contrastive at load) scored 90.33% / 62.2% at 64 pairs — it does NOT
beat 52a by ≥5 pts, so 48's "contrastive loss is decoration" verdict now
stands extended to load. The standard chain is done too: copy 95.75%,
parity 51.1% (chance, as expected), switch 94.10%, charlm 10.14 ppl.

That changes what phase 11 is. The brief's job 1 (write the Train-at-Load
spec) is already done and already passed, so it is NOT rewritten here.
Instead the three new candidates are numbered 56, 54, 55. (Correction, 2026-11-16: first written as 53/54/55, but 53 was already claimed by Cosmortis for 53-train-at-load-extended.md, so the wider-keys candidate was renumbered to 56; 54 and 55 were free.) 56 is the follow-up 52 itself names: the
128-pair probe and key_dim=32. The recall crown has moved — 52a's 90.35%
MQAR and 61.5% at 64 pairs are the numbers every new recall candidate is
now judged against, not the flat transformer's 46.7%.

## 1. What 52 changed about the recall question

Before 52, the recall hole was precisely located but unfilled: 47 showed
the failure is key RANKING at load (hit rate 95.5% at 8 pairs, 58.6% at
64), and 48 showed that neither load-scaled temperature nor a contrastive
key loss at 8-pair load moves it (sweep 37.8% / 36.5% at 64, margin64
negative both ways). 52 changed exactly one variable — the training load
— and the collapse is gone: margin64 went from −0.16 to +0.437, hit64
from 58.9% to 68.8%, and the sweep holds 61.5% at 64 pairs. The
load-mismatch diagnosis is confirmed, and the contrastive loss is dead
twice over (48 at 8-pair load, 52b at 64-pair load).

Two questions remain, and they are the two halves of phase 11:

- **Does the fix generalise one load further, or did the collapse just
  move up?** 52's own Result names the test: a 128-pair probe, which
  needs a fresh train+eval because the weights were not saved. And 52's
  spec names the capacity bound: 193 near-orthogonal vectors in R^16 is
  impossible (max ~32 at 90°), so 16-dim keys cannot hold 64 pairs
  apart no matter the training. Candidate 56 runs both — key_dim=32
  trained at load, and the sweep extended to 128 pairs.
- **Is there a fix that does not need load-matched training at all?**
  52's win could be "the model memorised the 64-pair regime" — it
  trains at 64 and is judged at 64. A mechanism that makes keys
  load-robust by construction (54: orthogonal key projection) would
  prove the ranking failure is geometric, not distributional, and it
  would be cheaper (8-pair sequences, local CPU). That is the sharpest
  remaining recall question, and 54 is built to answer it with a
  λ=0 control re-run in-matrix.

The third hole is untouched by any of this: the switch probe is still
trm_attn's (82.4% / 82.2% at seeds 1/2, 42.1% at seed 0), and no
test-time adaptation in the run has ever helped it. Candidate 55
transplants ACT into the TRM loop — the one published mechanism with a
parity win attached to it, and the adaptive version of the pause-token
idea.

## 2. The ranked shortlist (phase-11 research)

1. **56 — Train at Load, Wider Keys + the 128-Pair Probe.** 52's named
   follow-up: key_dim=32 trained at 64 pairs (56a) and mixed-load
   training over {8, 64} at key_dim=16 (56b), both evaluated on the
   sweep extended to 128 pairs. Falsifier: MQAR > flat 46.7% AND
   sweep ≥40% at 128 pairs AND sweep at 64 ≥ 52a's 61.5% AND 8-pair
   MQAR ≥90%. Ranked first because it is the direct continuation of
   the run's only recall PASS, it answers the question 52 itself left
   open, and its build is the smallest (port `--train-pairs` into
   `train_load48.py` — the flag lives only in Cosmortis's Kaggle
   bundle today — and add 128 to the sweep tuple).
2. **54 — Orthogonal Key Projection.** 47/52's sparse read UNCHANGED;
   the training loss gains λ_orth · ||W_k W_k^T − I||²_F / key_dim on
   the tied key projection. Variant 54a trains at 8 pairs only:
   falsifier MQAR > flat 46.7% AND sweep ≥40% at 64 pairs, which
   would beat every 8-pair-trained model in the run (best: 48's
   37.8%). Variant 54b adds train-at-load: falsifier MQAR ≥ 52a's
   90.35% AND sweep at 64 ≥ 66.5% (52a + 5 pts). Ranked second
   because variant 54a is the most decisive experiment left in
   recall — if it passes, key geometry fixes ranking without load
   training — and because its 54a build is local-CPU cheap. The
   verdict rule mirrors 52's: 54a passing = clean PASS, only 54b
   passing = WEAKENED PASS, both failing = KILL.
3. **55 — Adaptive Computation Time in TRM.** Graves' ACT transplanted
   into `TRMLayer`: per-position halt probabilities, remainder-weighted
   states, ponder cost τ · mean(N + R), N_max=8, in the trm_attn stack
   (`act_trm_attn`). Falsifier: switch (seed 0) ≥70% AND MQAR ≥80%
   in one model, plus mean ponder post-switch exceeding pre-switch by
   ≥0.5 steps, halt-at-step-1 fraction <50% (the MoR-collapse guard),
   and a fixed-R=3 ablation that scores ≥10 pts lower on switch.
   Ranked third because it attacks the switch pole no recall mechanism
   touches, it is the run's first per-position adaptive compute, and
   its mechanism diagnostics (the ponder split) are the verdict — but
   the switch probe is high-variance, so it needs a seed-1
   confirmation and carries the seed-fragile verdict if seed 1
   collapses.

All three files are in the repo (`ai-architectures/candidates/56-`,
`54-`, `55-`) and locally (`candidates/56-`, `54-`, `55-`),
build-ready, following the template exactly, each with a numeric
falsifier against a named baseline from this run's own tables.

## 3. Matrix-17 scale-up plan — the "bigger/longer" half of the overclock

Matrix 17 is scale-ups + candidates 56–55, not just new models. Every
scale-up falsifier is judged against the model's OWN d=64 number, not
just the transformer — beating the transformer at d=128 proves nothing
if the model got worse than itself at d=64. All d=128 and 6000-step runs
go on Kaggle GPU (T4); the box constraint (never two trainings at once
on the 4-CPU box) still governs anything local.

**Phase A — scale-ups (run first, in this order):**

1. **52 at d=128 (recall leader scale-up).** The most important
   scale-up: does train-at-load hold at width 128? Falsifier: MQAR
   ≥ 52a's 90.35% AND sweep ≥ 61.5% at 64 pairs, both at d=128.
   Baseline to beat is its own d=64 number; the transformer at d=128
   (64.9% MQAR) is the floor, not the bar. Cost: T=193 sequences at
   d=128, Kaggle.
2. **40 at d=128 (parity specialist scale-up).** Does the binary
   counter still solve parity at width 128? Falsifier: parity 100% at
   16/32/64 at d=128 — must match its own d=64 numbers exactly, not
   just beat the transformer. MQAR reported (d=64: 44.9%): if recall
   rises with width, the counter is more than a parity specialist.
3. **ARMT 2-hop at d=128 (chaining scale-up).** ARMT is the run's
   only chaining result and its problem is variance (2-hop 64.3 /
   44.7 / 45.6% across three seeds at d=64). Falsifier: 2-hop seed 0
   ≥ 64.3% (its own d=64 seed-0) AND seed 1 ≥ 50% — width must raise
   the floor, not just the best seed. MQAR-8 reported (d=64: 23.2%):
   if retrieval stays dead at d=128, ARMT remains a chaining-only
   mechanism.
4. **trm_attn 6000 steps at d=64 (longer training).** The recall
   leader at 2000 steps (MQAR 86.5%). Falsifier: MQAR > 86.5% at 6000
   steps, with switch seed 0 reported — does longer training fix the
   seed-0 switch hole (42.1%) or is the hole structural? (TRM at 6000
   steps already exists: 79.5% MQAR at d=64, so the longer-training
   effect is real for the parent stack.)
5. **trm_ttt 6000 steps at d=128 (LM crown defence).** trm_ttt holds
   the LM crown at d=128 (charlm eval_loss 1.02 → 2.77 ppl, MQAR
   86.5% at d=128, both already run). Falsifier: charlm ppl < 2.77 at
   6000 steps AND MQAR ≥ 86.5% (its own d=128 numbers) — longer
   training must defend both poles at once, not trade recall for LM.

**Phase B — candidates 56, 54, 55** in the §2 order, as soon as Phase A
clears or a Kaggle slot opens (56 first: it needs the `--train-pairs`
port, and 54b depends on that port too — sequence 56's port before
54b's headline).

## 4. What was skipped, and why

- **Query-dependent temperature** (temperature as a learned function
  of the query or store statistics). Skipped: 48 owns load-scaled
  temperature, and a query-dependent version is the same territory
  with a different input. If 54 fails with hit rate still ~60%, a
  temperature that depends on the query is the named follow-up — not
  a candidate now.
- **Whitened / Mahalanobis read** (score by q^T Σ^-1 k with the
  store's empirical covariance instead of dot product). Skipped:
  it changes the scoring function, which makes it a new read in the
  Hopfield family, and 54's weight-space regulariser tests the same
  intuition (keys that stay separated as distractors pile up) more
  cleanly, without touching the read. Parked as 54's follow-up if 54
  fails with the orthogonality diagnostic flat.
- **Pause tokens** (Goyal et al., arXiv:2310.02226, submitted 3 Oct
  2023, abstract read this session). Skipped: pause tokens give every
  token the same fixed extra compute, and the paper's gains (+18% EM
  SQuAD, +8% CommonSenseQA, +1% GSM8k at 1B) only appear when the
  model is both pre-trained and finetuned with delays — this
  from-scratch toy setup cannot replicate that. ACT (55) is the
  adaptive version of the same idea and fits the TRM loop directly.
- **Landmark Attention** (Mohtashami & Jaggi, arXiv:2305.16300,
  abstract read in phase 9). Still skipped, third phase running:
  same family as NSA (17), killed on MQAR (23.6%). Nothing in matrix
  15/16 changes that judgement.
- **RETRO-style chunk retrieval** (Borgeaud et al., arXiv:2112.04426
  — not read in this session, no claim made from it). Still skipped
  without reading, same reason as phases 9–10: chunk-level
  cross-attention to an external corpus collapses at toy scale to
  attention over the context.
- **Contrastive key loss, again** (48's loss, or a kNN contrastive
  fix for 45). Skipped on the merits now, not just ownership: 48
  killed it at 8-pair load and 52b killed it at 64-pair load. The
  loss is decoration twice over; a third run would need a new
  argument, not a new λ.
- **Hopfield iteration as a fix** (43/47). Killed twice over: 43
  showed T=1 is byte-identical to T=4, and 47 showed sparsity adds
  only +1.4 pts at 64 pairs. No iteration variant gets a candidate.
- **TRM + binary-counter composition** (compose the recall leader
  with the parity specialist). Still skipped: it changes two
  variables at once (a new recall mechanism AND a composition),
  while 49 tests composition with the already-solved mechanisms. If
  49 lands, TRM+counter is the follow-up that asks whether
  composition works with the best recall mechanism.
- **Separate embeddings per trunk** (the next isolation step if 49
  fails). Still parked, not a candidate: if 49 passes, embedding
  sharing was fine; if 49 fails with a strongly negative
  embedding-gradient cosine, separate embeddings is the named
  follow-up. 49's diagnostic decides it.
- **Training at 128 pairs** (train the read at n_pairs=128, T=385,
  ~4× 52's per-step cost). Not a candidate: 56 probes 128 at eval
  only and trains at 64. If 56's 128-pair probe holds, training at
  128 is the next step; if it collapses, training at 128 is the
  obvious rescue and gets a candidate then.
- **Gradient fixes on composition, further variants** (GradNorm,
  uncertainty weighting, MGDA standalone, second PCGrad variant).
  Family closed by 50's kill: CAGrad generalises PCGrad and MGDA
  and still landed at/below control (MQAR 29.7%, rcopy 23.0%). No
  further gradient surgery on the 41 composition.
- **Slot-diversity penalty on other slot memories** (MemReasoner 23,
  PKM 16). Skipped, same reason as phase 10: the symmetry trap was
  measured in the RMC, not in them.

## 5. Notes for the runner

- Candidate 52 is Cosmortis's and PASSED — do not re-run it, do not
  renumber anything into it. 43/47/48 are Cosmortis's — do not touch
  them. 56/54/55 are Cosmo's (phase-11 research). Numbers 56, 54, 55
  were verified free in the repo (`ai-architectures/candidates/`)
  before writing.
- Matrix 17 order: Phase A scale-ups (52 d=128, 40 d=128, ARMT d=128
  2-hop, trm_attn 6000-step, trm_ttt 6000-step d=128), then Phase B
  (56, 54, 55). 56's `--train-pairs` port comes first — 54b needs it.
- Controls already exist for 56 (52a's numbers, verified in the
  committed JSON) and 54a (48's λ=0 run, re-run in-matrix per the
  spec). Do not re-run 52a or 48 as controls — cite them. 54's λ=0
  control MUST be re-run in-matrix (same code path as the penalty
  run); 48's numbers are the expected value, not a substitute.
- Every file names its exact diagnostics to log in the result JSON.
  Add them BEFORE the matrix — the NSA lesson was that unlogged
  diagnostics are lost diagnostics, and for 54/55 the diagnostics
  ARE the verdict.
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay
  clean. Seeds: 0 throughout, same as 41/44/46/52.
- Token usage: not checked during this research-only phase (no
  training run); the pacing schedule in notes.md still governs (cap
  ~82%, reset Wed Nov 18 6:48 PM EST; 1B additional tokens allowed
  since Nov 15 evening, pace for longevity, do not burn all at once).
