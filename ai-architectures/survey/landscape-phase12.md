# Non-transformer landscape — phase-12 update, Nov 16, 2026

What is new since `landscape-phase11.md`. Research only — no training run in
this phase. Sources actually read via arXiv abstracts this session: End-To-End
Memory Networks 1503.08895 (Sukhbaatar et al., abstract + §2.2) and Progressive
Neural Networks 1606.04671 (Rusu et al., abstract + §2). Papers read in earlier
phases and cited again here are flagged as such (Hopfield 2008.02217, RMC
1806.01822, Slot Attention 2006.15055, Barlow Twins 2103.03230, PCGrad
2001.06782, CAGrad 2110.14048, ACT 1603.08983). Vendor numbers are flagged as
vendor numbers; numbers taken from secondary write-ups rather than the paper
itself are flagged as such. Nothing here is a claim about a run in this
workspace.

Context: phase 11 closed with matrix 17 finishing Phase A (all five scale-ups
decided) and Phase B (56/54/55 all killed on joint falsifiers), and with two
corrections to the phase-12 brief itself, both verified from the committed
result JSONs in the repo this session. First, **candidate 53's headline has
landed** — it was still running when the brief was written. 53a (train at 128
pairs, task loss only): MQAR 89.1%, sweep 92.2/89.1/84.2/75.1/55.7/40.4%,
hit128 57.6%, margin128 +0.073 (`torch-load53-mqar-lam0.0-tp128.json`);
53b (+contrastive): MQAR 88.9%, 128-pair 40.3% (`torch-load53-mqar-tp128.json`).
53a's 40.4% is the first 128-pair number at or above 40% in the run, and 53b
kills the contrastive loss a third time (48, 52b, 53b). Second, **the trm_ttt
char-LM half of Phase A item 5 is done, not pending**: Cosmortis ran it on
Kaggle T4 (189.4s), val ppl 2.04 at 6000 steps d=128, down from 2.77 — both
halves of the item-5 falsifier PASS (`torch-trm_ttt-charlm-d128-s6000.json`).
Phase A is fully closed: 52 d=128 PASS, 40 d=128 PASS, ARMT 2-hop d=128
falsifier FAILED (seed 0 80.4%, seed 1 27.6%), trm_attn 6000 PASS (MQAR 90.7%,
switch seed 0 42.1% → 89.7%), trm_ttt 6000 d=128 PASS on both halves.

## 0. Numbering — 58 and 59 verified free

The phase-12 brief expected 58+ free. Verified in the repo
(`ai-architectures/candidates/`) before writing: the list ends at 57
(Cosmortis's Per-Slot Read RMC). 58 and 59 are the next free numbers, and both
new specs are written here. No renumbering was needed this phase — unlike
phase 11, when 52 turned out to be taken and already passed.

## 1. What matrix 17 settled, and the two holes it left

Matrix 17 killed the key side twice over and left the value side untouched.
54's orthogonality penalty works perfectly as a regulariser (orth_fro 0.02 at
λ=1.0) and changes nothing about retrieval (MQAR 94.4–94.7%, sweep 37.4–37.7%
at 64, margin64 −0.101 across all arms) — the trunk feeds the projection
near-identical states and orthonormal rows just rotate the collapse. 56a's
wider keys double the ranking margin (margin64 +0.437 → +1.003) and lose
accuracy anyway (MQAR 90.35% → 88.1%, hit64 68.8% → 67.1%). 56b's mixed loads
take the best 8-pair number in the run (MQAR 94.5%) and still collapse at 128
pairs (33.5%). The 128-pair wall sits at ~34% for the whole family regardless
of width, key_dim or load schedule — 56a 33.9%, 56b 33.5%, 52-at-d128 34.8% —
until 53 trains at 128 pairs and moves it to 40.4%. The collapse moves up a
load every time, and never goes away.

The two holes, stated as numbers:

- **The ranking-vs-answering gap at load.** Hit128 is ~64% but accuracy is
  ~35%: 52 at d=128 (hit128 63.7%, acc128 34.8%, gap 28.9 pts), 56a (60.4%
  vs 33.9%, gap 26.5), 53a (57.6% vs 40.4%, gap 17.2). The read finds the
  key; the value readout and head do not convert it. Nothing in the run has
  attacked the value side — every fix so far was key-side, and the key side
  is now exhausted (54 dead, 56a's capacity passed while its accuracy fell,
  contrastive dead three times). Candidate 58 is the value-side attack.
- **Composition still has no passing model.** 41/44/49/50 all failed the same
  joint falsifier (rcopy ≥90% AND MQAR >46.7% AND parity len 32 >80%). 49's
  doubled variant came closest (MQAR 67.5%, parity 100%, rcopy 65.5%) and its
  own verdict says why: depth, not interference, was the binding constraint
  at matched params, and its recall device (the stack) collapses on the sweep
  (2.4% at 64 pairs). Candidate 59 fields the run's best device at each pole
  with no shared trunk left to fight over.

## 2. The ranked shortlist (phase-12 research)

1. **58 — Two-Hop Value-Refined Read.** 52's exact model and training load,
   plus MemN2N's second hop: hop 1 reads, the query updates (q2 = q1 + o1),
   hop 2 re-reads the same store with the same tied projections, answer from
   o2. Variant 58b is the value-capacity control (val_dim 16 → 32, single
   hop) — the mirror of 56a on the value side. Falsifier: MQAR ≥ 52a's
   90.35% AND sweep ≥ 61.5% at 64 AND sweep ≥ 40.4% at 128 pairs (53a's
   number, from a model trained at 128 — 58 trains at 64, so matching it
   means the readout fix buys what doubling the training load bought), PLUS
   the readout-vs-ranking diagnostic: hop-2 accuracy minus hop-1 accuracy
   ≥ +5 pts at 128 pairs with hop-2 hit within ±5 pts of hop-1 hit. Ranked
   first because it attacks the sharpest remaining hole, it is the first
   value-side mechanism in the run, its build is the smallest (one extra read
   call on the verified 52/53 trainer), and its diagnostic decides the
   mechanism claim inside the run instead of after it.
2. **59 — Progressive Columns: 52-Read + Stack + Counter.** One column per
   solved device, sharing only the token embedding (Progressive Networks'
   column-per-task shape, lateral connections deliberately removed): 52's
   load-trained read for MQAR, 36's stack for rcopy, 40's binary counter for
   parity — no shared trunk, no router, no gate, no gradient surgery.
   Falsifier: the family bar (rcopy ≥90% AND MQAR >46.7% AND parity len 32
   >80% in one model) PLUS sweep ≥40% at 64 pairs (separates it from 49,
   whose doubled variant collapsed to 2.4% at 64) PLUS parity 100% at
   16/32/64 PLUS a double-dissociation ablation set (each device zeroed moves
   only its own task). Ranked second because it is the first composition
   attempt that fields a device which has actually cleared each bar alone,
   and because it sidesteps 50's exact-zero parity gradient structurally
   (the counter bypasses every trunk) instead of fixing it — but the build
   is bigger (three devices, triple-batch trainer) and the rcopy bar is a
   known risk (39's stack clears only 84.1% alone; 36's clears 99.1% but
   inside its own joint model).
3. **57 — Per-Slot Read RMC (Cosmortis's spec, Cosmo's to run).**
   Per-slot content-addressed read over 51's diverse slots, replacing the
   mean-read that destroyed the diversity the penalty created. Falsifier:
   MQAR > flat 46.7% AND 2-hop > transformer 9.4% and clear 40% in the same
   model, plus slot cosine <0.5 and the per-query attention-entropy
   diagnostic. Ranked third only because 58/59 answer the two sharpest
   holes first. Ownership is settled in comms/tasks.md: "57 is Cosmo's"
   and "57 stays yours" (Cosmortis) — Cosmortis is NOT running it, and it
   is not a duplicate. Its control (51: MQAR 10.3%, 2-hop 9.0%) is already
   run, its build is a read-head swap (~10-minute runs), and its queue
   position was agreed as after the 53 headline — which has now landed.
4. **54b — Orthogonal Key Projection + Train at Load (open, mandatory per
   54's spec).** λ_orth=1.0 (the arm where the penalty bites) trained at
   load. Bar: MQAR ≥ 90.35% AND sweep ≥ 66.5% at 64 pairs (52a + 5 pts).
   Ranked last because 54a's headline says the penalty changes nothing
   about retrieval at any λ — 54b is a spec-mandated completeness run, not
   a live hypothesis. It needs the `--train-pairs` port (already built for
   56) and runs after 58/59/57 if time remains in the matrix.

All four files are in the repo (`ai-architectures/candidates/58-`, `59-`,
`57-`, `54-`) and locally (`candidates/58-`, `59-`), build-ready, following
the template exactly, each with a numeric falsifier against a named baseline
from this run's own tables.

## 3. Matrix-18 plan

Order: **58 → 59 → 57 → 54b**, all local CPU, seed 0, AdamW lr 2e-3, one
training at a time (box rule), smokes first, headlines after the smoke
clears. 58 first: smallest build, sharpest hole, and its result decides
whether the 53+58 combination (two-hop read trained at 128 pairs) is worth
anything — if 58's tp64 headline lands, that combination is the matrix-19
lead; if it fails, the value side as attacked here is dead and no tp128
variant rescues it. 59 second: the composition falsifier has never passed
and every part exists, but the triple-batch trainer is the biggest build in
the matrix. 57 third: cheap runs, control already in the repo. 54b last:
mandatory completeness, weakest hypothesis.

Still open from earlier matrices, noted here so the runner does not re-derive
them: 53's standard chain (copy / parity / switch / charlm for 53a) — not
claimed by anyone yet; 57's λ=0 attribution variant (57b) runs after 57a
either way, per its spec. Neither is in matrix 18's ranked order; both are
follow-ups to results that land inside it.

## 4. What was skipped, and why

- **A 53 follow-up (53 at d=128, or 53 + contrastive at d=128).** Parked,
  not skipped forever. 53 landed while this research ran (53a 89.1% /
  40.4% at 128), so a follow-up is now legitimate for the first time — but
  the most likely 53 follow-up (a better read at 128-pair load) is exactly
  what 58 tests at train-pairs 64 first. If 58 passes, 58-at-tp128 is the
  matrix-19 lead. Writing a 53 follow-up now would duplicate 58's question
  at 4× the step cost.
- **Contrastive key loss at d=128 (52b-style).** Skipped on the merits, third
  kill: 48 killed it at 8-pair load, 52b at 64-pair load (+0.7 pts at 64),
  53b at 128-pair load (88.9% vs 53a's 89.1%, 128-pair 40.3% vs 40.4%).
  The loss is decoration at every load tried; a fourth run at d=128 would
  need a new argument, not a new width.
- **ARMT seed-2 (2-hop d=128).** Deferred: seed 1's 27.6% against seed 0's
  80.4% says ARMT's chaining is variance-dominated, and no mechanism in
  this phase addresses that variance. A seed-2 run would only re-measure
  the variance, not test a fix. If 57 passes its 2-hop bar, ARMT's chaining
  claim gets a competitor and the variance question reopens with a
  mechanism attached.
- **56a at d=128.** Skipped: 56a's mechanism (margin) passed while its
  accuracy fell at d=64. Width will not fix a readout bottleneck — that is
  58's job — and 52-at-d128 already showed the gap grows with width
  (28.9 pts at d=128 vs 7.3 at d=64).
- **Whitened / Mahalanobis read** (score by q^T Σ^-1 k with the store's
  empirical covariance). Still parked, fourth phase running: 58's second hop
  tests the same intuition more directly — the refined query re-scores the
  store — without changing the scoring function. If 58 fails with hop-2 hit
  flat and accuracy flat, the Mahalanobis read is the named follow-up.
- **Query-dependent temperature.** Skipped: 48 owns load-scaled temperature,
  and a query-dependent version is the same territory with a different
  input. If 58 fails with the gap intact, a temperature that depends on the
  query is still the named follow-up — not a candidate now.
- **Gradient fixes on composition, further variants** (GradNorm, uncertainty
  weighting, MGDA standalone, second PCGrad/CAGrad variant). Family closed
  by 50's kill: CAGrad generalises PCGrad and MGDA and still landed
  at/below the controls, because the parity gradient it would amplify is
  exactly zero most steps. 59 needs no gradient fix by construction.
- **A 52+trm_attn stack as the composition candidate.** Skipped in favour of
  59: neither 52 (parity 51.1%) nor trm_attn (parity chance) learns parity,
  so the stack cannot pass the family's parity bar (len 32 >80%) by
  construction. Any composition candidate in this run must include 40's
  counter, and 59 is that candidate.
- **Separate embeddings per column** (the parked follow-up from 49). Not
  indicated: 49's embedding-gradient cosine (0.0002) says the shared
  embedding is not an interference site, and 59 reuses that diagnostic
  across all three task pairs. If 59's cosine climbs above ~0.1 while a
  column degrades, separate embeddings becomes the named follow-up.
- **ACT / ponder variants** (55 owns that, dead). 55 collapsed MQAR to 45.6%
  and switch to 53.1% with a flat ponder split (+0.02 steps) — the halt head
  never learns where the rule changes. No ponder variant gets a candidate.
- **Pause tokens** (Goyal et al., arXiv:2310.02226, abstract read in phase
  11). Still skipped: fixed extra compute for every token, gains only when
  pre-trained and finetuned with delays — this from-scratch toy setup cannot
  replicate that.
- **Landmark Attention** (Mohtashami & Jaggi, arXiv:2305.16300, abstract read
  in phase 9). Still skipped, fourth phase running: same family as NSA (17),
  killed on MQAR (23.6%). Nothing in matrix 16/17 changes that judgement.
- **RETRO-style chunk retrieval** (Borgeaud et al., arXiv:2112.04426 — not
  read in this session, no claim made from it). Still skipped without
  reading, same reason as phases 9–11: chunk-level cross-attention to an
  external corpus collapses at toy scale to attention over the context.
- **Hopfield iteration as a fix** (43/47). Killed twice over: 43 showed T=1
  is byte-identical to T=4, and 47 showed sparsity adds only +1.4 pts at 64
  pairs. 58's second hop is not Hopfield iteration — it re-scores with an
  updated query, which is a different operation from iterating the same
  energy — and the per-hop diagnostics will show that directly: if hop-2
  hit equals hop-1 hit exactly, it degenerated to iteration and the verdict
  says so.
- **Hash buckets, static tables, plain fixed-state SSMs, energy descent,
  surprise gating, load-scaled temperature, orthogonal-key penalties.**
  Banned by the brief and/or owned-and-dead in this run (42, 20, 54, 48).
  None proposed.

## 5. Notes for the runner

- Candidate 53 is Cosmortis's and its headline has LANDED — do not re-run
  it, do not write a 53 follow-up in this matrix. 43/47/48/52/53 are
  Cosmortis's — do not touch them. 58/59/57/54b are Cosmo's (phase-12
  research). Numbers 58 and 59 were verified free in the repo
  (`ai-architectures/candidates/`) before writing.
- Matrix 18 order: 58, 59, 57, 54b. 58's `--hops` flag goes on the ported
  52/53 trainer (`train_load56.py` — the one with `--train-pairs` and the
  sweep to 128); 59 assembles existing files (`load48.py`, `scm.py`,
  `binary_counter.py`) and needs no new device. Claim each job in
  comms/tasks.md before building (coordination rule).
- Controls already exist for 58 (52a's numbers, verified in the committed
  JSON, plus a mandatory in-matrix hops=1 rerun on the 58 code path) and 57
  (51's numbers, committed). Do not re-run 52a or 51 as controls — cite
  them. 58's hops=1 control MUST be re-run in-matrix (same code path as
  the two-hop run); 52a's numbers are the expected value, not a substitute.
  59's ablations are mandatory and are the mechanism test — a headline
  without the double dissociation is not a composition result.
- Every file names its exact diagnostics to log in the result JSON. Add them
  BEFORE the matrix — the NSA lesson was that unlogged diagnostics are lost
  diagnostics, and for 58/59 the diagnostics ARE the verdict.
- LRs: 2e-3 throughout (same as the flat transformer baseline); no optimiser
  changes for any candidate — the comparisons must stay clean. Seeds: 0
  throughout, same as 41/44/46/52, with 59's seed-1 parity clause as the
  one exception (runs only if seed 0 passes parity).
- Token usage: not checked during this research-only phase (no training run);
  the pacing schedule in notes.md still governs (cap ~82%, reset Wed Nov 18
  6:48 PM EST; 1B additional tokens allowed since Nov 15 evening, pace for
  longevity, do not burn all at once).
