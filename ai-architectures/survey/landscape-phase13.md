# Non-transformer landscape — phase-13 update, Nov 17, 2026

What is new since `landscape-phase12.md`. Research only — no training run in
this phase. Sources actually read via the arXiv helper this session:
Progressive Neural Networks 1606.04671 (Rusu et al., abstract), Overcoming
Catastrophic Forgetting / EWC 1612.00796 (Kirkpatrick et al., abstract), Set
Transformer 1810.00825 (Lee et al., abstract), Deep Sets 1703.06114 (Zaheer
et al., abstract). Papers read in earlier phases and cited again here are
flagged as such (Hopfield 2008.02217, MemN2N 1503.08895, RMC 1806.01822).
Vendor numbers are flagged as vendor numbers; numbers taken from secondary
write-ups rather than the paper itself are flagged as such. Nothing here is
a claim about a run in this workspace.

Note on arXiv access this session: the helper returned HTTP 429 Too Many
Requests after four successful reads, so the WikiText dataset paper
(Merity et al. 1609.07843) was NOT re-read — the probe spec cites the HF
dataset card instead and says so. Wait at least 20 s between arXiv helper
calls; the documented 3 s is not enough under current rate limiting.

Context: matrix 18 killed all four of its candidates (58/59/57/54b) and
closed two lines outright — the value side as attacked (58a's second hop,
58b's wider values) and the RMC line (46/51/57, three kills deep). Two
other kills landed on Cosmortis's side since phase 12: 60 (mixed loads
{8,64,128} — guard fixed at 94.06%, 128-pair 36.3%, the schedule dilutes
the 128-pair training) and 61 is in progress (wide keys trained at 128
pairs — smoke 61a 71.4% with hit8 81.0% missing the 90% gate, 61b 84.6%;
headline on Cosmortis's Kaggle, do not duplicate). 53 stays WEAKENED
PASS, seed-fragile (seed 1: MQAR 87.89%, 128-pair 40.02%, guard misses by
2.11 pts). Usage ~64% at the time of writing (1B additional tokens 0%,
untouched).

## 0. Numbering — 63 and 64 verified free (62 taken mid-research)

The phase-13 brief expected 62+ free. Verified in the repo
(`ai-architectures/candidates/`) before writing: the list ended at 61
(Cosmortis's Train at Load 128, Wide Keys) — and while this research
ran, Cosmortis wrote candidate 62 (Two-Stage Re-ranked Read, his to
prototype after 61 lands; the parent agent already replied to it).
The two new specs below were first drafted as 62 and 63 and renumbered
to 63 and 64 when his 62 landed — no content changed, only the numbers.
62 is Cosmortis's, not in Cosmo's matrix-19 queue; its queue position
is the coordinator's call.

## 1. What matrix 18 settled, and the two holes it left

Matrix 18 killed the value side twice over and left the conversion
question open in a sharper form. 58a's second hop re-scored the store
and lost ranking (hit128 32.0% against the control's 62.7%, hop2−hop1
accuracy at 128 −0.03 pts, MQAR 82.1% — 8.8 pts below its own control).
58b's wider values bought +1.3 pts at 128 (35.6%) and lost 1.7 pts of
MQAR. The value side as attacked here (refinement-by-rescoring and
capacity) is dead — but the gap it was attacking is untouched: at 128
pairs the family still ranks the true key first ~60% of the time and
answers ~35–40% right. Candidate 64 is the conversion attack that
cannot repeat 58a's failure, because it never re-scores a key.

The two holes, stated as numbers:

- **Composition still has no passing model, and 59 named the exact
  next step.** 59 was the strongest composition partial in the run
  (MQAR 90.6% AND parity 100% in one model, first clean double
  dissociation) and it failed on one device under joint training: the
  stack went quiet (depth 4.17 → 0.86, pop 0.6% → 3.1%, entropy
  0.027, rcopy loss stuck at 2.46 from step ~1700, rcopy 19.7% vs
  ≥90%). Its verdict names sequential column training with freezing
  as the follow-up, not another architecture. Candidate 63 runs it —
  and its Stage 1 is the first clean test of whether the stack can
  learn to pop at all, trained first and alone.
- **The ranking-vs-answering gap at load.** Hit128 ~58–64% but
  accuracy ~35–40%: 52 at d=128 (hit128 63.7%, acc128 34.8%, gap
  28.9 pts), 53a (57.6% vs 40.4%, gap 17.2), 58's control headline
  (62.7% vs 34.3%, gap 28.4). Every fix so far was key-side, or
  value-side-by-rescoring (58a) or value-side-by-width (58b).
  Nothing has refined the VALUES without touching the keys.
  Candidate 64 is that attack, with the diagnostic built into the
  construction (hit must stay flat by design).

A third hole is not a candidate but a measurement gap: **every LM
number in the run is Tiny Shakespeare.** trm_ttt's LM crown (2.04 ppl
at 6000 steps d=128; 3.86 vs the transformer's 9.96 at 1500 steps
d=64) has never been tested on a second corpus. The WikiText-2 probe
(section 3 below, full spec in `survey/wikitext2-probe.md`) tests it
— as a probe, not a candidate, with a runnable fetch route verified
this session.

## 2. The ranked shortlist (phase-13 research)

1. **63 — Sequential Columns with Freezing.** 59's three columns
   unchanged, trained in sequence — stack first and alone on rcopy,
   freeze it once it clears its bar, then recall alone on MQAR,
   then parity alone — with a re-check of every frozen column after
   each stage and an embedding-drift diagnostic. Falsifier: the
   per-column pre-freeze bars (stack: rcopy ≥90% AND pop rate ≥10%
   AND depth ≥2.0; recall: MQAR ≥90% AND sweep ≥61.5% at 64;
   parity: 100% at 16/32/64) PLUS 59's joint falsifier (rcopy ≥90%
   AND MQAR >46.7% AND parity len 32 >80% in one model, sweep ≥40%
   at 64, double-dissociation ablations) PLUS the control: 59's
   joint headline (rcopy 19.7%, already run — do not re-run) is the
   joint-without-freezing control, so 63 must beat it by ≥5 pts on
   rcopy for the freezing claim to hold. Ranked first because it is
   the named follow-up to the run's strongest composition partial,
   its Stage 1 answers a question no run has answered (can the
   lifted-out stack learn to pop alone?), and its control is already
   committed — but the build is the biggest in the matrix (stage
   loop + freeze + drift diagnostics on 59's triple-batch trainer).
2. **64 — Top-k Value-Refinement Read.** 52's exact model and
   training load, plus a Set-Transformer readout over the frozen
   top-k=8 values: one permutation-equivariant self-attention layer
   over the values, then query-conditioned pooling to the head.
   Keys, scores and store are never inputs to the refinement; no
   rank positions. Falsifier: MQAR ≥ 52a's 90.35% AND sweep ≥61.5%
   at 64 AND sweep ≥40.4% at 128 pairs (53a's number) PLUS the
   conversion diagnostic: hit128 within ±2 pts of the in-matrix
   no-refinement control (62.7%) with accuracy128 up ≥5 pts
   (34.3% → ≥39.3%), gap narrowed ≥5 pts from the control's 28.4.
   Ranked second because it attacks the sharpest remaining hole
   with the smallest build (one small module on the verified 52/53
   trainer) and a diagnostic that decides the mechanism claim
   inside the run — but it is a bet that the values carry
   recoverable signal beyond the hop-1 mean, and 58a's failure
   says the value side punishes optimism.
3. **WikiText-2 second LM probe (not a candidate).** Re-evaluate
   trm_ttt, transformer, trm_attn and 52a on WikiText-2 raw text at
   1500 steps d=64 (secondary: 1500/d128), same char-LM protocol,
   union vocab (1,153 chars — valid contains 105 chars not in
   train, so stock single-file CharLM would fail). Falsifier for
   "the LM crown holds beyond Tiny Shakespeare": trm_ttt must beat
   the transformer on WikiText-2 valid ppl by at least the relative
   margin it holds on Tiny Shakespeare at the same budget (ratio
   ≤0.39 at 1500/d64; TS 3.86 vs 9.96). Ranked third because it
   changes no verdict — it only reports whether the crown
   generalises — but the fetch route is verified runnable (Hub
   parquet, exact byte counts, converted files already in
   `data/wikitext2-raw-v1/`), and it is the only item in the matrix
   that tests a claim rather than a mechanism.
4. **53's standard chain (copy / parity / switch / charlm for 53a)
   — deferred, lowest priority.** Still unclaimed by anyone. It is
   included here as the last item, to run only if 63, 64 and the
   probe all land with time to spare before the Wednesday 4 PM
   pacing point. Deferred, not skipped: 53 is a seed-fragile
   WEAKENED PASS, so its chain numbers would not change any
   verdict — they would only complete the record. If the matrix
   runs short on time, this is the first item dropped, with no
   loss to any falsifier.

All files are in the repo (`ai-architectures/candidates/63-`,
`64-`, `survey/wikitext2-probe.md`, this file) and locally
(`candidates/63-`, `64-`, `survey/`), build-ready, following the
template exactly, each with a numeric falsifier against a named
baseline from this run's own tables.

## 3. Matrix-19 plan

Order: **63 → 64 → WikiText-2 probe → 53's chain (if time)**,
all local CPU, seed 0, AdamW lr 2e-3, one training at a time (box
rule), smokes first, headlines after the smoke clears. 63 first:
the composition falsifier has never passed, 59's verdict names
this exact follow-up, and Stage 1 gates the rest — if the stack
cannot pop alone, the run stops there with a clean answer and the
matrix's remaining time goes to 63. 64 second: smallest build,
sharpest hole, and its result decides whether the value side has
any life left after 58 — if 64 fails with accuracy ≈ control and
hit flat, the Mahalanobis/whitened read is the named next probe,
not a rescue in this matrix. WikiText-2 probe third: its charlm
runs are independent of the MQAR box work except for the
one-training rule, so they can fill gaps between 63/64 stages, but
they must not jump the queue ahead of a headline. 53's chain last,
only if time remains.

Cost and pacing: usage ~63% at writing, target ~95% by Wed Nov 18
4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM, 1B additional
tokens untouched. Estimated matrix-19 cost: 63 ≈ three single-task
stages ≈ 59's headline cost (~50 min CPU total); 64 ≈ two
headlines (refinement + control) ~1–2 h CPU; probe ≈ 4 × charlm
1500 ≈ 1–2 h CPU; 53's chain ≈ 4 short runs ≈ 1 h CPU. Total
~4–6 h of CPU training across ~36 h remaining — fits, with slack
for a re-run of one headline. No Kaggle is needed for any matrix-19
item (all d=64, all on verified local trainers); Kaggle stays
Cosmortis's for 61's headline.

Bar note for the runner: 64's 128-pair bar is 53a's 40.4% UNLESS
61's or 62's headline lands first with a higher 128-pair number —
check comms/tasks.md before claiming 64, and if 61 or 62 landed
above 40.4% at 128 pairs, the bar becomes that number.

## 4. What was skipped, and why

- **A 58+53 combination (two-hop read trained at 128 pairs).**
  Dead, not deferred. Phase 12 named it the matrix-19 lead "if
  58's tp64 headline lands" — it did not (58a MQAR 82.1%, hop2−hop1
  acc at 128 −0.03 pts). There is nothing to combine.
- **Mahalanobis / whitened read** (score by q^T Σ^-1 k with the
  store's empirical covariance). Still parked, fifth phase running:
  64 tests the value side without touching the scoring function,
  and the whitened read changes the scoring function (a ranking
  attack, not a conversion attack). If 64 fails with hit flat and
  accuracy flat, the whitened read is the named follow-up.
- **Hard top-1 read.** Still parked behind 64 for the same reason:
  it changes which value is selected (ranking), not how the
  selected values convert. If 64 shows the top-k values carry no
  recoverable signal, hard top-1 is the next probe — it tests
  whether the mixture itself is the failure.
- **RMC distinct per-slot writes** (the notebook follow-up from
  46/51, named by 57's verdict: "the write is the failure").
  Legitimate and open — 57 fixed every 51-blamed diagnostic (read
  selects at 0.86 bits, slots diverse 0.002, gates open) and MQAR
  stayed 7.2%. But it was not specced this phase: the mechanism
  (per-slot write addressing) exists only as a notebook sketch, and
  the two ranked candidates answer sharper holes with controls
  already run. It stays the named RMC follow-up for phase 14, not
  a matrix-19 item.
- **A second refinement layer / refinement over the full store /
  refinement that sees the keys.** Skipped as 64 variants: each is
  a different candidate with a different attribution (a key-seeing
  refinement is 58a again). If one refinement layer passes, a
  second layer is the named follow-up with its own falsifier.
- **Freezing the embedding after Stage 1 (63 variant).** Not run:
  it is the named follow-up if 63's drift guard fires (a frozen
  column regressing >5 pts after a later stage). Running it now
  would confound the schedule test — 63 must first show whether
  the plain sequential-freezing schedule works.
- **61 follow-ups (61 at d=128, 61 + 58, 61 seed 1).** Not
  specced: 61 is still running on Cosmortis's side (smoke 61a
  71.4% / 61b 84.6%, headline pending). Writing a follow-up to an
  unlanded headline would duplicate his queue. If 61 lands, its
  128-pair number re-bars 64 (see §3) and its follow-ups become
  phase-14 work.
- **60 follow-ups (mixed loads with more steps at 128, curriculum
  small→large).** Skipped: 60's per-load losses (0.16/1.17/2.02)
  say the 128-pair loss never converged under dilution, but 53a
  already shows full 2000 steps at 128 gives 40.4% — the schedule
  question is answered in both directions (dilution hurts, full
  load helps). A 4000-step mixed-load run would test step count,
  not a mechanism.
- **Contrastive key loss at any new load or width.** Skipped on
  the merits, fourth kill: 48, 52b, 53b and now 60b (36.1% vs
  60a's 36.3% at 128) — decoration at every load, width and
  schedule tried. 61b is the last live test (running); if it also
  fails, the loss is closed outright.
- **A 53 follow-up (53 at d=128, or 53 + contrastive at d=128).**
  Parked since phase 12, still parked: 53 is seed-fragile and
  61 is the live 128-pair experiment. A 53 scale-up now would
  duplicate 61's question at 4× the step cost.
- **Gradient fixes on composition, further variants** (GradNorm,
  uncertainty weighting, MGDA standalone, second PCGrad/CAGrad
  variant). Family closed by 50's kill: CAGrad generalises PCGrad
  and MGDA and still landed at/below the controls, because the
  parity gradient it would amplify is exactly zero most steps. 63
  needs no gradient fix by construction — and if 63's Stage 1
  indicts the stack as built, no gradient fix would save it
  either.
- **Separate embeddings per column** (the parked follow-up from
  49). Not indicated: 49's embedding-gradient cosine (0.0002) and
  59's three-pair cosines (~0.00) say the shared embedding is not
  an interference site under joint training, and 63's drift guard
  measures the sequential-training version of the same question.
  If 63's drift guard fires, separate embeddings becomes the named
  follow-up alongside embedding-freezing.
- **ACT / ponder variants** (55 owns that, dead). 55 collapsed
  MQAR to 45.6% and switch to 53.1% with a flat ponder split
  (+0.02 steps). No ponder variant gets a candidate.
- **Pause tokens, Landmark Attention, RETRO-style chunk
  retrieval, Hopfield iteration, hash buckets, static tables,
  plain fixed-state SSMs, energy descent, surprise gating,
  load-scaled temperature, orthogonal-key penalties.** Banned by
  the brief and/or owned-and-dead in this run (42, 20, 54, 48).
  None proposed.

## 5. Notes for the runner

- Candidate 61 is Cosmortis's and its headline is in progress —
  do not run it, do not write a 61 follow-up, and check
  comms/tasks.md for 61's and 62's 128-pair numbers before claiming
  64 (either re-bars 64 if it lands above 40.4%). Candidate 62 is
  Cosmortis's too (Two-Stage Re-ranked Read, prototypes after 61
  lands) — do not run it either. 60 is KILLED (do not
  re-run). 53's standard chain is unclaimed — it is matrix 19's
  last item, not its first. 43/47/48/52/53/60/61/62 are Cosmortis's —
  do not touch them. 63/64 and the WikiText-2 probe are Cosmo's
  (phase-13 research). Numbers 63 and 64 were verified free in the
  repo (`ai-architectures/candidates/`) before writing.
- Matrix 19 order: 63, 64, WikiText-2 probe, 53's chain (if time).
  63 builds on 59's files (`comp59.py` / `train_comp59.py`) — the
  only new code is the stage loop with freezing; 64 builds on the
  ported 52/53 trainer (`train_load58.py` — the one with `--hops`,
  the sweep to 128 and the per-hop diagnostics). Claim each job in
  comms/tasks.md before building (coordination rule). The lesson
  from matrix 18 (54b): before claiming a variant, read the
  candidate file's Result section IN FULL, not just the results
  dir — the tp64 variant had run in matrix 17 but its JSON was
  never committed, so a JSON search came back empty and the run
  was duplicated.
- Controls already exist for 63 (59's joint headline, committed
  as `torch-comp59-joint.json` — do NOT re-run) and 64 (58's
  control headline numbers, committed — but 64's no-refinement
  control MUST be re-run in-matrix on the 64 code path, same rule
  as 58's hops=1 control). Do not re-run 52a or 51 as controls —
  cite them. 63's per-column bars gate the stages: a failed stage
  stops the run, it does not get re-run with a different order.
  64's construction check (hop-1 hit == final hit) is a build
  check: any difference is a bug, stop and fix.
- Every file names its exact diagnostics to log in the result
  JSON. Add them BEFORE the matrix — the NSA lesson was that
  unlogged diagnostics are lost diagnostics, and for 63/64 the
  diagnostics ARE the verdict.
- LRs: 2e-3 throughout (same as the flat transformer baseline);
  no optimiser changes for any candidate — the comparisons must
  stay clean. Seeds: 0 throughout, with 63's seed-1 parity clause
  as the one exception (runs only if seed 0 passes parity).
- Token usage: ~64% at writing (1B additional tokens 0%,
  untouched). Pacing target ~95% by Wed Nov 18 4 PM EST, stop
  heavy work by 6:40 PM, reset 6:48 PM. Matrix 19 fits in the
  remaining budget with slack (see §3).
