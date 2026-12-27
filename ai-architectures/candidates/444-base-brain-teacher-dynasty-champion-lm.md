# 444 BASE-BRAIN TEACHER (slow base digests the world, fast student speaks)
ASSIGNED Dec 26, 2026 ~23:57 EST. **Thomas's idea**, evolved
in plain-language discussion Dec 26 evening: train the teacher
too but slower than the student; make a model specifically for
teaching; cap teacher learning rate around 20% so it can
comprehend what it is fed and feed it back in a way that makes
sense, like human teachers trained to teach new material; teacher
as the base of the brain, model/output part on top; whenever the
teacher improves the model, the improved model replaces the
teacher. Thomas approved write-up ("Sure", Dec 26 23:56 EST).

**EMA UPDATE Dec 27 00:02 EST:** Thomas chose option 1, EMA
teacher, as best: shared body, teacher is slow average copy,
extra packed copy ~3.44MB, vessel-light. Treatment below is
now EMA-base, not a separate heavy teacher model.

Champion dynastyghost384 tail64 2.9416 / ship-raw 2.8964 (419)
unchanged by this leg either way: 6000-step falsifier, cannot
crown. Queued in priority immediately behind 435 SLOW-TEACHER
(its 10% same-batch falsifier) and sharing corpus prep with 436
FRESH-DYNASTY V2; ahead of parked micro-variants 431/432/433.
Next candidate after this one is 445.

## Impact gate statement (IMPACT-GATE.md, Thomas Dec 26)
- Predicted gap: basebrain384 vs frozendyn384 **+0.030**
  (range -0.02..+0.07); basebrain vs slow20 control **+0.015**
  (range -0.02..+0.04).
- P(pass): **~25%**.
- Cost/time: Kaggle free; seed0 four arms ~3.5-4h from start
  (teacher digest forwards/backwards disclosed), full ~7-8h if
  seed0 promotes. Corpus prep shared with 436 (CPU 2-4h, once).
  $0, no AWS.
- Lane: dynasty / data / vessel architecture (two-speed mind).
- Why it matters: dynasty flattened (Gen2 crown move +0.0446,
  Gen3 +0.0039 inside noise) and fresh data died unfiltered at
  the 428 corpus gate (+0.1734 vs +0.15 gate). Base-brain attacks
  both cages at once: a slow teacher base digests fresh,
  off-distribution material and re-teaches it in the student's
  own distribution, and the replacement gate turns dynasty from
  separate generations into a living loop the vessel can run in
  the background (~5% of one core, potato profile). If it passes
  it stacks on 435/436 and is the vessel's lifelong-learning
  organ. If it kills against the slow20 control, digest/translate
  adds nothing over slow co-training and the lane closes cleanly.
  Either way a major question is priced, not a micro-variant.

## Plain mechanism (human version)
Two speeds, one mind. The teacher is the base of the brain:
deep, slow, stable, does not talk directly. It learns new
material at a capped 20% of the student's learning rate, slow
enough to comprehend and digest it instead of cramming noise.
The student is the output surface: fast, small, cheap, talks and
predicts in real time, learns at full rate from the teacher's
digested lessons (soft targets: the whole pattern of what makes
sense, not just the one right answer).

Fresh data enters through the teacher, never raw into the
student. Raw fresh text is messy and off-distribution (428
proved it). The base absorbs that mess slowly, then re-teaches
it to the student in the student's own language, paced to the
student, annealed back to WikiText-2 at the end so the final
model is judged on home turf.

Replacement gate: when the student beats the teacher on fair
held-out tests (valH, never val64, never training data), the
student graduates and becomes the new base teacher; a fresh
student starts under it. The loop continues for the life of the
vessel: world in, base digests slowly, student learns fast,
student graduates, repeat. A school that lives on the owner's PC.

## Relation to 435 and 436 (why separate, not folded)
- 435 prices slow co-training alone: 10% lr, same WT2 batches,
  frozen vs slow vs preteach controls. It does not test fresh
  data, digest/translate, 20% cap, or replacement.
- 436 prices teacher-filtered fresh data with a frozen teacher.
  It does not test a learning base or replacement.
- 444 is the combination plus the replacement gate. Folding it
  into 435 would confound three variables and break 435's locked
  bands (no lr-fraction rescue under that number). Separate
  candidate, queued behind 435 so 435's verdict informs 444's
  build (if 435 kills co-training outright, driver re-specs or
  parks 444 before spending GPU).

## Arms (per seed, identical student init/steps/tokens/bytes)
All students exact champion shape/ledger: d384 H6 dk32 dv64
10blk ternary SwiGLU h528, params 12,486,000, est-coded
3,443,486B, state 122,880, batch32 seq256, 6000 steps WSD
warmup200/stable5400/cooldown6000, student lr2.5e-3/alpha0.5/
T1/wd0.01 locked, NO probe. Teacher starts as frozen 414
champion checkpoint, hash-gated, reloaded fresh per arm (a
mutated base must never leak into another arm; failure = VOID).
Student loss 0.5CE + 0.5*T^2*KL, T=1, targets detached;
teacher gradient only from its own CE, never from the student
(no co-adaptation collapse path).
- **emabase384** (treatment, Thomas option 1): base starts as
  414 champion copy, then every step EMA-pulled toward student
  weights: base = 0.9995*base + 0.0005*student (timescale
  ~2000 steps, disclosed, frozen before run), plus digest CE at
  peak lr5.0e-4, exactly 20% of student lr, on a digest stream:
  teacher-filtered fresh spans (436 corpus, only spans teacher
  ppl within pre-registered gate, 13-word decontam 0 hits,
  frozen hash) mixed with WT2, fresh fraction annealed
  0.50 -> 0.00 over the run, WT2-only cooldown last 20%.
  Student trains on WT2 batches with soft targets from the
  current base, plus teacher-labelled fresh spans at the same
  annealed fraction (student never sees unfiltered fresh text).
  Replacement gate checked at step 3000 and 6000 on valH:
  if student valH beats base valH by > +0.01, base is replaced
  by a frozen copy of the student for the remainder (recorded,
  disclosed; at most one replacement in the falsifier).
- **slow20dyn384** (control): identical to emabase except no EMA pull,
  teacher digest stream is WT2 only (no fresh data) and no
  replacement. Isolates digest/translate + fresh + replacement
  from merely running the teacher at 20%.
- **emaonly384** (control): EMA pull toward student exactly as
  emabase, WT2 only, no fresh digest CE, no replacement.
  Isolates EMA shared-body effect from digest/translate.
- **frozendyn384** (control): status-quo frozen 414 teacher,
  WT2 only, 430 temp1 recipe / 435 control.
  (If 435 seed0 already ran frozendyn384 on identical
  init/batches, driver may reuse that arm's numbers in-leg
  disclosed, or rerun; bands use in-leg values either way.)

Compute honesty: basebrain/slow20 pay teacher backward +
optimizer steps and fresh-span forwards that frozen does not
(disclosed, charged in wall-clock); student steps/tokens/bytes
matched all arms. Ship-raw val64 recorded; tail64 (snaps
4800..6000 step200) carries bands, matching 424/435 basis.
valH is replacement-gate only, never a band metric, to avoid
adaptive overfit to the headline eval.

## Vessel deployment (EMA, Thomas option 1)
Student ships as champion packed artifact ~3.44MB. Base is one
extra packed EMA copy ~3.44MB on disk, mmap'd, resident only
during background learning; no second architecture, no heavy
teacher. Foreground inference uses student only, potato budget
unchanged. Background: base digest CE at 20% lr on filtered
fresh/owner data, EMA pull toward student, replacement gate on
valH, rollback copy retained. Total vessel model storage
~6.9MB plus paged memory, still potato-class.

## Echo-chamber risks and gates (recorded, bands unmoved)
The failure mode Thomas's design must survive: base and student
reinforcing each other's mistakes in a closed loop, polishing
their own errors until both drift off the real distribution.
- Replacement only on held-out valH win > +0.01, never on
  agreement with the teacher or training loss. Agreement is
  not improvement.
- Fresh real data must keep entering through the base; a
  WT2-only closed loop is slow20 control, not the vessel design.
- Teacher rot gate: if base val64 worsens vs initial by
  > 0.05, ENGAGEMENT-FAIL recorded, no lr-fraction rescue.
- Teacher engagement: base CE first-100 vs last-100 on digest
  stream must improve and weight-delta norm > 0, else
  ENGAGEMENT-FAIL (base never actually digested anything).
- Corpus gate pre-registered before student steps (436 gate):
  if filtered fresh sample still fails teacher-ppl gate, leg
  dies at corpus gate with zero student steps, like 428, and
  that is a corpus verdict, not a base-brain verdict.
- Leak 0, packed match, coded saving >= 8%, KD/KL finite,
  teacher choices = 6000 per student arm, as usual.
- Vessel deployment risks (not priced by this falsifier,
  recorded for the design): background learning must respect
  potato budgets (1 thread, 5% of one core sustained, pause on
  foreground game/thermal/battery), owner corrections enter
  through the base with provenance (442), and every replacement
  is logged/auditable with rollback to the previous base.

## Bands (pre-registered, do not move)
gap_base = frozendyn384 tail64 - emabase384 tail64
gap_digest = slow20dyn384 tail64 - emabase384 tail64
gap_ema = emaonly384 tail64 - emabase384 tail64
- PROMOTE: seed0 gap_base > +0.01 AND gap_digest > 0 AND
  gates pass -> seed1 four-arm leg if elapsed/quota guard
  allows (else SECOND-SEED-OWED).
- PASS: seed1 runs AND 2-seed mean gap_base > +0.0235 AND
  mean gap_digest > +0.01 AND abs emabase tail64 mean
  <= 3.1425 (430 temp1 3.1190 + 0.0235) AND gates both
  seeds. Earns a 48000-step confirmation as a new candidate
  (base-brain dynasty at horizon, replacement gate live);
  does not crown.
- KILL: seed0 gap_base <= +0.01 OR gap_digest <= -0.01
  (digest/translate clearly worse than slow WT2 co-training).
  Base-brain lane closes at this scale; no 10%/30% cap,
  mixture-ratio, or replacement-threshold rescue under this
  number.
- Otherwise KILLED-BY-BAND (includes base beats frozen but
  only ties slow20: value is slow teacher, already priced by
  435; route there, do not re-dress).
Novelty honest: distillation, mean/EMA teachers, co-distillation,
curriculum learning, and born-again generations are published;
ours is the two-speed base/output split with a 20%-capped
digest/translate base, fresh data entering only through the
base, and a held-out replacement gate, inside iterated dynasty
at matched student bytes, aimed at a lifelong on-device vessel.

## Runner / queue / ETA
Runner not built yet: clone 435 kernel lineage (per-arm teacher
reload, slow co-training, tail machinery, leak/packed/coded
gates) + 436 filtered-fresh corpus/digest stream + valH
replacement gate. Build/VERIFY owed before launch; GPU
VERIFY_ONLY at launch per normal process. Queue priority
immediately behind 435 SLOW-TEACHER, sharing 436 corpus prep,
ahead of parked 431/432/433; venue next free Kaggle slot after
435 (driver picks, quota guard must exit 0). ETA seed0
~2.5-3h from start, full ~7-8h if PROMOTE, plus corpus prep
if 436 prep has not already landed. If 435 kills co-training
against preteach, driver re-specs or parks 444 before build.
