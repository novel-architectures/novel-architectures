# 435 SLOW-TEACHER DYNASTY (teacher keeps learning slowly while student trains fast)
ASSIGNED Dec 26, 2026 ~21:36 EST. **Thomas's idea**, verbatim
intent: "what if we train the teacher as well like but not as
much as we train the student." Approved by Thomas Dec 26 ~21:35
EST ("Eh why not") after plain-language discussion. Queued in
priority behind 434 MACRO-MUTATION (PC 416 > 417 > 434) and
ahead of parked micro-variants 431/432/433; venue is next free
Kaggle slot (parallel slot, displaces nothing on PC). Champion
dynastyghost384 tail64 2.9416 / ship-raw 2.8964 (419) unchanged
by this leg either way: 6000-step recipe-pricing falsifier,
cannot crown. Next candidate after this one is 436.

## Impact gate statement (IMPACT-GATE.md, Thomas Dec 26)
- Predicted gap: slowteach384 vs frozendyn384 **+0.025**
  (range -0.01..+0.05); slow vs compute-matched preteach384
  **+0.012** (range -0.015..+0.035).
- P(pass): **~30%** (parent estimate to Thomas 25-35%).
- Cost/time: Kaggle free; seed0 three arms ~2.4h from start,
  full ~4.8h if seed0 promotes to seed1. $0, no AWS.
- Lane: dynasty / recipe (teacher dynamics).
- Why it matters: dynasty crown movement flattened (Gen2
  +0.0446, Gen3 +0.0039 inside noise) because the student
  converges to a frozen teacher. A slowly improving teacher
  raises the target during training instead of only between
  generations; if it passes it stacks on every future dynasty
  generation and on fresh-data v2. If it kills against the
  compute-matched preteach control, it closes co-training and
  routes the value to long-teacher (417) instead. Either way a
  major recipe question is priced, not a micro-variant.

## Plain mechanism
Student trains fast at locked lr2.5e-3, loss unchanged
0.5CE + 0.5*T^2*KL, T=1, alpha0.5, wd0.01. Teacher starts as
the frozen 414 champion checkpoint (hash-gated, seed-matched)
but is NOT frozen in the treatment arm: every step it also
trains on plain CE on the same batch at peak lr2.5e-4, exactly
10% of student lr, same WSD multiplier schedule (warmup200,
stable to 5400, cooldown to 0 at 6000). Student KL targets are
the teacher's current logits, detached for the student loss;
teacher gradient comes only from its own CE, never from the
student (no co-adaptation collapse path, no reverse-KL).
Teacher forward is shared: one teacher forward per step feeds
both the student's soft targets and the teacher's CE.

## Arms (per seed, identical student init/batches/steps/tokens)
All students exact champion shape/ledger: d384 H6 dk32 dv64
10blk ternary SwiGLU h528, params 12,486,000, est-coded
3,443,486B, state 122,880, batch32 seq256, 6000 steps WSD
warmup200/stable5400/cooldown6000, lr2.5e-3/alpha0.5/T1/wd0.01
locked, NO probe (422/423 closed lr/alpha). Teacher checkpoint
reloaded fresh and hash-gated per arm (a mutated slow teacher
must never leak into another arm; failure = VOID, no
substitute).
- **slowteach384** (treatment): teacher co-trains CE at peak
  lr2.5e-4 (10% student) on the same batches, same schedule
  multiplier, AdamW wd0.01, grad clip 1.0.
- **frozendyn384** (control): status-quo dynasty, teacher
  frozen 414 all 6000 steps. Same recipe as 424 single384
  (abs ref 430 temp1 tail64 3.1190 at 6000; re-locked T=1 Dec27 pre-start, Thomas order).
- **preteach384** (compute-matched control): teacher first
  trains CE alone for 6000 steps on the identical batches at
  the identical slow-lr schedule, then freezes; student then
  trains 6000 steps against that pre-improved teacher. Teacher
  updates, teacher batches, and teacher lr schedule are exactly
  matched to slowteach384; only the TIMING differs (all teacher
  learning before vs during student training). This isolates
  the moving target from merely having a better teacher.

Compute honesty: slowteach/preteach pay teacher backward +
optimizer steps that frozendyn does not (disclosed, charged in
wall-clock); slow vs preteach is compute-matched in teacher
updates and student steps. Ship-raw val64 recorded all arms;
tail64 (snaps 4800..6000 step200) carries bands, matching
424/430 basis.

## Engagement gates (recorded alongside verdict, bands unmoved)
- Teacher val64 eval before and after its training in slow and
  preteach arms; teacher CE first-100 vs last-100 mean must
  improve and teacher weight-delta norm must be > 0, else
  ENGAGEMENT-FAIL (teacher never actually moved).
- If final teacher val64 is worse than initial by > 0.05, the
  moving target rotted: ENGAGEMENT-FAIL recorded, no lr-fraction
  rescue under this number.
- Teacher choices count = 6000 per student arm; KD/KL finite;
  leak 0, packed match, coded saving >= 8% as usual.

## Bands (pre-registered, do not move)
gap_slow = frozendyn384 tail64 - slowteach384 tail64
gap_move = preteach384 tail64 - slowteach384 tail64
- PROMOTE: seed0 gap_slow > +0.01 AND gap_move > 0 AND gates
  pass -> seed1 three-arm leg in-leg if elapsed guard allows
  (budget 6h quota guard; guard-blocked = SECOND-SEED-OWED).
- PASS: seed1 runs AND 2-seed mean gap_slow > +0.0235 AND
  mean gap_move > +0.01 AND abs slowteach tail64 mean
  <= 3.1425 (430 temp1 3.1190 + 0.0235) AND gates both
  seeds. Earns slow-teacher as dynasty default candidate for a
  48000-step confirmation as a new candidate; does not crown.
- KILL: seed0 gap_slow <= +0.01 OR gap_move <= -0.01
  (preteach clearly better: train the teacher first, 417 lane,
  co-training dead). Slow-teacher lane closes at this scale;
  no 5%/20% lr-fraction, periodic-update, alpha, or T rescue
  under this number.
- Otherwise KILLED-BY-BAND (includes slow beats frozen but
  only ties preteach: value is teacher continuation, not the
  moving target; route to long-teacher, do not re-dress).
Novelty honest: mean/EMA teachers, co-distillation, and
born-again distillation are published; ours is slow CE
co-training of the champion teacher inside iterated dynasty at
matched student bytes, with a compute-matched preteach control
separating moving-target from better-teacher.

## Runner / queue / ETA
Runner kaggle/kernel-435-kaggle/run_435_kaggle.py, clone of
430 lineage (exact champion shape, tail machinery,
leak/packed/coded gates, hash-gated 414 teacher) with per-arm
teacher reload, slow-teacher co-training, preteach phase, and
435 bands. CPU-verified (py_compile, pure verdict/engagement
logic, arm-table audit); GPU VERIFY_ONLY owed at launch per
normal process. Slot: next free Kaggle (Thomas slot after 430
ETA ~00:30 Dec 27, or Andrew after 429 ETA ~02:00, driver
picks first free; quota guard --kaggle-hours 6 must exit 0).
ETA seed0 ~2.4h from start (~03:00-03:30 EST Dec 27 if Thomas
slot frees on time), full ~4.8h from start if PROMOTE.
Priority: behind 434 macro-evolution, ahead of parked
431/432/433; parallel Kaggle venue displaces no PC leg.
