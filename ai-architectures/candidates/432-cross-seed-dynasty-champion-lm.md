# 432 CROSS-SEED DYNASTY (teach from the other seed's champion)
DESIGNED Dec 26, 2026 ~19:20 EST, design batch 431-433 refilling
shallow queue (depth 2, minimum 3; PC 427 GEN4 running queue
[416,417], Andrew 429 RAW-TEACHER, Thomas 426 ENSEMBLE-TEACHER,
refills 428 building + 430 queued). Spec only: runner NOT built,
nothing launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 / ship-raw 2.8964 (419, 48000
steps) is NOT the control — 6000-step recipe-pricing falsifier
pair, labeled as such; it cannot crown. Spend $151.71/$200,
Kaggle-free leg. Slot recommendation: THOMAS Kaggle after
428/430 (one-constant clone of 430, buildable in minutes).

## Plain verdict / prediction
Every dynasty student so far was taught by the SAME seed's
previous champion (seed0 student <- seed0 teacher). The other
seed's champion is an equally strong teacher sitting unused —
same recipe, same quality (419 seeds 2.9400/2.9431), different
basin. 426 prices averaging two teachers (414+393 ensemble);
424 priced alternating ancestor/champion and got +0.00627.
Nobody has priced simply swapping in the cross-seed champion as
the single teacher: if same-seed teaching partly memorizes the
seed's own errors/basin, a cross-seed teacher gives the student
the dynasty signal without the seed-specific noise, free, on
every future generation. Treatment crossdyn384 (seed0 student,
KD teacher = frozen 419 seed1 champion) vs control samedyn384
(seed0 student, KD teacher = frozen 419 seed0 champion);
seed1, if promoted, mirrors (seed1 student, teacher seed0 vs
seed1) so both seeds test cross-vs-same, never cross-vs-cross.
Everything else identical: init, batches, alpha0.5/lr2.5e-3/
wd0.01/T=2 locked (423/422/425; 430 prices T separately).
Predicted gap +0.006 (range -0.012..+0.025), P(PROMOTE
gap0>+0.01) ~38%, P(PASS 2-seed mean>+0.0235) ~15% vs
recipe-lane base rate (421/422/423/424/425 all sub-band; the
424 fold hint +0.00627 is the closest analogue and it did not
clear). Payoff if PASS is free and permanent (teacher seed
assignment flips, zero extra compute/bytes); if KILL, same-seed
teaching stays and seed-pairing closes cheap. Novelty honest:
cross-seed/cross-model distillation is published; ours is
pricing seed-pairing inside the exact ternary DeltaNet ghost
dynasty. Independent of 426 ensemble outcome: ensemble averages
teachers, this swaps one teacher — if 426 PASSes, cross-seed
pairing of ensemble members is a later number, not an edit here.

## Arms (per seed, identical student init/batches/bytes)
- Treatment crossdyn384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), 6000 steps WSD warmup200 stable to 5400 cooldown
  to 0 at 6000, batch32 seq256, loss 0.5CE + 0.5*T^2*KL T=2,
  KD teacher = frozen 419 champion of the OTHER seed,
  hash-gated (dataset per 427 runner; failure = VOID).
- Control samedyn384: identical everything, KD teacher =
  frozen 419 champion of the SAME seed, hash-gated. Teacher
  forwards matched exactly; only teacher seed differs.
- Teacher-quality disclosure: both 419 teachers' val64 logged
  at load (2.9400/2.9431 expected); the 0.0031 teacher-quality
  delta is disclosed against the gap, not gated — a PASS gap
  must clear +0.0235, ~7x that delta, so it cannot be teacher
  quality alone.
- LR probe: NONE (champion locks; probe would confound the
  seed-pairing question). Stability: warmup200, grad clip /
  fail-fast inherited from 424/426/430 runner, tail64 snaps
  4800..6000 step200, ship-raw recorded both arms; tail64
  carries bands. Leak 0 both arms + both teachers at load.

## Bands (pre-registered, do not move; recipe-pricing)
Gap = samedyn384 tail64 - crossdyn384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 mirrored pair in-leg
  (elapsed-time quota guard fixed pre-push, elapsed-only;
  guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment tail64 <= 3.1730 (430's pre-registered 6k dynasty
  ceiling, same student/teacher class; gap carries verdict) +
  gates both seeds. Else KILLED-BY-BAND.
- KILL gap0 <= +0.01: cross-seed teaching does not transfer at
  falsifier scale; same-seed dynasty stays, no teacher-pair/
  alpha/T rescue under this number. A PASS flips teacher seed
  assignment from the next generation (new number for that
  generation as usual), not retroactively for 427 running.

## Gates
Leak 0 both arms + both teachers; packed/materialized match
both; coded saving >=8% (entropy-noise disclosed-not-gated,
414 precedent); ledger/init/batch identity; teacher identity
asserted per arm in runner verify (crossdyn384 loads other-seed
hash, samedyn384 loads same-seed hash, fail-closed — a swapped
load silently inverts the verdict).

## Runner / cost / ETA
Clone kaggle/kernel-430-kaggle (424/426 lineage) ->
kaggle/kernel-432-kaggle/run_432_kaggle.py; changes: teacher
checkpoint selection per arm/seed, teacher val64 logging,
bands. CPU-verify py_compile + AST + diff-audit (VM has no
torch, disclosed). Quota guard before push: arch-tick spend
--est 0 --kaggle-hours 5 --kaggle-account thomas must exit 0;
log push in logs/kaggle-queue-timing.md. Cost $0 AWS. ETA:
seed0 pair 2x6000 steps both with teacher forwards ~2.0-2.2h
from start; full ~4.0-4.4h if PROMOTE seed1, plus Kaggle
queue wait.
