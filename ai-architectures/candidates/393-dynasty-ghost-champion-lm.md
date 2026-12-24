# 393 DYNASTY GHOST (the champion teaches its own successor)
DESIGNED Dec 24, 2026 ~14:12 EST, queue refill behind 390 > 391.
Spec only: NOT launched, runner NOT built, slots.json untouched.
Source: DESIGN-big-hunt-2026-12-23.md #3 DYNASTY GHOST,
unnumbered until now; driver exemption noted there (recipe axis
like horizon, not a KD-schedule tweak) is granted by numbering
it here. Champion xxlongghost384 tail64 3.0272 (385 PASS,
24000 steps, cap 3,442,470B, ~0.027 from under 3.0). Student
already beats its teacher: champion 3.0272 vs teach512 ~3.19.
Horizon only lane paying; mechanism add-ons 0-for-8; storage
0-for-2. Kaggle parked to Dec 26, AWS $150.4/$200 reserve.

## Plain verdict / prediction
Generation 1 of iterated born-again distillation: a fresh
champion-shape student trained 24000 steps with KD from the
frozen champion itself (same shape, better teacher than
teach512, zero extra stored bytes) vs control trained 24000
steps with standard teach512 KD in-leg. If the better teacher
pays, every future generation starts from a better teacher for
free and the gains compound with horizon — that compounding is
the world-shaking claim, and generation 1 is its cheap test.
Predicted gap +0.025 (range 0.00..+0.05), P(PASS) ~40%,
P(abs < 3.0) ~35%. Named risk: 363 ensemble-teacher seed0
+0.019 shows teacher quality pays something but sub-band at
3000 steps; at 24000 steps with a 0.16-better teacher the
effect should be larger, priced into 40% not higher.
Novelty honest: born-again networks / self-distillation is a
published core; ours is iterated dynasty inside the pure
DeltaNet ghost shape where the student already beats the
teacher, at matched stored bytes. Not an invention claim.

## Arms (per seed, identical batches across student arms)
- Control: xxlongghost384 exact 385 recipe, 24000 steps,
  WSD warmup800, lr1.25e-3, KD 0.5CE + 0.5*T^2*KL T=2 from
  teach512 (3000 steps in-leg per seed, discarded), abs
  reference 3.0272.
- Treatment: dynastyghost384, exact champion shape/ledger,
  fresh init (NOT warm-started from champion weights — fresh
  init is the born-again mechanism), 24000 steps, identical
  WSD/lr/batch stream as control, KD identical except teacher
  is the frozen 385 champion checkpoint (seed-matched where
  available: champion seed0 teaches treatment seed0).
- Teacher compute disclosed both ways: control teacher 3000
  steps in-leg; treatment teacher sunk cost (385 leg) reused,
  zero marginal teacher training, forward-only KD cost same
  as control. Checkpoint provenance (file, hash, seed) gated
  in summary; if champion checkpoint is unavailable/corrupt,
  leg does not launch under this number (no teach512 fallback
  relabeled as dynasty).
- Candidate-only lr probe {0.625, 1.25, 2.5}e-3 x400 treatment
  only; control lr inherited. Stability review: same-shape
  teacher soft targets are lower-entropy than teach512;
  KD loss scale logged first 400 steps, NaN/state-norm
  fail-fast guards as 385. No temperature rescue if targets
  are too sharp — that is a result, recorded.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B,
entropy-noise disclosure as 379/385, coded saving >=8% gated.
Teacher not stored either arm. Actual coded bytes measured;
leak 0, packed/materialized match (0.005), coder roundtrip.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507
  (3.0272 + 0.0235) AND gates both seeds. Crown only abs
  < 3.0272; under-3.0 reported as headline readout.
- DYNASTY READOUT: mean gap > +0.0235 earns generation 2 as a
  NEW candidate number (treatment checkpoint teaches next
  fresh student, optionally at 48000 steps stacked with 392);
  mean +0.01..+0.0235 = killed-by-band, dynasty does not
  compound, no generation 2.
- KILL seed0 gap0 < -0.01.
- No rescue: no temperature/KD-weight/warm-start/teacher-mix
  (champion+teach512 blend) variants under this number.

## Gates
Leak 0 both arms (teacher forward is causal, same stream);
packed/materialized match; stored <= cap + disclosure;
batch/init identity per seed; fresh-init proof (treatment init
hash != champion weight hash, recorded); teacher checkpoint
hash recorded; VERIFY_ONLY first; heartbeat wired. Engagement:
KD KL term magnitude logged, must be non-trivial (>0.01 mean
over first 1000 steps) or verdict recorded ENGAGEMENT-FAIL
alongside band verdict.

## Compute disclosure
Student tokens/steps matched exactly (24000 both arms) — this
is the compute-matched recipe test 392 is not. Teacher compute
differs as disclosed above; inference identical to champion.

## Cost / ETA
PC slot only, $0. Seed0 units ~ teach3000 (control only) +
24000 + 24000 ~ 51,000 step-units, ETA ~1.8-2.2h seed0,
full two-seed ~3.6-4.4h. Shorter than 392; good PC filler.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc into kaggle/kernel-393-pc/. New
code: load frozen champion checkpoint as KD teacher, fresh-init
assert, checkpoint hash gate, KL engagement logging. VERIFY_ONLY
asserts ledger, teacher loads, init != teacher weights, smoke
KD step finite. Driver confirms champion checkpoint path on PC
before build; if only coded stream survives, dequantized-teacher
variant needs a new number, not a silent swap.

## Driver action owed
Build runner while 390/391 train, queue 390 > 391 > 392 > 393
> 394 (393 may jump 392 on a short PC window, recorded).
Nothing launched by this spec; slots.json is the driver's alone.
