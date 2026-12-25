# 417 LONG-TEACHER x HORIZON GHOST (teach512 trained 4x longer, student at champion horizon)
DESIGNED Dec 25, 2026 ~16:20 EST, design batch 415-417 behind
414 DYNASTY GEN2 (training) > 399 on the PC local queue. Driver
assigns/queues; spec only, runner NOT built, nothing launched.
Champion xxxlongghost384 tail64 2.9901 (392, 48000 steps; raw
final 2.9561). Next candidate after this batch is 418.

## Plain verdict / prediction
Distillation is the other paying lane: 345 teacher ghost
+0.05311, 393 dynasty (better teacher, same shape) +0.02816
at 24000. But the teacher itself has never been horizon-scaled:
teach512 still trains only 3000 steps (tail64 3.1911 in 361)
while the student now trains 48000 — the student out-trains
its teacher 16:1. 361 closed teacher SIZE (teach768 at 3000
steps: student gap -0.00079, capacity bottleneck), not teacher
HORIZON. This leg prices teach512 at 12000 steps as the KD
source for a 48000-step student vs the champion 3000-step
teacher, student side identical. Predicted gap +0.015,
P(PASS) ~25%. Named risks: 361's bottleneck read may generalize
(student cannot absorb a better teacher at this shape), and
dynasty already shows the best teacher is a champion-shape
checkpoint, which 414 is testing — if 414 PASSes, this leg's
value drops to pricing the non-dynasty fallback. Novelty
honest: KD is published; ours is teacher-horizon pricing at
matched student bytes in the ghost shape.

## Teacher-quality gate FIRST (cheap, ~0.5h, seed0)
Train teach512-long (12000 steps) and teach512 (3000 steps,
champion recipe) seed0 before any student step. Gate:
PROCEED only if long teacher tail64 beats short teacher by
> +0.03 (a teacher that is not clearly better cannot teach
better; 361's teach768 beat teach512 by +0.0343 and still
moved the student -0.00079, so +0.03 is a floor, not a
promise). Gate fail = TEACHER-GATE-KILL, student leg NOT
spent, no intermediate teacher lengths (6000/24000) or teacher
lr variants under this number. Teacher numbers are gate-only.

## Arms (per seed, identical student batches across arms)
- Treatment: longteachghost384, exact champion shape/ledger,
  fresh init, 48000 steps, WSD warmup1600 stable to 43200
  linear cooldown to 0 at 48000, KD 0.5CE + 0.5*T^2*KL T=2
  from teach512 trained 12000 steps in-leg per seed
  (discarded, not stored; teacher schedule WSD warmup400
  stable to 10800 cooldown to 0 at 12000, champion teacher
  recipe scaled, nothing else changed).
- Control: xxxlongghost384, exact 392 recipe, 48000 steps,
  same WSD, KD identical except teacher is teach512 at 3000
  steps in-leg per seed (discarded), abs reference 2.9901.
- BOTH arms: same student lr probe grid {0.625, 1.25, 2.5}e-3
  x400 on seed0, each on its own teacher's soft targets,
  winner locked per arm for both seeds, no extension/edge/
  re-probe. Teacher lr inherited champion recipe both arms,
  not probed (teacher horizon is the only teacher variable).
- Ship-raw primary per 397: raw final val64 deployment readout
  both arms; tail64 (7 tail snaps 38400..48000) carries band
  arithmetic, matching champion basis. Raw/tail disagreement
  reported as-is, no tail-average rescue wording.

## Shape / byte ledger (audited, asserted in runner)
Exact champion student both arms: d384, 10blk, params
12,486,000, state S 122,880, est-coded 3,443,486B vs cap
3,442,470B, entropy-noise disclosure as 379/385/393/414,
coded saving >=8% gated. Teacher not stored either arm
(12000-step teacher discarded like the 3000-step one).
Actual coded bytes measured; leak 0, packed/materialized
match (0.005), coder roundtrip.

## Bands (pre-registered, do not move)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.0136 (2.9901 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Crown only if treatment tail64 < 2.9901 (champion
  xxxlongghost384). Ship-raw alongside, never substituted
  for the crown basis after the fact.
- No rescue: no teacher length/size/lr, KD temperature/weight,
  or dynasty-teacher substitution under this number. If 414
  PASSes first, driver may deprioritize (not re-spec) this leg.

## Gates
Leak 0 both arms (teacher forward causal, same stream);
packed/materialized match; coded saving >=8%; stored ledger
identity; student batch/init identity per seed; teacher
step-count assert (12000 vs 3000 logged, schedule endpoints);
engagement: KD KL term logged, non-trivial (>0.01 mean first
1000 student steps) or ENGAGEMENT-FAIL alongside band verdict;
heartbeat wired; NaN/state-norm fail-fast guards as 392.
Shuffled-scale collapse recorded-not-gated per 397 precedent.

## Compute disclosure
Student tokens/steps matched exactly (48000 both arms).
Teacher compute UNMATCHED and disclosed: treatment teacher
12000 steps vs control 3000 per seed, both discarded, zero
stored bytes either way; inference identical to champion.
A PASS prices teacher horizon as a recipe input, not a
compute-matched student gain.

## Cost / ETA
PC slot only, $0. Teacher gate ~0.5h seed0. Full leg per seed
teach12000/3000 + probes (seed0 only, 2x1200) + 48000 + 48000
student steps with teacher forwards: seed0 ETA ~4-5h, full
two-seed ~8-10h PC. Queue behind 399/414 (and 415 falsifier);
local queue chains it, never started by hand.

## Runner
kaggle/kernel-417-pc/ cloned from run_392.py lineage with
BatchStream(48000), teacher-length switch, teacher-quality
gate fail-closed before student stage, both-arm student lr
probe. VERIFY_ONLY asserts ledger, teacher schedules/step
counts, smoke KD step finite.
