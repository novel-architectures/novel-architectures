# UNIT / QUEUE CORRECTION Dec 24, 2026 — 398 THIRD behind 394

All numbers in this spec are **perplexity (ppl)**, not nats:
champion 3.0272 ppl = 1.1076 nats/char. Bands: PROMOTE gap0
> +0.01 ppl, PASS mean gap > +0.0235 ppl (=0.0078 nats) AND abs
<= 3.0507 ppl, KILL gap0 < -0.01 ppl. Predicted gap +0.030 ppl,
P(PASS) ~40%, EV 0.0120 ppl — unchanged by the unit correction.
Corrected queue order behind 394: **397 > 396 > 398 > 399**, 395
offline diagnostic only. See SYNTHESIS.md correction +
QUEUE-PROPOSAL.md. Spec below otherwise stands.

---
# 398 ENSEMBLE-TEACHER HORIZON GHOST (363's sub-band promote, completed at horizon)
DESIGNED Dec 24, 2026, holy-swarm wave-2 synthesis, queue behind 397.
Spec only: NOT launched, runner NOT built, STATE/QUEUE untouched.
Source: data-recipe.md rank 3; external-scouting.md #6.
Champion xxlongghost384 tail64 3.0272 (24000 steps, cap
3,442,470B). 363 ensemble ghost seed0 +0.01886 at 3000 steps
(ensemble teacher ppl 3.0803 vs single 3.1911), seed1 never
completed: the only open KD item, and a PROMOTE-band gap
(>+0.01) earns completion under the Dec 23 hybrid rule.

## Plain verdict / prediction
Teacher quality is not the bottleneck (361 bigger teacher
-0.0008, student already beats teach512 by ~0.16); teacher
diversity might be. Logit-averaged ensemble soft targets carry
ranking information no single teacher has, and KD margin was
still +0.0247 at 6000 steps (longplain 3.1897 vs longghost
3.1650), so the axis has not obviously decayed with horizon.
Predicted gap +0.030 (range +0.01..+0.045), P(PASS) ~40%,
EV 0.0120. Teacher compute 3x, disclosed unmatched on the
teacher side only; student steps/bytes matched. If it passes,
crown wording carries "3x teacher compute" forever. Novelty
honest: ensemble distillation is published; ours is the
horizon readout in the pure ternary ghost shape.

## Mechanism
Student KD from logit-average of 3 teach512 teachers (seeds
0/1/2, WT2, exact 345 recipe each), KD 0.5CE + 0.5*T^2*KL T=2
unchanged. Nothing else changes: shape, bytes, steps, WSD,
batches, init identical to control. Ensemble logits computed
live (3 teacher forwards per KD step, ~+30% leg; caching
8192x1153 bf16 per step x 24000 is too big, do not cache).

## Cheap falsification FIRST
6k paired leg, ensemble vs single teacher, same student
init/batches. Require paired gap > +0.01 to spend 24k; at 6k
the 363 effect (+0.0189 at 3k) should still be visible if it
survives horizon at all. Also verify ensemble teacher ppl <
single by >=0.05 in-leg before students train, else VOID
(teacher build fault), not a kill.

## Arms (24000 steps, horizon-matched, per seed)
- Teachers: 3x teach512 (seeds 0/1/2), 3000 steps each in-leg,
  discarded. Control uses teacher seed0 only (the champion
  recipe teacher); treatment uses the 3-teacher logit average.
- Control: xxlongghost384 exact 385 recipe, single-teacher KD.
- Treatment: ensghost384, identical except KD target.
- Diagnostic control (seed0, 6k falsifier only): same teacher
  repeated 3x (identical compute, zero diversity) must match
  single-teacher within noise; if repeated-teacher gains like
  the ensemble, the mechanism is compute/regularization, not
  diversity, and the claim is downgraded before 24k.

## Byte ledger
Exact champion both arms: d384, 10blk, params 12,486,000,
state 122,880 floats, stored <= 3,442,470B cap with 379/385
entropy disclosure (actual coded measured, saving >=8% gated,
coder roundtrip exact, packed/materialized match 0.005).
Teachers discarded, never stored; teacher compute disclosed.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507 AND gates
  both seeds. Crown only abs < 3.0272, wording carries 3x
  teacher compute.
- KILL seed0 gap0 < -0.01, or 6k falsifier paired gap <=+0.01
  (363 axis closed at horizon, no 24k spend).
- Mean +0.01..+0.0235 = killed-by-band; no 5-teacher or
  temperature variants under this number. No rescue.

## Engagement gate
Ensemble vs single teacher tail ppl in-leg (gap >=0.05
required); pairwise member disagreement (mean KL between
member distributions on KD batches) reported — near-zero
disagreement = ENGAGEMENT-FAIL (ensemble in name only);
student KD-final reported both arms.

## Anti-re-pitch gate (5 lines, mandatory)
1. Ancestor: 363 ensemble +0.01886 seed0 sub-band/promote,
   seed1 owed; 361 big teacher -0.0008; 364 attention teacher
   -0.0212; 357 KD curriculum +0.0069; 369 entropy-gated KD
   -0.0295. KD variants ~1-for-8 (345 itself).
2. Difference: diversity of soft targets at full horizon, vs
   teacher size (361, dead) and KD schedule (357, dead); this
   completes 363's earned promote at the horizon where KD
   margin is still measured +0.0247, not a new KD tweak.
3. Engagement: teacher ppl gap + member KL above, before
   verdict.
4. Shuffled/identity: repeated-same-teacher x3 diagnostic
   (compute-matched, diversity-free) in the falsifier;
   identity = single-teacher control is the champion recipe.
5. EV: +0.030 x 40% = 0.0120, family base rate KD variants
   ~1/8 with 363 the measured exception; crosses under-3.0
   alone at prediction; cost falsifier ~0.8 PC-h, proof seed0
   ~2.5 PC-h (3x teacher forwards), $0.

## Cost / runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc to kernel-398-pc: 3-teacher build,
live ensemble forward, teacher-ppl gate, ledger asserts,
VERIFY_ONLY, heartbeat. One teacher in memory at a time is
impossible for live ensemble forward; budget VRAM for 3x
26M-param teachers + student explicitly in VERIFY_ONLY (386
memory lesson). Driver owns queue/slots.
