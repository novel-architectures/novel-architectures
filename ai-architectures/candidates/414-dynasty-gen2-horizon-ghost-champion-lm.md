# 414 DYNASTY GEN2 x HORIZON GHOST (the dynasty teaches at champion horizon)
DESIGNED/BUILT Dec 25, 2026 ~13:45 EST, queue behind 398 running >
399 on the PC local queue. Renumbered from 410 (410 is already the
Phase/CTRNN Living Archive design; numbers are never reused). Next
candidate after this one is 415.
Earned by 393 DYNASTY PASS pre-registered readout: dynastyghost384
tail64 2.9990 (3.0005/2.9976) vs xxlongghost384 3.0272, mean gap
+0.02816 > +0.0235 at 24000 steps, no crown (champion
xxxlongghost384 2.9901, 392, 48000 steps stands). This leg stacks
generation 2 on the 48000-step horizon recipe and deconfounds 393's
lr gap (393 candidate probe picked 2.5e-3 vs control 1.25e-3, so
+0.02816 priced teacher + higher lr jointly).

## Plain verdict / prediction
Generation 2 of iterated born-again distillation at champion
horizon: a fresh dynastyghost384 student trained 48000 steps with
KD from the frozen 393 dynasty checkpoint (seed-matched,
hash-gated) vs xxxlongghost384 control trained 48000 steps with
teach512 KD in-leg (392 recipe), steps/tokens/batches/init/schedule
matched, BOTH arms given the same lr probe so the teacher is the
only difference. If the dynasty teacher still pays at 48000 with lr
deconfounded, iterated self-distillation compounds with horizon
and every future generation starts from a better teacher for free.
Predicted gap +0.02, P(PASS) ~35%. Named risks: 393's gap may have
been partly lr (deconfounding could shrink it under band), and at
48000 steps the control has more room to close on its teacher.
Novelty honest: born-again networks / self-distillation is a
published core; ours is iterated dynasty inside the pure DeltaNet
ghost shape at matched stored bytes. Not an invention claim.

## Arms (per seed, identical batches across student arms)
- Treatment: dynastyghost384, exact champion shape/ledger, fresh
  init (NOT warm-started from the 393 weights — fresh init is the
  born-again mechanism), 48000 steps, WSD warmup1600 stable to
  43200 linear cooldown to 0 at 48000, KD 0.5CE + 0.5*T^2*KL T=2
  from the frozen 393 dynasty checkpoint, seed-matched
  (393 seed0 teaches treatment seed0, seed1 teaches seed1),
  sha256 hash-gated in the runner (pt + json + packed codes).
  Teacher checkpoint is the 393 saved latent (tail-averaged)
  checkpoint as written by the 393 leg, sunk cost reused, not
  stored. If the checkpoint is missing/corrupt the leg does not
  launch under this number — no teach512 fallback relabeled as
  dynasty, no substitute teacher.
- Control: xxxlongghost384, exact 392 recipe, 48000 steps, same
  WSD schedule, KD identical except teacher is teach512 (3000
  steps in-leg per seed, discarded), abs reference 2.9901.
- BOTH arms: same lr probe grid {0.625, 1.25, 2.5}e-3 x400 on
  seed0, each arm on its own teacher's soft targets, winner locked
  per arm for both seeds, no extension/edge/re-probe. This is the
  deconfound for 393's candidate-only probe.
- Teacher compute disclosed both ways: control teacher 3000 steps
  in-leg per seed; treatment teacher sunk cost (393 leg) reused,
  zero marginal teacher training, forward-only KD cost same as
  control. Student steps/tokens matched exactly (48000 both).
- Ship-raw primary per 397: raw final (ship-raw) val64 recorded
  and reported as the deployment readout for both arms; tail64
  (7 tail snaps 38400..48000) recorded and carries the band
  arithmetic below, matching the champion's tail64 2.9901 basis.
  No tail-average rescue wording: if raw and tail disagree, both
  numbers are reported as-is.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B,
entropy-noise disclosure as 379/385/393, coded saving >=8% gated.
Teacher not stored either arm. Actual coded bytes measured;
leak 0, packed/materialized match (0.005), coder roundtrip.

## Bands (pre-registered, do not move)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.0136 (2.9901 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Crown only if treatment tail64 < 2.9901 (champion
  xxxlongghost384). Ship-raw readout reported alongside, never
  substituted for the crown basis after the fact.
- No gen3 rescue without PASS: generation 3 only as a NEW
  candidate number earned by a PASS here. No temperature/KD-
  weight/warm-start/teacher-mix variants under this number.

## Gates
Leak 0 both arms (teacher forward is causal, same stream);
packed/materialized match; coded saving >=8%; stored ledger
identity; batch/init identity per seed; fresh-init proof
(treatment init hash != 393 teacher weight/packed hashes,
recorded); 393 checkpoint hash gate both seeds before any
training (VERIFY_ONLY fail-closed); heartbeat wired. Engagement:
KD KL term magnitude logged, must be non-trivial (>0.01 mean over
first 1000 steps) or verdict recorded ENGAGEMENT-FAIL alongside
band verdict. Stability: same-shape teacher soft targets are
lower-entropy; KD loss scale logged, NaN/state-norm fail-fast
guards as 393. No temperature rescue if targets are too sharp.

## Compute disclosure
Student tokens/steps matched exactly (48000 both arms) — compute-
matched recipe test at champion horizon. Teacher compute differs
as disclosed above; inference identical to champion.

## Cost / ETA
PC slot only, $0. Per seed ~ teach3000 (control only) + probes
(seed0 only, 2 arms x 1200) + 48000 + 48000 student steps with
teacher forwards. Seed0 ETA ~3.5-4.5h, full two-seed ~7-9h PC.
Queued behind 399; local queue chains it, never started by hand.

## Runner
kaggle/kernel-414-pc/ cloned from run_393.py (dynasty lineage)
with 392 BatchStream(48000) ported (no 6.3GB preload), both-arm
lr probe, 393 dynasty checkpoint hash gate (out393 on PC).
VERIFY_ONLY asserts ledger, teacher hashes both seeds, fresh
init, smoke KD step finite — fail-closed pre-leg.
