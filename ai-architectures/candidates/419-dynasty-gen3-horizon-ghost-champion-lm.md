# 419 DYNASTY GEN3 x HORIZON GHOST (the crown teaches its successor)
DESIGNED Dec 25, 2026 ~22:12 EST driver tick. Earned by 414 DYNASTY
GEN2 PASS + CROWN: dynastyghost384 tail64 2.9455 (2.9416/2.9494)
vs xxxlongghost384 in-leg 2.9901, mean gap +0.04458 > +0.0235,
compute-matched 48000 steps, ship-raw 2.9081 vs 2.9561. Gen3 is a
NEW candidate number per 414 spec (no gen3 rescue wording under
414). NOTE numbering: 418 was already assigned Dec 25 ~16:40 to
SOVEREIGN SELECTION (candidates/418-sovereign-selection-hyper-
evolution-ghost.md, spec says next after it is 419), so dynasty
gen3 takes 419, never a reused number. Next after this: 420.

## Plain verdict / prediction
Generation 3 of iterated born-again distillation at champion
horizon: fresh dynastyghost384 student, exact champion bytes,
48000 steps, KD from the frozen 414 dynastyghost384 checkpoint
(seed-matched, hash-gated) vs a control that prices the teacher
swap and nothing else. Lineage gaps: gen1 (393) +0.02816 at 24000
steps, gen2 (414) +0.04458 at 48000. If the dynasty teacher still
pays a third generation, self-distillation is a compounding recipe
lane and the vessel can improve its own teacher at fixed bytes.
Predicted gap +0.025, P(PASS) ~40%. Named risks: diminishing
returns per generation (teacher/student gap narrows as student
approaches teacher), soft-target entropy collapse compounding
(gen3 targets sharper than gen2), and 48000-step control closing
on its teacher. Novelty honest: born-again networks /
self-distillation is a published core; ours is iterated dynasty
inside the pure DeltaNet ghost shape at matched stored bytes.

## Control choice (fairer control, justified)
Control = 414-recipe control rerun in-leg: xxxlongghost384 exact
392/414 recipe, 48000 steps, teach512 KD (3000 steps in-leg per
seed, discarded). NOT a 414-recipe dynastyghost control (fresh
student KD from 393 checkpoint): that control would price gen3-vs-
gen2 teacher quality only and could PASS while both arms regress
vs the crown recipe, and it cannot crown cleanly against 2.9455
without the teach512 anchor. The teach512 control keeps the exact
414 comparison frame, so gap here vs +0.04458 at 414 directly
reads whether the dynasty advantage is growing or shrinking per
generation, and crown arithmetic vs 2.9455 stays honest. Cost:
control reruns a known recipe (~half the leg); that is the price
of a clean generation-over-generation read, accepted.

## Arms (per seed, identical batches across student arms)
- Treatment: dynastyghost384, exact champion shape/ledger, fresh
  init (NOT warm-started from 414 weights), 48000 steps, WSD
  warmup1600 stable to 43200 linear cooldown to 0 at 48000, KD
  0.5CE + 0.5*T^2*KL T=2 from frozen 414 dynastyghost384
  checkpoint, seed-matched (414 seed0 teaches treatment seed0,
  seed1 teaches seed1), sha256 hash-gated in runner (pt + json +
  packed codes). Teacher is the 414 saved checkpoint as written
  by the 414 leg, sunk cost reused, not stored. If checkpoint
  missing/corrupt the leg does not launch under this number — no
  teach512 fallback relabeled dynasty, no substitute teacher.
- Control: xxxlongghost384, exact 414 control recipe, 48000
  steps, same WSD, KD identical except teacher teach512 (3000
  steps in-leg per seed, discarded), abs reference 2.9901.
- BOTH arms: same lr probe grid {0.625, 1.25, 2.5}e-3 x400 on
  seed0, each arm on its own teacher's soft targets, winner
  locked per arm for both seeds, no extension/edge/re-probe.
  (414 probe winner was 2.5e-3 both arms; probe still run, not
  inherited, so gen3 lr is priced fresh.)
- Teacher compute disclosed: control teacher 3000 steps in-leg
  per seed; treatment teacher sunk cost (414 leg) reused, zero
  marginal teacher training, forward-only KD cost same as
  control. Student steps/tokens matched exactly (48000 both).
- Ship-raw primary per 397: raw final val64 recorded/reported
  both arms (414 ship-raw 2.9081 reference); tail64 (7 tail snaps
  38400..48000) carries band arithmetic, matching champion
  tail64 2.9455 basis. If raw and tail disagree, both reported
  as-is, no substitution after the fact.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000, state
S 122,880, est-coded 3,443,486B vs cap 3,442,470B, entropy-noise
disclosure as 414 (actual coded 3442761/3442765B), coded saving
>=8% gated. Teacher not stored either arm. Leak 0,
packed/materialized match, coder roundtrip.

## Bands (pre-registered, do not move)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 immediately.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 2.9690 (2.9455 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Crown only if treatment tail64 < 2.9455 (champion
  dynastyghost384, 414). Ship-raw reported alongside, never
  substituted for crown basis.
- No gen4 rescue without PASS: generation 4 only as a NEW
  candidate number earned by a PASS here. No temperature/KD-
  weight/warm-start/teacher-mix variants under this number.

## Gates
Leak 0 both arms; packed/materialized match; coded saving >=8%;
ledger identity; batch/init identity per seed; fresh-init proof
(treatment init hash != 414 teacher hashes, recorded); 414
checkpoint hash gate both seeds before any training (VERIFY_ONLY
fail-closed); heartbeat wired. Engagement: KD KL term logged,
non-trivial (>0.01 mean first 1000 steps) or ENGAGEMENT-FAIL
recorded alongside band verdict. Stability: same-shape teacher
targets lower-entropy and sharpening per generation; KD loss
scale + target entropy logged, NaN/state-norm fail-fast as 414.
No temperature rescue if targets too sharp.

## Compute disclosure
Student steps/tokens matched exactly (48000 both) — compute-
matched recipe test at champion horizon. Teacher compute differs
as disclosed; inference identical to champion.

## Cost / ETA / queue state
PC slot only, $0. Per seed teach3000 (control) + probes (seed0
only) + 48000 + 48000 student steps with teacher forwards.
Seed0 ETA ~3.5-4.5h, full two-seed ~7-9h PC (414 took 21398s).
QUEUED-registered NEXT Dec 25 ~22:58 EST, PC queue
[419, 415, 416, 417] behind 399 RUNNING (Thomas order Dec 25
22:53 EST moved Dynasty Gen3 up ahead of 415/416/417; 399
untouched, not killed/restarted). Runner
kaggle/kernel-419-pc/run_419.py md5 38785887 (414 clone:
treatment KD from frozen 414 dynastyghost384 seed-matched,
control xxxlongghost384 teach512 48000, both-arm lr probe
{0.625,1.25,2.5}e-3x400, ship-raw primary + tail64 bands
PROMOTE>+0.01 PASS mean>+0.0235 abs<=2.9690 KILL<-0.01
crown<2.9455, KD target-entropy logged). CPU AST/static-audit
PASS; PC VERIFY_ONLY DONE ~22:57 EST, hash-gate both 414 seeds
pt+json+packed PASS fail-closed (seed0 pt ecf5a7d5... json
85af7382... packed 05b129cf...; seed1 pt b0517f32... json
8c75eb0b... packed 9b988b94..., out414). Registered via
slot_watch + sync_pc_local_queue only; watchdog readback
22:58 EST local_current 399 local_queue [419,415,416,417]
gaming=false. Chains automatically when 399 finishes.
