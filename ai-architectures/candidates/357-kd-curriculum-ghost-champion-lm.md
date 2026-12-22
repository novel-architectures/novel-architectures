# 357 KD-CURRICULUM GHOST (soft targets early, hard targets late — schedule only)
DESIGNED Dec 22, 2026 (pipeline lane, queue depth). LAUNCHED Dec 22 ~18:10 EST PC slot (see launch note at end). First
candidate after 355/356; direction check AFTER 357 closes (348-357),
so 358+ stay design-queued until that check. Slot: whichever of
PC / Kaggle-Andrew frees first after its verdict is recorded; do not
displace or duplicate 355/356. Free Kaggle or PC only, AWS untouched
($150.4/$200).

Plain English: 345 Teacher Ghost won with a fixed loss,
0.5*CE + 0.5*T^2*KL (T=2), all 3000 steps. Nobody has tested whether
the *schedule* of that mix matters. curr384 takes the teacher's soft
targets hardest early, when the student is forming its basins, then
hands over to hard targets late, when exact-token sharpening is what
the tail average is graded on: KD weight w(step) linear 0.8 -> 0.2
over steps 0-2700, held 0.2 through cooldown 2700-3000,
loss = (1-w)*CE + w*T^2*KL. Mean w over training = 0.5, identical
total KD dose to 345 — only the timing changes, so a win is a
curriculum effect, not a dose effect.

Arms (per seed, identical init + batch stream):
- curr384: exact ghost384 shape/ledger (d384 H6 dk32 dv64 10blk
  ternary SwiGLU h528, est-coded 3,443,486B, params 12,486,000),
  w anneal above.
- ghost384 control in-leg: identical shape/loss family, fixed
  w=0.5 (exact 345 recipe). If 355 GHOST-MUON PASSES before 357
  launches, BOTH arms switch to the Muon student recipe (champion
  recipe at launch, locked in the launch note before push, never
  swapped mid-leg); if 355 kills, both stay AdamW. Either way the
  only difference between arms is w(step).
- One teach512 teacher per seed (d512 H8 12blk h704, lr inherited
  from 345/355), trained in-leg, SHARED by both student arms, then
  discarded. Teacher compute disclosed, not equal-compute (345
  precedent). Zero extra stored bytes either arm.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - curr384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 (ghost record
  3.2801 + 0.0235; if 355 passes, abs bar re-anchored to the new
  record + 0.0235 in the launch note BEFORE push) AND gates both seeds.
- KILL gap0 < -0.01. Between = killed-by-band. No w-endpoint, T,
  alpha, or anneal-shape rescue; reverse curriculum (0.2->0.8) is a
  different candidate only if the direction check asks for it.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64 (snaps 2400-3000), lr1.25e-3 inherited both arms (Muon
lr inherited from 355 if that recipe applies), no probes — recipe
change is schedule-only. Leak future-swap <1e-5, packed
decoded-from-stream match, coder round-trip, coded saving >=8%
(actual coded vs cap 3,442,470B disclosed, 345 precedent),
shuffled-scale recorded, checkpoints both arms both seeds.
verify() before training: w(0)=0.8, w(1350)=0.5, w(2700)=w(3000)=0.2
exact; mean w over 0-2700 = 0.5 within 1e-6; cross-arm init
identical; ledger identical to champion; KD grad student-only.
Heartbeat: scripts/leg_heartbeat.py wired in (logs/heartbeat-357.json)
+ slot registered in logs/slots.json before launch (PIPELINE doc).

Predicted gap +0.015 (range -0.02..+0.05), P(PASS) ~25%. Honest
read: schedule effects at 3000 steps are usually small; the value is
it stacks on the champion recipe at zero bytes if real, and a kill
closes the whole KD-schedule axis cheaply before scaling.
Novelty honest: distillation + curriculum/annealing both published;
ours is dose-matched KD-weight annealing on the exact entropy-coded
ternary champion vs its fixed-weight twin, shared teacher.
Scaling-potential noted not focus: curriculum effects grow with
horizon; toy kill does not auto-close, bands honored at tested scale.
Champion ghost384 3.2801 (~0.28 from under 3.0, real bar ~2.0) stands
until a PASS replaces it.

LAUNCH NOTE Dec 22, 2026 ~18:10 EST: launched on Thomas PC slot
(task Cosmo Train 357, windowless, eager USE_COMPILE=0 FLA bf16,
out357) after 356 Self-Ghost KILL gap -0.107 freed the slot.
RECIPE LOCK: 355 GHOST-MUON had NOT passed before launch
(RUNNING andyrew09/arch-355-ghost-muon on Andrew Kaggle, verified
~18:07 EST, no verdict), so per spec BOTH arms AdamW lr1.25e-3;
Muon branch void for this leg, never swapped mid-leg. curr384
w(step) 0.8->0.2 steps0-2700 held 0.2, ghost384 fixed w=0.5,
teach512/seed shared+discarded lr0.625e-3, identical init/batches.
Bands as locked above. Heartbeat ai-lab/logs/heartbeat-357.json
+ logs/slots.json registered before launch. ETA seed0 verdict
~18:31-18:37 EST, full leg on promote ~18:50-19:00 EST.
