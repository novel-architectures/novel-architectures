# 360 GHOST + SELF-GHOST STACK (conditional: only if 356 shows a real signal)
DESIGNED Dec 22, 2026 (pipeline lane, queue depth). NOT launched.
Design-queued behind the direction check after 357 AND conditional
on 356 SELF-GHOST: launch only if 356 gap0 > 0 (any positive, even
sub-band — the EMA signal is real but maybe dose-limited). If 356
gap0 <= 0, 360 is void by construction; the direction check picks
its replacement, nobody launches it to "see anyway". Free Kaggle/PC
only, AWS untouched ($150.4/$200).

Plain English: 345's teacher knows things the student does not;
356's EMA teacher is the student's own smoothed self. If both
signals are real they are different information — external knowledge
vs temporal self-consistency — so stack them at matched total KD
dose: loss = 0.5*CE + 0.25*T^2*KL(teach512) + 0.25*T^2*KL(EMA),
T=2, EMA decay 0.995 init=student, EMA KD weight ramped
0 -> 0.25 over steps 0-500 (356 precedent: early EMA is near-init),
teach512 weight fixed 0.25 from step 0. Total KD weight at full
ramp = 0.5, identical to 345 — dose-matched, source-split.

Arms (per seed, identical init + batch stream):
- ghostself384: exact champion shape/ledger, stacked loss above,
  champion optimizer recipe at launch (Muon if 355 passed, locked
  in launch note, both arms same).
- ghost384 control in-leg: 0.5*CE + 0.5*T^2*KL(teach512), no EMA.
- One teach512 per seed shared by both arms, discarded; EMA
  discarded; both computes disclosed, not equal-compute, zero
  extra stored bytes.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - ghostself384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= champion record +
  0.0235 (3.3036 vs ghost384 3.2801 unless re-anchored pre-launch)
  AND gates both seeds.
- KILL gap0 < -0.01. Between = killed-by-band. No split-ratio,
  decay, T, or ramp rescue.
Read either way: PASS = self-consistency adds on top of teacher
knowledge (vessel-relevant: EMA is free at ship time, teacher is
one-time). KILL with 356 positive = EMA signal is redundant with
teacher signal, axis closed as a stack.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, lr inherited both arms, no probes. Leak <1e-5, packed
match, coder round-trip, coded saving >=8% (actual vs cap
disclosed), shuffled recorded, checkpoints both arms/seeds.
verify(): weights sum exact at steps 0/250/500/3000, EMA toy update
exact, KD grad student-only for BOTH teachers, EMA != student after
10 steps, cross-arm init identical, ledger exact. Heartbeat +
slots.json registration before launch (PIPELINE doc).

Predicted gap conditional on 356 gap0>0: +0.015 (range -0.01..+0.04),
P(PASS | trigger) ~25%. Novelty honest: distillation + mean-teacher
published; ours is dose-matched source-split KD on the exact
entropy-coded ternary champion. Scaling-potential noted not focus.
Champion ghost384 3.2801 stands until a PASS replaces it.
