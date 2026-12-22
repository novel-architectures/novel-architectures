# 359 NEGATIVE-BIAS ANNEAL (memory-horizon curriculum via alpha-gate bias)
DESIGNED Dec 22, 2026 (pipeline lane, queue depth). NOT launched.
Design-queued behind the direction check after 357. Slot: PC or
Kaggle-Andrew, whichever frees after 357's verdict. Free only,
AWS untouched ($150.4/$200).

Mechanism, plain English: every DeltaNet block's retention gate is
alpha = sigmoid(Walpha(u)), Walpha bias init +3.0, so alpha starts
~0.95 — long memory from step 0, before the model knows what is
worth remembering. negbias384 adds a fixed additive offset to that
bias, annealed linearly from -2.0 at step 0 to 0.0 at step 1500,
then exactly champion recipe 1500-3000. Effective alpha init moves
~0.95 -> sigmoid(1.0)=0.73 early (short memory, local structure
first), relaxing to the champion's horizon by mid-training. The
offset is a schedule, not a parameter: zero extra stored bytes,
zero inference change, shipped model identical in shape/ledger.
Wbeta bias (-1.0 init) untouched — one knob, retention only.

Arms (per seed, identical init + batch stream):
- negbias384: exact champion shape/ledger (d384 H6 dk32 dv64 10blk
  ternary SwiGLU h528, est-coded 3,443,486B), champion recipe at
  launch (ghost384 fixed-w KD; Muon student if 355 passed — locked
  in launch note before push, both arms same), bias offset anneal.
- Champion control in-leg: identical everything, offset 0 throughout.
- Teacher (if KD recipe): one teach512 per seed shared by both
  arms, discarded, compute disclosed (345/355 precedent).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (control - negbias384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= champion record +
  0.0235 (3.3036 vs ghost384 3.2801 unless 355 re-anchors it in the
  launch note) AND gates both seeds.
- KILL gap0 < -0.01. Between = killed-by-band. No offset-depth,
  anneal-length, or beta-bias rescue under this number.
Engagement recorded either way: alpha_mean trajectory steps
0/500/1000/1500/3000 both arms (offset must visibly move alpha
early and converge by 1500; if it does not, verdict notes the
mechanism never engaged, bands still honored).

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, lr inherited both arms, no probes (schedule-only
change). Leak <1e-5, packed match, coder round-trip, coded saving
>=8% (actual vs cap disclosed), shuffled recorded, checkpoints
both arms/seeds. verify(): offset(0)=-2.0, offset(750)=-1.0,
offset(1500)=offset(3000)=0 exact; offset has no grad and is not in
the state dict / checkpoint; cross-arm init identical; ledger exact.
Heartbeat + slots.json registration before launch (PIPELINE doc).

Predicted gap +0.01 (range -0.03..+0.04), P(PASS) ~20%. Honest
read: gate-bias init is a known-sensitive knob in gated linear
recurrences and ours has never been swept; annealing it is the
curriculum form of that knob. A kill closes gate-bias scheduling
at this scale; scaling-potential noted (horizon curricula matter
more at longer seq than 256), bands honored here.
Novelty honest: gated-delta retention and curricula published; ours
is bias-offset annealing on the exact entropy-coded ternary
champion vs its unannealed twin at identical stored bytes.
Champion ghost384 3.2801 stands until a PASS replaces it.
