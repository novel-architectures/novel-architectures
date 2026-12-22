# 355 GHOST-MUON STACK (locked spec, queued Dec 22 ~08:53 EST, PC after noise-map)

Plain English: take the new champion recipe (345 Teacher Ghost: exact entdeep384 shape trained on soft targets from a bigger discarded teacher) and change only how the student learns (349 Muon-STE instead of AdamW on the ternary trunk). Two measured positives from last night, on orthogonal axes, stacked for the first time.

Why this, why now:
- 345 PASSED Dec 22: ghost384 2-seed 3.2801 vs entdeep384 3.3332, gap +0.05311. New champion, ~0.28 from under 3.0.
- 349 killed by band Dec 22: muon384 2-seed 3.3054 vs entdeep384 3.3271, mean gap +0.02171 vs PASS >+0.0235, short by 0.0018. Beat the old champion both seeds (gap0 +0.02416, gap1 +0.01926) at zero extra stored bytes and zero inference cost.
- Distillation changes the training signal. Muon changes the update geometry. Neither touches stored bytes or the shipped shape, so they should compose unless the soft-target loss specifically blunts Muon's edge. That interaction is the question.
- Honest projection, not a promise: if Muon's +0.0217 transfers in full, ghostmuon lands near 3.258, about 0.26 from under 3.0. If half transfers, near 3.269. Full transfer still sits 0.0018 under the pass band, so this is roughly a coin flip to pass, P(PASS) ~40%. Even a sub-band positive at zero bytes is worth knowing before scaling, because Muon's advantage generally grows with width.
- This is not a 349 rescue and does not relabel it. 349 stays killed by band. This is a new pre-registered stacking question against the new champion, same band, no rescue.

Arms (per seed):
- ghostmuon384: exact ghost384 shape/ledger (d384 H6 dk32 dv64 10blk ternary SwiGLU h528), soft-target loss 0.5*CE + 0.5*T^2*KL, T=2, Muon (momentum 0.95, wd 0.01 decoupled) on the 80 2D ternary trunk matrices through STE, AdamW lr1.25e-3 on embedding/head/norms/beta/alpha.
- ghost384-AdamW in-leg control: identical shape, loss, batches, steps. AdamW lr1.25e-3 inherited from 345.
- One teach512 teacher per seed (d512 H8 12blk h704, lr0.625e-3 inherited), trained in-leg, shared by both student arms, then discarded. Sharing the teacher removes teacher variance from the comparison, cleaner than 345. Teacher compute disclosed separate, not equal-compute, same disclosure as 345.

Probes: Muon lr {0.005, 0.01, 0.02} x400 with soft targets (349 winner was 0.01 on hard targets; bracket below it since soft targets are smoother), AdamW side fixed 1.25e-3, extensions per LEG-STRUCTURE. Control lr inherited, no re-probe.

Bands locked before launch:
- PROMOTE gap0 > 0 AND gates pass.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 (ghost record 3.2801 + 0.0235) AND gates both seeds.
- KILL gap0 < -0.02. Between = killed by band.
- No lr/momentum/alpha/T rescue beyond the probe grid. Bands honored as written.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01, tail-avg64, same batch stream both arms, leak future-swap <1e-5, packed decoded-from-stream match, shuffled-scale recorded, coder round-trip, coded saving >=8% with actual coded-vs-coded disclosed (345 precedent), checkpoints saved both arms both seeds. Verify exact params/bytes/state/MACs before training.

Slot: PC after the noise-map leg, so it does not displace 352 (Andrew, running) or 353/354 (queued Andrew). PC stack FLA bf16 + compile reduce-overhead, all arms same stack, disclosed. Rough ETA about 1-1.5h for teacher + both students, seed1 immediately on promote; bench first, Muon step cost was ~0.18s in 349. Free compute, AWS untouched.

Novelty honest: distillation and Muon are both published. Ours is the composition on the exact entropy-coded ternary champion shape at identical stored bytes, teacher compute disclosed.

Scaling note: both mechanisms are scale-sensitive in the right direction (distillation compounds with teacher quality, Muon with width). A toy-scale sub-band result does not close the stack at scale; flag in verdict either way.
