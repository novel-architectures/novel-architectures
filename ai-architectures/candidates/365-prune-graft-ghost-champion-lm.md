# 365 PRUNE-GRAFT GHOST (inheritance, not imitation)
DESIGNED Dec 22, 2026 ~19:52 EST (vessel trip "find something huge",
top-1). Slot: PC preferred (custom graft code, FLA bf16 eager
USE_COMPILE=0), Andrew Kaggle fp16 fallback. Free only, AWS
untouched ($150.4/$200). Next candidate 368 after 365-367 batch.

Why / engine claim: every ghost so far (345/355/357/361/363/364)
starts the student from random init and imitates teacher OUTPUTS.
The student spends its 3000 steps first becoming a language model,
then absorbing dark knowledge. Prune-graft inverts it: train
teach512, structured-prune it down to the exact champion shape
(d512->d384 channel selection, 12blk->10blk block selection,
h704->h528), use the pruned body as student INIT, then ghost-train.
The student is born already speaking; all 3000 steps go to
refinement. If inheritance beats imitation, the vessel recipe
changes from "distil a teacher" to "grow big, cut down, heal" —
and it stacks with 361 (bigger teacher = better graft stock) and
364 (attention teacher cannot graft into delta trunk, honest limit:
grafting is same-family only).

Arms (per seed, identical batch stream):
- graft384: exact champion shape/ledger (d384 H6 dk32 dv64 10blk
  ternary SwiGLU h528, params 12,486,000, est-coded 3,443,486B).
  Init = structured prune of in-leg teach512: channel ranking by
  mean |activation| on 64 fixed probe batches (seed-locked, same
  batches both arms' teacher), keep top-384 channels consistently
  across embedding/blocks/head; block selection drop 2 blocks with
  smallest residual-stream contribution (probe-measured, locked
  rule, no hand-picking); MLP h keep top-528 by gate activation.
  Then exact ghost recipe: 0.5*CE + 0.5*T^2*KL T=2 vs same
  teach512, AdamW lr1.25e-3, 3000 steps.
- ghost384 control in-leg: exact champion, random init (345
  recipe), same teach512 per seed shared+discarded, same steps.
- Identity/fairness gates BEFORE verdict (358 lesson): pruned-init
  student evaluated pre-training (tail64 recorded, must be finite
  and < 6.0 — a graft that starts dead is a build failure, void
  not kill); graft with alpha=full-teacher sanity not applicable,
  instead channel-permutation diagnostic: randomly permuted channel
  selection init must score worse pre-training than ranked selection
  (proves selection carries signal, recorded only).
- Teacher compute disclosed, NOT equal-compute (345 precedent).
  Extra probe/prune compute disclosed (small, eval-only passes).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - graft384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No channel-rule,
  block-drop, lr, T, w, or heal-steps rescue under this number.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, no student probes (lr inherited), leak <1e-5, packed
match, coder round-trip, coded saving >=8% (cap 3,442,470
disclosed, identical-ledger entropy noise not gated, 345
precedent), checkpoints both students/seeds + pruned init.
Seed1 only on PROMOTE, same leg. Heartbeat + slots.json pre-launch.

Predicted gap +0.03 (range -0.01..+0.06), P(PASS) ~30% — highest
in queue. Novelty honest: structured pruning + KD fine-tune is
published (prune-and-distil lineage); ours is graft-init into the
exact entropy-coded ternary champion at identical stored bytes vs
random-init ghost in-leg. Scaling-potential: graft stock quality
scales with teacher size, so a pass compounds with 361; a kill
closes inheritance at toy scale (3000 steps enough to forget init).
Champion ghost384 3.2801 stands until a PASS replaces it.

LAUNCHED Dec 22, 2026 ~20:47 EST PC task Cosmo Train 365 windowless/Hidden eager USE_COMPILE=0 out365 (Thomas order first on PC after 361). Runner kaggle/kernel-365-pc/run_365.py md5 4ebb5233, VERIFY_ONLY PASS 20:43-20:46 (leak0, ledger exact, graft-build probe8, KD smoke finite), pc_guard IDLE-OK. Locked probe rules: 64 batches seeds500000-500063, channel mean|act| residual, head mean|o*gate| top6, block ||out-in||/||in|| drop2, MLP mean|silu(gate)| top528/block. ETA seed0 ~21:12-21:15 EST.
