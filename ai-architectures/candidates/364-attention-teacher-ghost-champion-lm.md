# 364 ATTENTION-TEACHER GHOST (cross-architecture source diversity)
DESIGNED Dec 22, 2026 ~19:45 EST (design worker, queue depth 0;
360 void). Slot: Andrew Kaggle T4 fp16 (5.09h) or PC FLA bf16
eager USE_COMPILE=0, whichever frees; not Thomas Kaggle (1.87h).
Free only, AWS untouched ($150.4/$200). Next candidate 365.

Why: every ghost so far distilled from a bigger copy of the same
family (DeltaNet teach512; 361 teach768). Same-family teachers
share the student's blind spots — whatever the delta state cannot
represent, the teacher also cannot show it. An attention teacher
has the opposite inductive bias: exact pairwise retrieval over the
full 256 context, the thing a compressed state matrix is worst
at. If source diversity matters, its soft targets teach the
student knowledge its own family cannot generate. This is the
source-quality lane (direction check after 357) on the diversity
axis, distinct from 361 size and 363 ensemble variance, and it is
the best expected-value of the three: one teacher, no extra
student cost, teacher params matched to teach512.

Arms (per seed, identical student init + batch stream):
- attnghost384: exact champion shape/ledger (d384 H6 dk32 dv64
  10blk ternary SwiGLU h528, params 12,486,000, est-coded
  3,443,486B), loss 0.5*CE + 0.5*T^2*KL, T=2, AdamW lr1.25e-3.
  Teacher teach512attn: plain (non-ternary) transformer d512 H8
  dk64, 12blk, SwiGLU h trimmed by launcher so teacher params
  <= 26,273,664 (teach512 count; expect h~700), causal attention
  seq256, 3000 steps, in-leg per seed, discarded, not stored.
- ghost384 control in-leg: identical student/recipe, teacher
  teach512 DeltaNet (d512 H8 12blk h704, 26,273,664 params,
  lr0.625e-3 inherited 345) in-leg per seed, discarded.
- Equal stored bytes + student steps; teacher compute disclosed,
  NOT equal-compute (345 precedent). Teacher tail64 recorded
  both; if teach512attn tail64 is not at least teach512's, the
  verdict separates "worse teacher" from "diversity failed",
  bands still honored either way.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - attnghost384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No teacher-depth,
  teacher-width, T, w, or student-lr rescue under this number.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, student lr inherited, no student probes. Teacher lr
is new-architecture: short probe {0.417, 0.625, 0.938}e-3 x400
steps on seed0 only, winner locked for both seeds, probe cost
disclosed (fair-testing rule; control teacher lr already tuned
in 345, candidate teacher gets the same courtesy, not more).
Leak <1e-5 (causal mask verify: output invariant to future
tokens), packed match, coder round-trip, coded saving >=8%
(actual vs cap 3,442,470 disclosed), checkpoints both
students/seeds. Seed1 only on PROMOTE, same leg. Kaggle push
logged in logs/kaggle-queue-timing.md if pushed there.
Heartbeat + slots.json before launch.

Predicted gap +0.014 (range -0.01..+0.04), P(PASS) ~25%.
Honest read: cross-architecture distillation is published; ours
is attention-teacher soft targets into the exact entropy-coded
ternary DeltaNet champion vs its same-family-teacher twin at
identical stored bytes and matched teacher params. A kill says
family diversity adds nothing over size/variance at toy scale;
scaling-potential noted (retrieval-teacher advantage should grow
with seq length past 256), bands honored here.
Champion ghost384 3.2801 stands until a PASS replaces it.
