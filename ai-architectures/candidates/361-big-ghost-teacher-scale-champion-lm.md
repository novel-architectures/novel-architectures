# 361 BIG-GHOST (teacher-size scaling of the proven ghost engine)
DESIGNED Dec 22, 2026 ~19:35 EST (direction check after 357).
Slot: PC when 358 eval-only frees it. Free only, AWS untouched
($150.4/$200). Next candidate 362.

Why: 345 TEACHER GHOST is the only recent engine that moved the
champion (+0.05311 2-seed, ghost384 3.2801). Every add-on stacked
on it saturated sub-band: 355 Muon-on-ghost +0.00578, 357 KD
schedule +0.00691, 356 self-ghost -0.107. Untested axis: does the
ghost gain scale with teacher size? teach512 (26.3M) -> teach768
(58.7M, 2.23x params) soft targets into the exact same student.

Arms (per seed, identical student init + batch stream):
- bigghost384: exact champion shape/ledger (d384 H6 dk32 dv64
  10blk ternary SwiGLU h528, params 12,486,000, est-coded
  3,443,486B), loss 0.5*CE + 0.5*T^2*KL, T=2, AdamW lr1.25e-3,
  teacher teach768: d768 H12 dk32 dv64 12blk plain SwiGLU h1056,
  params 58,653,504, AdamW lr 0.417e-3 (muP width rule
  0.625e-3 * 512/768, locked pre-launch, no teacher lr probe),
  3000 steps, trained in-leg per seed, discarded, not stored.
- ghost384 control in-leg: identical student/recipe, teacher
  teach512 (d512 H8 12blk h704, 26,273,664 params, lr0.625e-3
  inherited 345) trained in-leg per seed, discarded.
- Teacher compute disclosed, NOT equal-compute (345 precedent:
  equal stored bytes + student steps). Teacher tail64 recorded
  both; if teach768 tail64 is not better than teach512 tail64,
  verdict notes source never improved, bands still honored.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - bigghost384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No teacher-size,
  teacher-lr, T, w, or student-lr rescue under this number.

Protocol: 3000 steps, batch32, seq256, WSD warmup100, wd0.01,
tail-avg64, no student probes (lr inherited), PC stack FLA bf16
eager USE_COMPILE=0 all arms incl teachers (356/357 stack),
eval/packed/leak eager raw. Leak <1e-5, packed match, coder
round-trip, coded saving >=8% (actual vs cap 3,442,470 disclosed,
identical-ledger entropy noise not gated, 345/357 precedent),
checkpoints both students/seeds. Seed1 (both teachers + pair)
only on PROMOTE, same leg. Heartbeat + slots.json before launch.

Predicted gap +0.015 (range 0..+0.04), P(PASS) ~25%. Honest read:
KD + bigger teacher is published; ours is teacher-size scaling
into the exact entropy-coded ternary champion at identical stored
bytes. A kill closes teacher-size scaling at toy scale (student
capacity/3000-step horizon is the bottleneck, not source quality)
and forces a rule-family change. Scaling-potential noted: source
scaling matters more at longer horizons, bands honored here.
Champion ghost384 3.2801 stands until a PASS replaces it.

RESULT Dec 22, 2026 ~20:20 EST PC: KILLED-BY-BAND seed0 only. bigghost384 tail64 3.2815 vs ghost384 3.2807 gap0 -0.00079 (PROMOTE >+0.01 fail, KILL <-0.01 no), abs<=3.3036, leak0/packed/coder/saving15.31% gates pass, coded 3442862 vs 3442770. teach768 3.1568 beat teach512 3.1911: source improved, student did not. Teacher-size scaling closed at toy scale, no rescue. Champion ghost384 3.2801 stands. Summary results/proof-361-summary.json.
