# 363 ENSEMBLE GHOST (two-teacher averaged soft targets, source quality)
DESIGNED Dec 22, 2026 ~19:45 EST (design worker, queue depth 0;
360 void). Slot: PC (three teacher trainings per seed is quota-
heavy for Kaggle; Thomas 1.87h / Andrew 5.09h, refresh Dec 26).
PC stack FLA bf16 eager USE_COMPILE=0. Free only, AWS untouched
($150.4/$200). Next candidate 365.

Why: direction check after 357 parked ghost add-ons/schedules
(355 +0.00578, 357 +0.00691, 356 -0.107) and pointed at
distillation SOURCE quality. 361 tests source size (teach768).
This tests source variance: a single teacher's soft targets carry
its own seed noise and idiosyncratic errors, and the student
inherits them. Averaging the T=2 soft distributions of two
independently seeded teach512 teachers cancels teacher-specific
noise while keeping the shared dark knowledge — a cleaner target
at identical student shape, bytes, and steps. Distinct from 271
(seed-ensemble of stored students, matched params): here the
ensemble is training-only and discarded, the stored model is one
exact champion.

Arms (per seed, identical student init + batch stream):
- ensghost384: exact champion shape/ledger (d384 H6 dk32 dv64
  10blk ternary SwiGLU h528, params 12,486,000, est-coded
  3,443,486B), loss 0.5*CE + 0.5*T^2*KL, T=2, KL against
  p_ens = 0.5*p_A + 0.5*p_B (probability average at T=2, locked),
  AdamW lr1.25e-3. Teachers teach512-A and teach512-B: d512 H8
  12blk h704, 26,273,664 params each, lr0.625e-3 inherited 345,
  independent init + batch streams, 3000 steps each, in-leg,
  discarded, not stored.
- ghost384 control in-leg: identical student/recipe, KL against
  p_A only — teacher A is nested inside the ensemble, so the only
  difference is the averaged second teacher. Teacher B training
  is the disclosed extra compute (equal stored bytes + student
  steps, NOT equal compute, 345/361 precedent).
- Teacher tail64 recorded for A, B, and the A+B ensemble average
  on val; if ensemble teacher tail64 is not better than A alone,
  verdict notes the source never improved, bands still honored.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - ensghost384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No teacher-count,
  averaging-form (logit/geometric), T, w, or teacher-lr rescue.

Protocol: 3000 student steps, batch32, seq256, WSD warmup100,
wd0.01, tail-avg64, no student probes (lr inherited), eval/
packed/leak eager raw. Leak <1e-5, packed match, coder
round-trip, coded saving >=8% (actual vs cap 3,442,470 disclosed,
identical-ledger entropy noise not gated, 345/357 precedent),
checkpoints both students/seeds. Seed1 (both teachers + pair)
only on PROMOTE, same leg. Heartbeat + slots.json before launch.

Predicted gap +0.012 (range -0.005..+0.035), P(PASS) ~22%.
Honest read: ensemble distillation is published; ours is nested
two-teacher probability averaging into the exact entropy-coded
ternary champion vs its single-teacher twin at identical stored
bytes. A kill alongside a 361 kill closes source-quality scaling
at toy scale (student capacity / 3000-step horizon is the
bottleneck) and forces a rule-family change; a pass stacks with
361's axis in a later candidate, not by rescue here.
Champion ghost384 3.2801 stands until a PASS replaces it.
