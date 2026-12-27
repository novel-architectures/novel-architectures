# 424 DAMASCUS FOLD DYNASTY (vessel trip Dec 26 morning, folded by driver tick ~10:50 EST)
QUEUED behind 419/415/416/417 (PC queue) and 420 CPU; do not launch
ahead of them without a driver call. Numbering: next candidate after
this: 425. Champion dynastyghost384 tail64 2.9455 (414, 48000 steps)
is not the control at this scale — 6000-step recipe-pricing pair,
labeled as such; it cannot crown.

## Idea (plain)
Fold teachers in strata inside one dynasty generation instead of a
single teacher: alternate champion / killed-but-decent ancestor
checkpoint / champion / ancestor in equal blocks, same total steps,
bytes, tokens, lr2.5e-3, alpha locked. Ancestor must be a real
loadable saved checkpoint of comparable shape or the test does not
run (verify checkpoint existence + hash before building the runner;
if none qualifies, record VOID-no-ancestor, do not substitute a
fresh teacher).

## Arms (6000-step pair, identical batches/init across students)
- A single-teacher: champion-shape student, KD from champion
  checkpoint only, 6000 steps.
- B folded strata: identical student/steps/tokens, KD teacher
  alternates champion / ancestor in equal blocks.
- Both arms: exact champion bytes, lr2.5e-3 locked, alpha locked
  (0.5 unless 423 PASSes and driver re-locks), leak/packed/coded
  gates as standard.

## Bands (pre-registered, from trip)
- PROMOTE B-A > +0.0235 (seed0).
- KILL B-A < +0.01.
- Between +0.01 and +0.0235: second seed before any claim
  (fairness rule), no fold-schedule/block-size rescue.
- Odds ~15% (trip estimate). Novelty honest: multi-teacher
  distillation/model soups are published; the fold schedule inside
  the ghost dynasty is the novel slice. Scaling-potential noted,
  not focus: a PASS earns a horizon-scale fold as a NEW number.

## Driver amendment Dec 26, 2026 ~11:55 EST (pre-launch, bands unchanged)
Driver call: 424 takes the freed Thomas Kaggle slot ahead of the
PC-registered queue [419,415,416,417] and 420 CPU (neither can
use this slot; 420 stays queued CPU). Ancestor verified real and
loadable: 393 dynastyghost384 (direct parent of champion 414,
exact champion shape), seed-matched checkpoints fetched from PC
out393/out414, sha256 414 s0 ecf5a7d5... s1 b0517f32... (match
419 hash gate), 393 s0 e1c3082e... s1 6c68553d...; all four .pt
ported to Kaggle dataset charlesblob/arch-424-ckpts (created
Dec 26 ~11:58 EST, status ready). Fold schedule locked: 1000-step
blocks champion/ancestor alternating starting champion, 3000
steps each teacher; single384 champion-teacher all 6000. Arms
fold384 vs single384, alpha0.5/lr2.5e-3 locked both, tail64 band
basis + ship-raw recorded. Between-band (+0.01..+0.0235) seed1
in-leg with seed1 checkpoints, PROMOTE then iff 2-seed mean
gap >+0.0235 + gates; guard-blocked = SECOND-SEED-OWED.

## Result Dec 26, 2026 ~16:38 EST — KILL (instant hook, Thomas Kaggle seed0)
fold384 tail64 3.1433 (ship-raw 3.0995) vs single384 tail64 3.1495
(ship-raw 3.1020), gap0 +0.00627 vs PROMOTE >+0.0235 FAIL / KILL
<+0.01 triggered. Bands honored, no seed1, no fold-schedule/block-size
rescue. Leak 0.0 both, packed-match PASS both, coded
3,443,803/3,443,814B identical ledger disclosed-not-gated, saving
15.28%. Read: folding the 393 ancestor in strata is worth only
~+0.006 (0.53x noise SD 0.01177) over champion-only KD at 6000
steps — a hint, not a win; single-teacher dynasty stays the recipe.
Champion dynastyghost384 2.9455 stands. PC 419 verified live
16:39 EST GPU88% hb_step42111 queue [415,416,417]; Thomas Kaggle
slot freed for driver refill, STATE/QUEUE owed driver (two-writer).
