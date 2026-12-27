# 428 FRESH-DYNASTY WT103 (Thomas's fresh-data lane, on top of dynasty)
DESIGNED Dec 26, 2026 ~17:50 EST, design batch 428-430 refilling
shallow queue (PC [427 Dynasty Gen4, 417 Long-Teacher] behind 416
Horizon-32X running; Andrew 425 WD ETA ~20:00, Thomas 426
Ensemble ETA ~21:45 Dec 26). Spec only: runner NOT built, nothing
launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 (419, 48000 steps, ship-raw
2.8964) is NOT the control — 12000-step recipe-pricing falsifier
pair, labeled as such; it cannot crown. Spend $151.71/$200,
Kaggle-free leg. Slot recommendation: THOMAS Kaggle tonight
~21:45 (corpus prep + dataset upload need the extra ~1.75h;
Andrew's ~20:00 slot gets 429, runner-only build). If prep is
not frozen/hashed by push time, swap 430 into Thomas's slot and
428 goes next free — do not push an unhashed corpus.

## Plain verdict / prediction
Dynasty is the only lane still compounding (393 +0.02816, 414
+0.04458, 419 +0.04852 vs fresh-teacher control), and it does it
by re-reading the same 10.93M WT2 train chars for 36 epochs at
48000 steps. Thomas's call earlier today: fresh/more training
data on top of dynasty is the highest-value untested lane. The
two prior fresh-data attempts do NOT price this: 386 Ocean Ghost
died no-verdict (both arms ~+0.23 off champion, KD-final
0.36-0.39 vs champion ~0.13, CUDA deaths — runner anomaly, its
+0.02575 seed0 gap is not evidence); 396 Ocean-Anneal falsifier
failed at 6000 steps on the ocean-only diagnostic (+0.25995
behind control, gate within 0.15) while the mixture arm itself
was +0.00988 — SimpleWiki is off-distribution for WT2 and 6k
steps (4.5 epochs) is the frame where fresh data should help
least. 428 fixes all three faults: (1) corpus is WikiText-103
train (541MB on disk, data/wikitext103-raw-v1/train.txt), native
WT formatting/distribution, not SimpleWiki; (2) the frozen 414
dynasty teacher labels EVERY batch including fresh batches
(396 was CE-only on ocean, teacher never saw it) — dynasty
teacher + fresh text is the actual Thomas lane; (3) frame is
12000 steps (control = 9 epochs WT2), where repetition starts
to bind, not 6000. Predicted gap +0.020 (range 0.000..+0.045),
P(PROMOTE gap0>+0.01) ~55%, P(PASS 2-seed mean>+0.0235) ~35%.
A PASS earns a 48000-step fresh-dynasty generation as a NEW
number, where 36-epoch repetition makes the predicted prize
+0.04..+0.08 — the largest ceiling left in the run. Novelty
honest: fresh data + distillation are published (Muennighoff
repetition law, born-again KD); ours is dynasty-teacher-labelled
fresh in-distribution data at matched stored bytes in the pure
ternary DeltaNet ghost. Independent of 425 WD / 426 ensemble
outcomes tonight: wd0.01 and single-teacher locked either way;
a 425/426 PASS stacks later under a new number, never by
editing this spec after data.

## Corpus (prep owed, freeze + hash before push)
- Source: WT103 train.txt only. WT103 valid/test are the WT2
  valid/test files (sizes match) and are NEVER trained on.
- Decontamination: drop any article/paragraph sharing a
  13-word gram with WT2 valid+test (0 hits required, manifest
  logged); also drop WT2-train articles so the fresh pool is
  genuinely fresh (WT2 exposure comes from the WT2 stream).
- Cap fresh pool at ~120M chars (ids int16 ~240MB Kaggle
  dataset), paragraph dedup, frozen + sha256 hashed
  (txt/ids/manifest) before VERIFY_ONLY; hash mismatch = VOID.
- Encode with the WT2 stoi (vocab 1153 asserted); unseen chars
  map to space id, unseen fraction logged, gate <0.1%.
- Format fractions (space/punct) vs WT2 train within ~0.01 —
  expected by construction, asserted anyway (396 lesson).

## Arms (per seed, identical student init/bytes/schedule)
- Treatment freshdyn384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), 12000 steps WSD warmup400 stable to 10800 linear
  cooldown to 0 at 12000, batch32 seq256, loss 0.5CE +
  0.5*T^2*KL T=2, alpha0.5 locked (423), lr2.5e-3 locked (422
  ceiling), wd0.01 locked. KD teacher frozen 414 champion
  checkpoint seed-matched, hash-gated (charlesblob/arch-424-ckpts
  dataset, 414 s0 ecf5a7d5... s1 b0517f32...; failure = VOID, no
  substitute). Batch mixture: fresh fraction decays linearly
  0.85 -> 0.0 across steps 0..10800 (integral ~38% fresh chars,
  ~46M fresh chars seen <0.4 epoch of pool, still fresh),
  WT2-only cooldown 10800..12000. Teacher forward on all
  batches, fresh included.
- Control dyn384: identical everything, WT2-only batches all
  12000 steps, same frozen 414 teacher. Only the batch source
  differs. WT2 batch stream identity asserted for the WT2 slots
  treatment draws; fresh stream seeded per seed, logged.
- LR probe: NONE either arm (lr2.5e-3 champion lock; a probe
  would confound the data question, 421/425 precedent).
  Stability: warmup400, grad clip / fail-fast guards inherited
  from 424/426 runner, tail64 snaps 9600..12000 step200,
  ship-raw final val64 recorded both arms; tail64 carries bands.
- Teacher-quality / in-distribution gate FIRST (cheap, seed0,
  before any student step): frozen 414 teacher ppl on a fresh
  sample vs its WT2 val ppl; PROCEED only if fresh ppl within
  +0.15 of WT2 val (SimpleWiki ocean-only was +0.26 behind at
  student level — this gate kills an off-distribution corpus
  for ~minutes, not a leg). Gate fail = CORPUS-GATE-KILL, no
  student spend, no corpus/mixture rescue under this number.
- 386-anomaly gates: teacher identity (414 hash + leak 0 at
  load), KD-final logged both arms (champion range, not
  0.36-0.39), control seed0 tail64 sanity vs 424 single384
  3.1495 at 6000 (12k control must be clearly better, else
  VOID runner fault, never a kill).

## Bands (pre-registered, do not move; recipe-pricing at 12000)
Gap = dyn384 tail64 - freshdyn384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 pair in-leg
  (elapsed-time quota guard fixed pre-push, elapsed-only;
  guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment tail64 <= 3.1200 (pre-registered ceiling estimate
  for 12k dynasty frame, disclosed as estimate; gap carries
  the verdict) + gates both seeds. Else KILLED-BY-BAND.
- KILL gap0 <= +0.01: at 9-epoch control frame with an
  in-distribution corpus and dynasty-labelled fresh batches,
  no clear edge closes the fresh-data lane at this scale —
  no mixture-ratio/corpus/anneal-shape rescue. (396's +0.00988
  at 6k off-distribution does not earn a second rescue.)
- Crown: none possible at 12000 steps. PASS earns 48000-step
  fresh-dynasty as a NEW number.

## Gates
Leak 0 both arms (teacher leak-checked at load); packed/
materialized match; coded saving >=8% (cap entropy-noise
disclosed-not-gated, 414 precedent); ledger identity both
arms; init identity; mixture integral logged (target ~38%
fresh chars, asserted +-1pt); decontamination manifest 0 hits;
corpus hash gate; teacher fresh-ppl gate above. Shuffled-scale
recorded-not-gated per precedent.

## Runner / cost / ETA
Clone kaggle/kernel-426-kaggle (424 lineage, 414 ckpts already
mounted) -> kaggle/kernel-428-kaggle/run_428_kaggle.py; changes:
12000-step schedule, mixture sampler over fresh ids + WT2
stream, corpus/teacher gates, arm names, bands. CPU-verify
py_compile + AST + diff-audit (VM has no torch, disclosed).
Quota guard before push: arch-tick spend --est 0
--kaggle-hours 7 --kaggle-account thomas must exit 0; log push
in logs/kaggle-queue-timing.md. Cost $0 AWS. ETA: corpus prep
~0.5-1h CPU + upload; seed0 pair 2x12000 student + teacher
forwards ~2.4-3h from start, full ~5-6h if PROMOTE seed1,
plus Kaggle queue wait.

## Result
- 428 FRESH-DYNASTY WT103 CORPUS-GATE-KILL Dec 26, 2026 ~21:11 EST (instant hook, Thomas Kaggle, 660.2s, no student step): frozen 414 teacher fresh-WT103 ppl 3.1148 vs WT2 val ppl 2.9414, diff +0.17339 vs pre-registered gate +0.15 FAIL by 0.02339; freshdyn384/dyn384 both null CORPUS-GATE-KILL before any student spend, corpus 118.7M chars decontam 0 hits hash-gated. Lane not priced: WT103 fresh data is off-distribution for the 414 teacher at this gate, no mixture/corpus/anneal rescue under this number; champion 419 dynastyghost384 2.9416 stands. Thomas slot refilled 430 KD-TEMP1 pushed ~21:13 EST QUEUED verified, guard exit0 4h; PC held gaming queue [416,417], Andrew 429 running, AWS 427 running ETA seed0 ~04:55/full ~13:25 EST Dec27.
