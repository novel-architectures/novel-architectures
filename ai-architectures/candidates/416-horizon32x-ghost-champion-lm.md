# 416 HORIZON-32X GHOST (one more doubling: 96000 steps at champion bytes)
DESIGNED Dec 25, 2026 ~16:20 EST, design batch 415-417 behind
414 DYNASTY GEN2 (training) > 399 on the PC local queue. Driver
assigns/queues; spec only, runner NOT built, nothing launched.
Champion xxxlongghost384 tail64 2.9901 (392, 48000 steps; raw
final 2.9561). Next candidate after this batch is 418.

## Plain verdict / prediction
Horizon is the only lane that has paid every time it was
tested: gains per doubling +0.119 / +0.081 / +0.057 / +0.037
(373/379/385/392), shrinking but never negative, while
mechanism/size add-ons are 0-for-many and the Scrap mechanism
lane is 0-for-30+. This leg prices the next doubling, 48000 ->
96000 steps, everything else champion-identical. Extrapolating
the shrink ratio (~0.65x per doubling) predicts gap +0.020,
P(PASS) ~35% — PASS needs mean > +0.0235, so the honest read
is a coin-flip weighted against, with crown (abs < 2.9901)
more likely than PASS since any positive gap vs the in-leg
48000 control plausibly lands under the champion number.
Named risk: memorization at ~2x the epochs of 392 (scaled
DeltaNet memorized hard at ~65 epochs in the Dec 18 rung);
KD soft targets have so far blunted that, unproven at 96000.
Novelty honest: longer training is not novel; ours is pricing
the horizon curve to its knee at matched stored bytes, which
decides whether the vessel recipe budgets 48k or 96k steps.

## Arms (per seed, identical batches over the shared prefix)
- Treatment: xxxxlongghost384, exact champion shape/ledger,
  fresh init, 96000 steps, WSD warmup1600 stable to 86400
  linear cooldown to 0 at 96000 (cooldown 9600 = 10%, champion
  fraction held), KD 0.5CE + 0.5*T^2*KL T=2 from teach512
  (3000 steps in-leg per seed, discarded).
- Control: xxxlongghost384, exact 392 recipe, 48000 steps,
  WSD warmup1600 stable to 43200 cooldown to 0 at 48000, same
  teacher/KD, abs reference 2.9901. Control batches are the
  first 48000 of the treatment stream (same seed/order), so
  the pair is prefix-matched.
- BOTH arms: same lr probe grid {0.625, 1.25, 2.5}e-3 x400 on
  seed0, winner locked per arm for both seeds, no
  extension/edge/re-probe. (Peak lr is NOT scaled with horizon;
  pricing that is a different candidate.)
- Ship-raw primary per 397: raw final val64 deployment readout
  both arms; tail64 recorded and carries band arithmetic —
  treatment tail snaps 76800..96000 (7 snaps, same relative
  positions as champion 38400..48000), control as 392. Raw/tail
  disagreement reported as-is, no tail-average rescue.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B,
entropy-noise disclosure as 379/385/393/414, coded saving
>=8% gated. Teacher not stored either arm. Actual coded bytes
measured; leak 0, packed/materialized match (0.005), coder
roundtrip. Stored bytes identical; only training length moves.

## Bands (pre-registered, do not move)
Gap = control tail64 - treatment tail64.
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.0136 (2.9901 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND (a small
  positive gap under PASS still prices the knee; it does not
  earn a 192000-step leg under this number).
- Crown only if treatment tail64 < 2.9901 (champion
  xxxlongghost384), compute-unmatched disclosed in the crown
  line itself. Ship-raw alongside, never substituted after.
- No rescue: no 72000-step middle horizon, peak-lr scaling,
  cooldown-fraction, or early-stop variants under this number.
  Horizon-64X only as a NEW number earned by PASS here.

## Gates
Leak 0 both arms; packed/materialized match; coded saving
>=8%; stored ledger identity; batch-prefix/init identity per
seed (asserted hash of first-48000 batch stream); heartbeat
wired with step checkpoints at 48000/72000/96000 logged
(diagnostic only, no early verdict); NaN/state-norm fail-fast
guards as 392; train/val gap logged at checkpoints to price
memorization honestly. Shuffled-scale collapse
recorded-not-gated per 397 precedent.

## Compute disclosure
Compute-UNMATCHED by design, disclosed up front: treatment
96000 student steps vs control 48000, same tokens/step, same
stored bytes, inference identical to champion. This prices
training length, not a compute-matched recipe gain; the
lineage 3.5083 -> 2.9901 already carries this disclosure and
this leg extends it, never re-labels it.

## Cost / ETA
PC slot only, $0. Per seed teach3000 + probes (seed0 only,
2x1200) + 96000 + 48000 student steps with teacher forwards.
Seed0 ETA ~5.5-7h, full two-seed ~11-14h PC — the expensive
leg of this batch; queue it after 415's falsifier so the fast
option runs first. Local queue chains it, never by hand.

## Runner
kaggle/kernel-416-pc/ cloned from run_392.py with
BatchStream(96000) treatment / prefix-matched 48000 control,
both-arm lr probe. VERIFY_ONLY asserts ledger, batch-prefix
hash identity, schedule endpoints, smoke KD step finite —
fail-closed pre-leg. Checkpoint/resume must survive a gaming
pause without restarting the 96000 arm from scratch if the
runner supports it; if not, that risk is disclosed in QUEUE.
