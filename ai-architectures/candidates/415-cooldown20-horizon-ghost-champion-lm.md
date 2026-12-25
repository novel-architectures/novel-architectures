# 415 COOLDOWN-20 x HORIZON GHOST (longer WSD cooldown at champion horizon, falsifier-first)
DESIGNED Dec 25, 2026 ~16:20 EST, design batch 415-417 behind
414 DYNASTY GEN2 (training) > 399 on the PC local queue. Driver
assigns/queues; spec only, runner NOT built, nothing launched.
Champion xxxlongghost384 tail64 2.9901 (392, 48000 steps; raw
final 2.9561). Next candidate after this batch is 418.

## Plain verdict / prediction
397 priced the anneal: ship-raw beat tail-average by +0.03206,
so where the schedule lands matters as much as a mechanism
add-on ever did. Champion WSD spends only the last 4800 of
48000 steps (10%) cooling down. This leg prices doubling the
cooldown to 9600 steps (20%, stable phase shortened to match,
total steps/tokens unchanged): more steps at decaying lr to
settle into the basin the raw final ships from. Predicted gap
+0.015, P(PASS) ~25%, P(clear 12k falsifier) ~40%. Honest base
rate: recipe tweaks at horizon are mixed (357 KD-curriculum
+0.00691 killed-by-band, 382 small-batch +0.00846
killed-by-band, 394 Muon -0.08709 kill) against horizon/dynasty/
ship-raw paying; a schedule-shape tweak is closer to the first
group, hence the cheap falsifier before any 48000 spend.
Novelty honest: WSD/cooldown tuning is published recipe work;
ours is pricing it at matched bytes in the ghost shape.

## Falsifier gate FIRST (~1h PC, seed0 only)
Both arms at 12000 steps, schedules scaled proportionally:
treatment warmup400, stable to 9600, linear cooldown to 0 at
12000 (20%); control warmup400, stable to 10800, cooldown to
12000 (10%, champion shape scaled). Same teach512 teacher
(3000 steps in-leg, shared, discarded), same batches/init,
KD 0.5CE + 0.5*T^2*KL T=2 both arms. Gate: PROMOTE-TO-48000
only if falsifier gap (control - treatment, tail64) > +0.01
AND leak 0 both arms. Gap <= +0.01 = FALSIFIER-KILL, 48000 leg
NOT spent, no cooldown-fraction variants (15%/30%/cosine)
under this number. Falsifier numbers are gate-only, never
reported as a result or crown basis.

## Arms (48000 leg, per seed, identical batches across arms)
- Treatment: cool20ghost384, exact champion shape/ledger,
  fresh init, 48000 steps, WSD warmup1600 stable to 38400
  linear cooldown to 0 at 48000, KD from teach512 (3000 steps
  in-leg per seed, discarded) identical to control.
- Control: xxxlongghost384, exact 392 recipe, 48000 steps,
  WSD warmup1600 stable to 43200 linear cooldown to 0 at
  48000, same teacher/KD, abs reference 2.9901.
- BOTH arms: same lr probe grid {0.625, 1.25, 2.5}e-3 x400 on
  seed0 (falsifier stage reuses the probe winners; no re-probe
  at 48000), winner locked per arm for both seeds, no
  extension/edge/re-probe.
- Ship-raw primary per 397: raw final val64 is the deployment
  readout for both arms; tail64 (7 tail snaps 38400..48000)
  recorded and carries band arithmetic, matching champion
  basis. If raw and tail disagree, both reported as-is; no
  tail-average rescue wording.

## Shape / byte ledger (audited, asserted in runner)
Exact champion both arms: d384, 10blk, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B,
entropy-noise disclosure as 379/385/393/414, coded saving
>=8% gated. Teacher not stored either arm. Actual coded bytes
measured; leak 0, packed/materialized match (0.005), coder
roundtrip.

## Bands (pre-registered, do not move)
Gap = control tail64 - treatment tail64 (48000 leg).
- PROMOTE seed0 gap0 > +0.01 + gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs treatment tail64
  <= 3.0136 (2.9901 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 < -0.01. Otherwise KILLED-BY-BAND.
- Crown only if treatment tail64 < 2.9901 (champion
  xxxlongghost384). Ship-raw reported alongside, never
  substituted for the crown basis after the fact.
- No rescue: no cooldown fraction/shape, warmup, peak-lr, or
  stable-length variants under this number, falsifier or full.

## Gates
Leak 0 both arms/stages (teacher forward causal, same stream);
packed/materialized match; coded saving >=8%; stored ledger
identity; batch/init identity per seed; schedule-shape assert
in runner (lr at steps 38400/43200/48000 logged both arms,
treatment lr < control lr throughout 38400..43200 window or
ENGAGEMENT-FAIL recorded alongside band verdict); heartbeat
wired; NaN/state-norm fail-fast guards as 392. Shuffled-scale
collapse recorded-not-gated per 397 precedent.

## Compute disclosure
Student tokens/steps matched exactly at each stage (12000
falsifier, 48000 full) — compute-matched recipe test. Teacher
compute identical both arms. Inference identical to champion.

## Cost / ETA
PC slot only, $0. Falsifier ~1h (teach3000 + probes 2x1200 +
12000 + 12000 student steps). If promoted: seed0 48000 pair
~3.5-4.5h, full two-seed ~7-9h PC. Queue behind 399/414;
local queue chains it, never started by hand.

## Runner
kaggle/kernel-415-pc/ cloned from run_392.py lineage with
BatchStream, both-arm lr probe, falsifier stage first with
fail-closed gate before the 48000 stage unlocks. VERIFY_ONLY
asserts ledger, schedule shapes, smoke KD step finite.
