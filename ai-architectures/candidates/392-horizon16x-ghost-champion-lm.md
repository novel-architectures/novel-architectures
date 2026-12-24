# 392 HORIZON-16X GHOST (one more doubling, straight at under 3.0)
DESIGNED Dec 24, 2026 ~14:12 EST, queue refill behind 390 > 391.
Spec only: NOT launched, runner NOT built, slots.json untouched.
Champion xxlongghost384 tail64 3.0272 (385 HORIZON-8X PASS,
24000 steps, compute-unmatched, identical stored bytes, cap
3,442,470B, ~0.027 from under 3.0, real bar ~2.0). Horizon is
the only lane paying: 373 +0.119, 379 +0.081, 385 +0.057 per
doubling (decay ~0.70). Mechanism add-ons 0-for-8, size-hunt
storage 0-for-2 (388 -0.040, 389 -0.069). Kaggle parked to
Dec 26, AWS $150.4/$200 reserve untouched.

## Plain verdict / prediction
The direct under-3.0 attack. Exact champion shape/bytes, student
horizon doubled again 24000 -> 48000 steps. Extrapolating the
measured decay: predicted gap vs 24000 control +0.040
(range +0.02..+0.06), predicted abs ~2.987, P(PASS) ~65%,
P(abs < 3.0) ~60%. This is compute-unmatched by design, same
disclosure as 373/379/385: stored bytes identical, training
compute 2x control. If gap0 < +0.01, horizon has saturated and
the lane closes at 24000; that negative is itself decisive.
Novelty honest: longer training / WSD horizon scaling is
published (Chinchilla-lineage overtraining, WSD schedules);
ours is the measured per-doubling curve inside the pure
DeltaNet ghost shape at matched stored bytes. Not an invention.

## Arms (per seed, identical batch stream prefix across arms)
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps
  in-leg per seed, shared by both students, discarded at export.
  Teacher compute disclosed, never stored.
- Control: xxlongghost384 exact 385 recipe, 24000 steps,
  WSD warmup800, lr1.25e-3, ghost KD 0.5CE + 0.5*T^2*KL T=2,
  abs reference 3.0272.
- Treatment: xxxlongghost384, exact champion shape/ledger,
  48000 steps, WSD stretched 2x vs control (warmup1600, stable
  to 43200, cooldown to 0 at 48000), same lr peak, same KD,
  batch stream extended (first 24000 batches identical to
  control; 2x tokens vs control is the treatment, disclosed).
- Candidate-only lr probe {0.625, 1.25, 2.5}e-3 x400 on
  treatment schedule prefix; control lr inherited, no probe.
  Probe divergence recorded, not rescued.
- Stability review pre-launch: lr peak unchanged from 385,
  cooldown stretched not steepened, grad clip + fail-fast NaN
  guards as 385, state-norm logging on. No new mechanism, so
  stability risk is horizon-length only (data repetition:
  WT2 stream repeats; repetition count disclosed in summary).

## Shape / byte ledger (audited, asserted in runner)
Exact champion: d384, 10blk pure DeltaNet, params 12,486,000,
state S 122,880, est-coded 3,443,486B vs cap 3,442,470B with
379/385 entropy-noise disclosure (actual coded gated, saving
>=8% vs 2-bit). No new parameters, no byte change either arm.
Actual stored bytes measured both arms; leak 0, packed/
materialized match (standing 0.005), coder roundtrip exact.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (control - treatment, tail64) > +0.01
  + all gates -> seed1 immediately same leg.
- PASS two-seed mean gap > +0.0235 AND abs <= 3.0507
  (champion 3.0272 + 0.0235 anti-drift guard) AND gates both
  seeds. Crown only if abs < 3.0272; under-3.0 crossing
  reported as its own headline readout either way.
- KILL seed0 gap0 < -0.01. Mean +0.01..+0.0235 =
  killed-by-band, horizon real but sub-band.
- Close call (mean within ~0.15 of band edge per Nov 26 rule,
  gate close_call_second_seed) already covered: PASS requires
  two seeds by construction; no third-seed rescue.
- No rescue: no 72000-step, lr, warmup, or cooldown variants
  under this number. Gap0 < +0.01 closes the horizon lane
  pending a new numbered design, not a tweak of this one.

## Gates
Leak 0 both arms; packed/materialized match; actual stored
<= cap + entropy disclosure as 385; batch/init identity per
seed (treatment stream prefix = control stream); VERIFY_ONLY
first; heartbeat wired; tail64 snapshots at 24000/36000/48000
recorded-not-gated (prices the curve shape inside the leg).

## Compute disclosure
Training compute unmatched BY DESIGN: treatment 2x control
student tokens, teacher compute shared/discarded disclosed
separate. Inference identical to champion (same shape/bytes).
Never quote as equal-compute.

## Cost / ETA
PC slot only, $0. Scaled from 385 seed0 (~1.9h at 24000+12000
arms): seed0 units ~ teach3000 + 48000 + 24000 ~ 75,000
step-units, ETA ~2.6-3.2h seed0; full two-seed ~5.2-6.4h.
Long leg: driver confirms PC window before launch; heartbeat
governs. If PC window is short, 393/394 (shorter) may jump
ahead by driver decision, recorded in QUEUE.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc pattern into kaggle/kernel-392-pc/.
Changes: treatment steps 48000, WSD stretch 2x, control arm
24000 (385 treatment recipe), tail snapshots, summary bands
above. VERIFY_ONLY asserts ledger, schedule endpoints
(warmup1600/stable43200/cooldown0), stream-prefix identity.

## Driver action owed
Build runner while 390/391 train, verify locally, queue order
390 > 391 > 392 > 393 > 394 unless PC-window reorder recorded.
Nothing launched by this spec; slots.json is the driver's alone.
