# 379 HORIZON-4X GHOST (train the student 4x, ship same bytes)
QUEUED Dec 23, 2026 (driver-assigned 379, QUEUE row Q-proof-379,
PC after 378). Numbered from
candidates/DESIGN-horizon4x-ghost-champion-lm.md; implementation
built and locally verified Dec 23 ~15:50 EST (see below).
Champion longghost384 tail64 3.1650 (373 HORIZON GHOST PASS:
6000 vs 3000 student steps, mean gap +0.11925, identical stored
bytes, compute-unmatched). Question: does 6000->12000 keep paying
or is horizon saturated at this shape/data? Predicted gap vs
longghost control +0.045 (range +0.02..+0.075), P(PASS >+0.0235)
~70%, P(<+0.01 saturated) ~15%. Power-law diminishing returns
assumed; see continuous-engine/logs/direction-check-2026-12-23-horizon.md.

Arms (per seed, identical init/batches across student arms):
- teach512 teacher: exact 345/373 recipe, 3000 steps in-leg per
  seed, discarded at export. No bigger teacher (361 closed).
- Control: longghost384, 6000 steps, exact 373 champion recipe
  in-leg (WSD warmup200 stable5400 cooldown6000, lr1.25e-3).
- Treatment: xlongghost384, 12000 steps, WSD stretched 2x vs
  control (4x vs 3000 baseline; warmup400 stable10800 cooldown
  12000), same lr peak, same KD weight/temperature (0.5CE +
  0.5*T^2*KL, T=2), same data stream extended (first 6000 batches
  identical to control; 2x tokens seen vs control is the
  treatment, disclosed).
- Diagnostic seed0 only: xlongplain384 CE-only 12000 steps,
  prices horizon without KD at 4x (373: longplain6000 3.1897,
  KD gap at 2x +0.0247). Skipped on seed1 by spec.

Shape / ledger: exact champion stored shape/bytes, params
12,486,000, state S 122,880, est-coded 3,443,486B, cap
3,442,470B, coded saving >=8% gated, entropy-noise cap disclosure
as 373 (coded 3,443,702/3,443,704B). No new parameters, no byte
change.

Bands (pre-registered, do not move):
- PROMOTE seed0 gap0 (longghost384 - xlongghost384, tail64)
  >+0.01 + gates -> seed1.
- PASS two-seed mean gap >+0.0235 AND abs <=3.1885
  (longghost 3.1650 + 0.0235).
- KILL seed0 gap0 <-0.01. Two-seed mean +0.01..+0.0235 =
  killed-by-band, horizon real but sub-band; 6000 stays recipe.
- Gap <+0.01 seed0 = horizon saturated; no 8x test, no rescue
  (no lr/WSD/KD-weight variants under this number).

Gates: leak 0 all arms; packed-match; coder roundtrip exact;
batch/init identity across arms per seed; teacher/student smoke;
VERIFY_ONLY pass before training (watchdog verify-then-train
chain); heartbeat wired; shuffled-scale recorded-not-gated per
373 precedent.

Compute disclosure (required in summary and any report):
compute-unmatched, identical stored bytes, treatment trains 2x
student steps vs control and 4x vs original ghost384, sees 2x
tokens vs control. Vessel framing only: train longer offline,
ship identical bytes. Never quote as equal-compute win.

Cost: seed0 ~35-45min PC, full two-seed ~70-90min at measured
pace (373 full leg 4203s). PC slot only; Kaggle parked to Dec 26,
AWS spend $150.4/$200 untouched.

## Implementation (built Dec 23, 2026)
Prebuilt runner dir kaggle/kernel-379-pc/ (the exact pattern
pc_slot_watchdog.launch_next requires):
- run_379.py — derived from kaggle/kernel-373-pc/run_373.py by
  arm shift (longghost384->xlongghost384 12000, ghost384->
  longghost384 6000 exact 373 recipe, longplain384->
  xlongplain384 12000 seed0-only), abs band 3.3036->3.1885,
  TRAIN_BATCHES extended 6000->12000 (batch stream seeds
  1000+s, first 6000 identical across arms), tail snaps
  proportional (12000: 9600..12000 step400; 6000: 4800..6000
  step200), warmup = total//30 (400/200), diagnostic skipped
  on seed1, KD-gap secondary readout computed from seed0
  headline (diagnostic absent on seed1), timing projection
  updated for seed0+seed1 arm steps. Same code paths, gates,
  heartbeat, checkpoint and summary shape as 373 (gap0/gap1/
  mean_gap/gap_longghost384_minus_xlongghost384, verdict
  PASS/KILL/KILLED-BY-BAND, promote_gap_min, total_seconds).
- run379.sh / run379verify.sh / register379.ps1 — 378 pattern
  with 379 paths (OUTDIR out379, heartbeat-379.json,
  USE_COMPILE=0, tasks 'Cosmo Train 379' + 'Cosmo Train 379
  Verify').

Local verification (VM, no GPU/torch available): py_compile OK;
bash -n OK on both shell scripts; AST-extracted ARM_RECIPES /
VERDICT_SPEC checked (arm steps 12000/6000/12000/teach3000,
warmups 400/200/400, lr1.25e-3 all students, params 12,486,000
and est-coded 3,443,486B all student arms, abs<=3.1885,
PROMOTE>+0.01, KILL<-0.01, coded cap 3,442,470 saving>=8%);
extracted sched_mult/tail_snaps executed (warmup ends, stable
to 10800/5400, cooldown midpoint 0.5 at 11400, 0 at end; tail
snaps exact); ledger arithmetic (est-coded saving vs 2-bit
15.29%); stale-reference scan clean (remaining '373' mentions
are intentional recipe/base references). NOT verified locally:
VERIFY_ONLY itself (needs PC CUDA + torch + FLA; main() asserts
CUDA) — it runs on the PC in the watchdog verify-then-train
chain before training, same as 373-378. Preloaded 12000 train
batches sit on GPU (~0.8GB at batch32 seq256 int64), fine on
the 16GB card.

## Driver action owed
None for launch mechanics: slots.json already queues 378>379
and pc_slot_watchdog auto-copies/registers/verifies/launches
the prebuilt runner when 378 collects (driver sole writer of
slots.json/STATE/QUEUE; this file does not edit them). Driver
to confirm at collect time that queue_after for the next launch
includes 380/381 once designed/queued, so the slot never idles
after 379. Watchdog ETA default is launch+55min; a promoted
379 full leg runs ~70-90min, so driver may want to note the
longer ETA in slots.json after launch (heartbeat freshness,
not ETA, governs the running state).
