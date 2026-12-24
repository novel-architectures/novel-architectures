# 385 HORIZON-8X GHOST (train the student 8x, ship same bytes)
DESIGNED Dec 23, 2026 ~21:47 EST (driver-assigned 385 after 379
HORIZON-4X GHOST PASS; design + runner built same night, NOT
launched — queue insertion is the driver's call, see below).
Champion xlongghost384 tail64 3.0840 (379 PASS: 12000 vs 6000
student steps, 2-seed mean gap +0.08097, identical stored bytes,
compute-unmatched, ~0.084 from under 3.0). Horizon NOT saturated
(gap >> +0.01 saturation line), so the live question is whether
12000->24000 keeps paying. Doubling gains so far: 3000->6000
+0.115, 6000->12000 +0.081 (ratio ~0.70 per doubling). Predicted
gap vs xlongghost control +0.05 (0.70x decay gives +0.057; range
+0.02..+0.075, repetition over WT2 is the main downside risk at
24000 steps = ~197M tokens seen), P(PASS >+0.0235) ~78%,
P(killed-by-band +0.01..+0.0235) ~15%, P(<+0.01 saturated) ~5%,
P(KILL <-0.01) ~2%. At predicted gap the champion lands ~3.034,
~0.034 from under 3.0 — still not under, but one more mechanism
win of band size would do it.

Arms (per seed, identical init/batches across student arms):
- teach512 teacher: exact 345/373/379 recipe, 3000 steps in-leg
  per seed, shared by both students, discarded at export. No
  bigger teacher (361 closed).
- Control: xlongghost384, 12000 steps, exact 379 champion recipe
  in-leg (WSD warmup400 stable10800 cooldown12000, lr1.25e-3).
- Treatment: xxlongghost384, 24000 steps, WSD stretched 2x vs
  control (8x vs 3000 baseline; warmup800 stable21600 cooldown
  24000, warmup scales with horizon as 379 did 400@12000), same
  lr peak, same KD weight/temperature (0.5CE + 0.5*T^2*KL, T=2),
  same data stream extended (first 12000 batches identical to
  control; 2x tokens seen vs control is the treatment, disclosed).
- NO CE-only diagnostic arm. 379's xlongplain diag priced KD at
  +0.0131 at 4x (373: +0.0247 at 2x) — KD value is shrinking but
  still positive, and no band or recipe decision in 385 turns on
  the 8x KD price: the ghost recipe is locked either way, and a
  near-zero 8x KD gap would only matter for a future recipe
  change, which would need its own candidate. A 24000-step diag
  costs ~41min (~27% of the 2-seed leg) for that readout. Dropped;
  secondary readout records the omission and the 379 price.

Shape / ledger: exact champion stored shape/bytes, params
12,486,000, state S 122,880, est-coded 3,443,486B, cap
3,442,470B, coded saving >=8% gated, entropy-noise cap disclosure
as 379 (coded 3,443,794/3,443,805B). No new parameters, no byte
change.

Bands (pre-registered, do not move):
- PROMOTE seed0 gap0 (xlongghost384 - xxlongghost384, tail64)
  >+0.01 + leak/packed/coded gates both arms -> seed1 immediately
  same leg.
- PASS two-seed mean gap >+0.0235 AND abs <=3.1075
  (champion 3.0840 + 0.0235) AND gates both seeds.
- KILL seed0 gap0 <-0.01. Two-seed mean +0.01..+0.0235 =
  killed-by-band, horizon real but sub-band; 12000 stays recipe.
- Gap <+0.01 seed0 = horizon saturated; no 16x test, no rescue
  (no lr/WSD/KD-weight/step/T/w variants under this number).

Gates: leak 0 all arms; packed-match; coder roundtrip exact;
batch/init identity across arms per seed; teacher/student smoke;
VERIFY_ONLY pass before training (watchdog verify-then-train
chain); heartbeat wired; shuffled-scale recorded-not-gated per
373/379 precedent.

Compute disclosure (required in summary and any report):
compute-unmatched, identical stored bytes, treatment trains 2x
student steps vs control and 8x vs original ghost384, sees 2x
tokens vs control. Vessel framing only: train longer offline,
ship identical bytes. Never quote as equal-compute win.

Cost: PC slot only; Kaggle parked to Dec 26, AWS spend
$150.4/$200 untouched. ETA scaled from 379's measured 6107.6s
(12000+6000+diag arms, 2 seeds = 59,400 effective step-units at
teacher-fwd 1.15x): 385 is 88,800 units (per seed teach3000 +
24000x1.15 + 12000x1.15, no diag), ratio 1.495x. Seed0 ~76min,
full two-seed ~2.5h (~9130s). Watchdog ETA default is launch+55min,
so driver should note the longer ETA in slots.json after launch
(heartbeat freshness, not ETA, governs running state). Preloaded
24000 train batches sit on GPU (~1.6GB at batch32 seq256 int64),
fine on the 16GB card.

## Implementation (built Dec 23, 2026)
Prebuilt runner dir kaggle/kernel-385-pc/ (the exact pattern
pc_slot_watchdog.launch_next / sync_pc_local_queue require):
- run_385.py — derived from kaggle/kernel-379-pc/run_379.py by
  arm shift (xlongghost384->xxlongghost384 24000 warmup800,
  longghost384->xlongghost384 12000 exact 379 recipe warmup400),
  diagnostic arm dropped, abs band 3.1885->3.1075, TRAIN_BATCHES
  extended 12000->24000 (batch stream seeds 1000+s, first 12000
  identical across arms), tail snaps proportional (24000:
  19200..24000 step800; 12000: 9600..12000 step400), warmup =
  total//30 (800/400), summary proof-385-summary.json, gap fields
  gap_xlongghost384_minus_xxlongghost384 / gap0 / gap1 / mean_gap,
  verdict PASS/KILL/KILLED-BY-BAND, timing projection updated
  (2 seeds x teach+24000x1.15+12000x1.15, no diag). Same code
  paths, gates, heartbeat, checkpoint and summary shape as 379.
- run385.sh / run385verify.sh / register385.ps1 — 379 pattern
  with 385 paths (OUTDIR out385, heartbeat-385.json,
  USE_COMPILE=0 FLA bf16 eager, tasks 'Cosmo Train 385' +
  'Cosmo Train 385 Verify').

Local verification (VM, no GPU/torch): py_compile OK; bash -n OK
on both shell scripts; AST-extracted ARM_RECIPES / VERDICT_SPEC /
ARM_STEPS / HB_SPEC checked (arm steps 24000/12000/teach3000,
warmups 800/400, lr1.25e-3 both students, params 12,486,000 and
est-coded 3,443,486B both student arms, abs<=3.1075 = 3.0840+
0.0235, PROMOTE>+0.01, KILL<-0.01, coded cap 3,442,470
saving>=8%); extracted sched_mult/tail_snaps executed (warmup
ends 800/400, stable to 21600/10800, cooldown midpoint 0.5 at
22800/11400, 0 at end; tail snaps exact); ledger arithmetic
(est-coded saving vs 2-bit 15.29%); stale-reference scan clean
(remaining '379' mentions are intentional recipe/base references;
no xlongplain/3.1885/proof-379 remnants). NOT verified locally:
VERIFY_ONLY itself (needs PC CUDA + torch + FLA; main() asserts
CUDA) — it runs on the PC in the watchdog verify-then-train
chain before training, same as 373-379.

## Driver action owed
Queue insertion only (driver sole writer of slots.json/STATE/
QUEUE; this file does not edit them, nothing launched). PC local
queue order is controlled by logs/slots.json pc entry
(candidate + next_queued = driver order): pc_slot_watchdog
resyncs the on-PC local-queue.json via scripts/
sync_pc_local_queue.py whenever the heartbeat queue drifts from
slots.json (merge preserves current/done/failed, copies prebuilt
runner files for every queued candidate), and pc-local-queue.ps1
on the PC chains legs locally. To insert 385 after 378 ahead of
382/383: set pc next_queued to [385, 382, 383] in slots.json
(via slot_watch.py); the watchdog's drift check then syncs the
new order + copies kernel-385-pc runner files to ai-lab, and the
local queue chains 378 -> 385 -> 382 -> 383 with no agent in the
loop. Note 382/383 recipes still reference pre-379 controls/abs
bars — re-baseline owed separately; 385 does not depend on them.
