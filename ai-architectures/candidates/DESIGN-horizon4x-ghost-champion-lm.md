# DESIGN (unnumbered, driver assigns) — HORIZON-4X GHOST

Status: ready to queue. Recommend driver assign 379 (next candidate
per slots.json Dec 23 2026). Do not launch from this file; driver
owns numbering and STATE/QUEUE.

## Question
373 proved 3000->6000 student steps gains +0.1157 at identical
stored bytes (longghost384 3.1650 vs ghost384 3.2807 in-leg).
Does 6000->12000 keep paying, or is horizon saturated at this
shape/data? Predicted gap vs longghost control +0.045
(range +0.02..+0.075), P(PASS >+0.0235) ~70%, P(<+0.01 saturated)
~15%. Power-law diminishing returns assumed; see
continuous-engine/logs/direction-check-2026-12-23-horizon.md.

## Arms (per seed, identical init/batches across student arms)
- teach512 teacher: exact 345/373 recipe, trained in-leg per seed,
  discarded at export. No bigger teacher (361 closed).
- Control: longghost384, 6000 steps, exact 373 recipe in-leg.
- Treatment: xlongghost384, 12000 steps, WSD stretched 2x vs
  control (4x vs 3000 baseline; warmup 400), same lr peak, same KD
  weight/temperature, same data stream extended (2x tokens seen
  vs control — this is the treatment, disclosed).
- Diagnostic seed0 only: xlongplain384 CE-only 12000 steps, prices
  horizon without KD at 4x (373: longplain 3.1897, KD +0.0247).

## Shape / ledger
Exact champion stored shape/bytes, est-coded 3,443,486B precedent,
coded saving >=8%, entropy-noise cap disclosure as 373 (coded
3,443,702/3,443,704B). No new parameters, no byte change.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap vs longghost control >+0.01 + gates -> seed1.
- PASS two-seed mean gap >+0.0235 AND abs <=3.1885
  (longghost 3.1650 + 0.0235).
- KILL seed0 gap <-0.01. Gap +0.01..+0.0235 two-seed =
  killed-by-band, horizon real but sub-band; 6000 stays recipe.
- Gap <+0.01 seed0 = horizon saturated; no 8x test, no rescue
  (no lr/WSD/KD-weight variants under this number).

## Gates
Leak 0 all arms; packed-match; coder roundtrip exact; batch/init
identity across arms per seed; teacher/student smoke; VERIFY_ONLY
pass before training (watchdog launch chain); heartbeat wired;
shuffled-scale recorded-not-gated per 373 precedent.

## Compute disclosure (required in summary and any report)
Compute-unmatched: identical stored bytes, treatment trains 2x
student steps vs control and 4x vs original ghost384, sees 2x
tokens vs control. Vessel framing only: train longer offline,
ship identical bytes. Never quote as equal-compute win.

## Cost
Seed0 ~35-45min PC, full two-seed ~70-90min at measured pace
(373 full leg 4203s). PC slot only; Kaggle parked to Dec 26.

## Compute-matched decider (owed, queue after 374-378 verdicts)
Question: is wall-clock better spent on horizon or mechanism?
Design: equal PC wall-clock (~80min) two ways — (A) xlongghost
12000-step recipe as above; (B) best surviving mechanism from
374-378/FABRIC stacked on longghost 6000-step recipe, two seeds.
Same stored-byte cap, same teacher, bands PASS >+0.0235 vs
longghost control, abs gate per champ at launch. If no mechanism
survives screening, decider defaults to 12000 vs 6000+ensemble-of-2
at disclosed 2x stored bytes (not byte-equal; label as such) or is
parked until a mechanism pass exists. Do not run decider before
374-378 verdicts; there is nothing to stack yet.
