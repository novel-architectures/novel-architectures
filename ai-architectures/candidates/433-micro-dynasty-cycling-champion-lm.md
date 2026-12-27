# 433 MICRO-DYNASTY CYCLING (two 6000-step generations vs one 12000-step generation, matched compute)
DESIGNED Dec 26, 2026 ~19:20 EST, design batch 431-433 refilling
shallow queue (depth 2, minimum 3; PC 427 GEN4 running queue
[416,417], Andrew 429 RAW-TEACHER, Thomas 426 ENSEMBLE-TEACHER,
refills 428 building + 430 queued). Spec only: runner NOT built,
nothing launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 / ship-raw 2.8964 (419, 48000
steps) is NOT the control — matched-compute recipe-pricing
falsifier, labeled as such; it cannot crown. Spend $151.71/$200,
Kaggle-free leg. Slot recommendation: next free Kaggle slot
after 431/432 (either account; PC acceptable behind 416/417 but
Kaggle frees PC for horizon legs).

## Plain verdict / prediction
Dynasty generations are 48000 steps because horizon scaling paid
(392/414/419), but nobody has priced generation LENGTH against
generation COUNT at matched compute: is one long generation
better than two short generations back-to-back, where the second
student is taught by the first? If born-again compounding is
the active ingredient, cycling faster should win per step and
future generations should shorten; if horizon depth is the
active ingredient, one long gen wins and 48000 stays. This is
the scheduling question under the whole dynasty lane, priced
cheap at falsifier scale. Treatment microdyn384: gen A fresh
6000 steps KD from frozen 414 champion, then gen B fresh 6000
steps KD from frozen gen A (seed-matched); total student steps
12000, teacher forwards 12000. Control longdyn384: fresh 12000
steps KD from frozen 414 champion throughout; student steps
12000, teacher forwards 12000. Matched exactly on student
steps/tokens/bytes/teacher forwards; only the mid-point
generation boundary (fresh re-init + teacher swap at step 6000)
differs. alpha0.5/lr2.5e-3/wd0.01/T=2 locked (423/422/425; 430
prices T separately). Schedule fairness stated up front: each
micro gen runs its own full WSD (warmup200, cooldown to 0 at
6000) and control runs one WSD over 12000 (warmup200, stable to
10800, cooldown to 0 at 12000) — the extra cooldown/rewarm is
part of what a generation boundary IS, not a confound to remove.
Predicted gap +0.010 (range -0.020..+0.040), P(PROMOTE
gap0>+0.01) ~45%, P(PASS 2-seed mean>+0.0235) ~22% vs
recipe-lane base rate (421/422/423/424/425 sub-band; dynasty
compounding itself +0.04458/+0.04852 at 48000 is the reason
this is priced above a generic knob). Honest risk: gen A is a
weak teacher (~3.15 tail64 class vs 414's 2.9455), so gen B
learns from a much worse teacher than control's — if micro
still wins, compounding is strong; if it loses, the loss may be
teacher-quality, and the spec says so rather than rescuing with
longer micro gens. Novelty honest: born-again networks /
iterated distillation published; ours is pricing cycle length
inside the exact ternary DeltaNet ghost dynasty. Independent of
426/428/429/430 outcomes (single same-seed 414 teacher, WT2,
T=2 locked either way).

## Arms (per seed, identical bytes; gen B init = fresh, seed+1000 offset pre-registered so it never reuses gen A/control init)
- Treatment microdyn384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880). Gen A: 6000 steps WSD warmup200 stable to 5400
  cooldown to 0 at 6000, batch32 seq256, loss 0.5CE +
  0.5*T^2*KL T=2, teacher frozen 414 champion seed-matched
  hash-gated (charlesblob/arch-424-ckpts per 429; failure =
  VOID). Save gen A latents (raw + tail, hash both; tail
  teaches gen B, matching current dynasty default — 429 prices
  raw separately). Gen B: fresh init, identical 6000-step
  recipe, teacher = frozen gen A tail latents. Gen B tail64
  carries the verdict; gen A tail64/ship-raw logged.
- Control longdyn384: identical shape/ledger/init to gen A,
  12000 steps single WSD warmup200 stable to 10800 cooldown
  to 0 at 12000, same loss/locks, teacher frozen 414 champion
  throughout. Tail snaps 10800..12000 step200 (7 snaps, same
  count as micro gen B's 4800..6000).
- LR probe: NONE (champion locks both arms; probe would
  confound cycle length). Stability: grad clip / fail-fast
  inherited from 424/426/430 runner, ship-raw recorded all
  students; tail64 carries bands. Leak 0 all students +
  teachers at load (gen A leak-checked before teaching gen B).

## Bands (pre-registered, do not move; recipe-pricing)
Gap = longdyn384 tail64 - microdyn384 (gen B) tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 full treatment+control
  in-leg (elapsed-time quota guard fixed pre-push, elapsed-
  only; guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment (gen B) tail64 <= 3.1200 (pre-registered ceiling:
  428's 12000-step dynasty ceiling, same total student steps;
  gap carries verdict) + gates both seeds. Else
  KILLED-BY-BAND.
- KILL gap0 <= +0.01: micro-cycling does not pay at falsifier
  scale; long generations stay the dynasty schedule, no
  micro-gen-length (3x4000, 2x12000) or teacher-quality rescue
  under this number. A PASS earns a driver-owned generation-
  length decision for post-427 generations under a new number
  (e.g. 2x24000 vs 1x48000 at proof scale), not an immediate
  schedule change.

## Gates
Leak 0 gen A + gen B + control + teachers; packed/materialized
match gen B + control; coded saving >=8% (entropy-noise
disclosed-not-gated, 414 precedent); ledger identity all
students; step/token/teacher-forward counters asserted equal
treatment vs control in summary (12000/12000); gen A latent
hash asserted as gen B teacher in runner verify, fail-closed.

## Runner / cost / ETA
Clone kaggle/kernel-430-kaggle (424/426 lineage) ->
kaggle/kernel-433-kaggle/run_433_kaggle.py; changes: sequential
gen A -> gen B treatment with latent handoff, 12000-step
control arm, matched-compute counters, bands. CPU-verify
py_compile + AST + diff-audit (VM has no torch, disclosed).
Quota guard before push: arch-tick spend --est 0 --kaggle-hours
7 --kaggle-account <slot> must exit 0; log push in
logs/kaggle-queue-timing.md. Cost $0 AWS. ETA: seed0 treatment
2x6000 + control 12000, all with teacher forwards, ~3.0-3.4h
from start; full ~6.0-6.8h if PROMOTE seed1, plus Kaggle
queue wait.
