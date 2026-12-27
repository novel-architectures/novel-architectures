# 429 RAW-TEACHER DYNASTY (teach from ship-raw weights, not tail-average)
DESIGNED Dec 26, 2026 ~17:50 EST, design batch 428-430 refilling
shallow queue (PC [427 Dynasty Gen4, 417 Long-Teacher] behind
416 Horizon-32X running; Andrew 425 WD ETA ~20:00, Thomas 426
Ensemble ETA ~21:45 Dec 26). Spec only: runner NOT built, nothing
launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 (419, 48000 steps, ship-raw
2.8964) is NOT the control — staged recipe-pricing falsifier,
labeled as such; it cannot crown. Spend $151.71/$200,
Kaggle-free leg. Slot recommendation: ANDREW Kaggle tonight
~20:00 (runner-only build, no corpus prep; Thomas's ~21:45
slot gets 428 which needs prep time).

## Plain verdict / prediction
Found in the runner while designing: every dynasty teacher so
far (393->414->419, and 427 Gen4 as built) is the TAIL-AVERAGED
latents. finalize() loads the 7-snap tail average into the model
before save_checkpoint() writes the latent .pt, and restores raw
only after — so the saved checkpoint, the packed codes, and the
next generation's teacher are all tail-average weights. But 397
priced the tail-average tax at +0.03206 and ship-raw is the
deployment rule: the 414 teacher's own raw val64 was
2.9037/2.9125 vs its tail 2.9416/2.9494, i.e. each generation
has been taught by a teacher ~0.037 ppl worse than the weights
we would ship. No raw-final latents were saved for 393/414/419,
so this cannot be priced from existing checkpoints — 429 prices
it self-contained in-leg (below). Predicted student gap +0.014
(teacher-quality edge ~0.037 at 48000, haircut: stage-A teacher
is a 12000-step student so its raw-vs-tail edge may differ, and
student absorption of teacher edge is partial, dynasty gaps
suggest ~0.3-0.5x transfer), P(PROMOTE gap0>+0.01) ~50%,
P(PASS 2-seed mean>+0.0235) ~25%. Payoff if PASS is outsized
for a recipe knob: free stack on EVERY future dynasty
generation (teach from raw), no extra bytes/compute. If KILL,
tail-teacher stays and the question closes cheap. Novelty
honest: ship-raw vs tail-average is 397's priced readout rule;
ours is discovering the dynasty teacher inherited the taxed
weights and pricing raw-teacher transfer. Independent of 425
WD / 426 ensemble outcomes: wd0.01, single teacher, alpha0.5,
lr2.5e-3 all locked either way.
DRIVER FLAG (not part of verdict): add raw-final latent saving
to the 427 runner before it launches (VERIFY_ONLY already
owed) and to every future runner, whatever 429 decides — raw
latents are currently thrown away every leg.

## Arms (staged, per seed)
- Stage A teacher-maker (seed-matched): dyn384 exact champion
  shape/ledger (d384, 10blk, h528, params 12,486,000,
  est-coded 3,443,486B, state 122,880), 12000 steps WSD
  warmup400 stable to 10800 cooldown to 0 at 12000, batch32
  seq256, loss 0.5CE + 0.5*T^2*KL T=2 from frozen 414 champion
  checkpoint hash-gated (charlesblob/arch-424-ckpts, 414 s0
  ecf5a7d5... s1 b0517f32...; failure = VOID), alpha0.5/lr2.5e-3/
  wd0.01 locked (423/422). Save BOTH raw-final latents and
  7-snap tail-average latents (tail snaps 9600..12000 step200),
  hash both, eval both val64.
- Teacher-quality gate: PROCEED to stage B only if stage-A raw
  val64 beats stage-A tail val64 by > +0.01 (expected ~+0.03-0.04
  by 397/414 numbers). Gate fail = TEACHER-GATE-KILL, stage B
  not spent, no snap-count/cooldown rescue.
- Stage B treatment rawteach384: fresh exact champion bytes,
  6000 steps WSD warmup200 stable to 5400 cooldown to 0 at
  6000, KD teacher = stage-A RAW-final latents frozen.
- Stage B control tailteach384: identical everything (init,
  batches, schedule, locks), KD teacher = stage-A TAIL-average
  latents frozen. Only teacher weights differ — same trajectory,
  same teacher training compute, raw-vs-tail is the whole
  treatment. Teacher forwards matched exactly.
- LR probe: NONE any stage (champion locks; probe would
  confound teacher-weights question). Stability: warmups as
  above, grad clip / fail-fast inherited from 424/426 runner,
  stage-B tail64 snaps 4800..6000 step200, ship-raw recorded
  both arms; tail64 carries bands. Leak 0 all models
  (teachers leak-checked at load).

## Bands (pre-registered, do not move; recipe-pricing)
Gap = tailteach384 tail64 - rawteach384 tail64 (stage B).
- PROMOTE gap0 > +0.01 + gates -> seed1 full stage A+B in-leg
  (elapsed-time quota guard fixed pre-push, elapsed-only;
  guard-blocked = SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment tail64 <= 3.1900 (pre-registered ceiling estimate
  for 6k student of a 12k teacher, disclosed; gap carries
  verdict) + gates both seeds. Else KILLED-BY-BAND.
- KILL gap0 <= +0.01 (or teacher-gate fail): raw-teacher does
  not transfer at falsifier scale; no snap-window, cooldown,
  or stage-A-length rescue under this number. A PASS earns
  raw-teacher as the dynasty default from the next generation
  (new number for that generation as usual), not a retroactive
  change to 427 already queued — driver may still add raw
  saving to 427 per flag above.

## Gates
Leak 0 stage A + both stage-B arms/teachers; packed/
materialized match stage B; coded saving >=8% (entropy-noise
disclosed-not-gated, 414 precedent); ledger/init/batch identity
stage B; raw-vs-tail engagement: stage-A raw/tail val64 both
logged, latent hashes differ, teacher identity asserted per arm
in runner verify (rawteach384 loads raw hash, tailteach384
loads tail hash, fail-closed).

## Runner / cost / ETA
Clone kaggle/kernel-426-kaggle (424 lineage) ->
kaggle/kernel-429-kaggle/run_429_kaggle.py; changes: stage-A
12000-step arm with dual latent save, teacher gate, stage-B
pair loading stage-A latents, bands. CPU-verify py_compile +
AST + diff-audit (VM has no torch, disclosed). Quota guard
before push: arch-tick spend --est 0 --kaggle-hours 8
--kaggle-account andrew must exit 0; log push in
logs/kaggle-queue-timing.md. Cost $0 AWS. ETA: seed0 stage A
12000 + stage B 2x6000 student steps, all with teacher
forwards, ~3-3.5h from start; full ~6-7h if PROMOTE seed1,
plus Kaggle queue wait.

## Result — KILLED-BY-BAND Dec 27, 2026 ~01:38 EST (Andrew Kaggle, 2 seeds in-leg, 19445.6s)
rawteach384 tail64 3.1489 (seeds 3.1492/3.1487) vs tailteach384
in-leg 3.1685 (3.1682/3.1688), gaps +0.01898/+0.02009 mean
+0.01953 vs PASS >+0.0235 FAIL by 0.00397, abs 3.1489<=3.1900.
PROMOTE gap0>+0.01 passed, seed1 ran in-leg, second_seed_owed
false. Teacher gate passed both seeds (stage-A raw beat tail
+0.0386/+0.0396 val64). Leak0, packed-match pass, coded saving
15.28%; shuffled-scale collapse False all arms/seeds
recorded-not-gated. Direction is real and consistent across
seeds (~1.7x noise SD 0.01177) but below the pre-registered
band, so bands honored: raw-teacher does not earn the dynasty
default under this number, no snap-window/cooldown/stage-A
rescue. T=2 era leg (predates 430 PASS, untouched for fairness).
Recipe-pricing only, no crown; champion 419 dynastyghost384
2.9416 stands. Recorded LESSONS/METRICS by instant hook;
STATE/QUEUE owed driver (two-writer).
