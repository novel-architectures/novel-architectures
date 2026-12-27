# 431 WARM-DYNASTY CONTINUATION (KD continuation from champion weights vs CE-only continuation)
DESIGNED Dec 26, 2026 ~19:20 EST, design batch 431-433 refilling
shallow queue (depth 2, minimum 3; PC 427 GEN4 running queue
[416,417], Andrew 429 RAW-TEACHER, Thomas 426 ENSEMBLE-TEACHER,
refills 428 building + 430 queued). Spec only: runner NOT built,
nothing launched, STATE/QUEUE untouched (driver owns). Champion
dynastyghost384 tail64 2.9416 / ship-raw 2.8964 (419, 48000
steps). Recipe-pricing falsifier; it cannot crown by band (see
abs note). Spend $151.71/$200, Kaggle-free leg. Slot
recommendation: ANDREW Kaggle after 429 (runner clone of 430
lineage, no corpus prep).

## Plain verdict / prediction
Every dynasty generation so far (393/414/419/427) is a FRESH
student trained 48000 steps from random init, KD from the frozen
previous champion. Nobody has priced the cheap alternative:
start FROM the champion's own weights and continue training
6000 steps with KD from a frozen copy of itself (self-distill
continuation). If that compounds at all, generations short-cycle
at 1/8 the steps of a fresh gen and the dynasty throughput
multiplies; if it does nothing, fresh-init born-again is
confirmed as load-bearing and the question closes for ~2h of
free Kaggle. Treatment warmkd384 vs control warmce384: BOTH
init from the identical frozen 419 champion latents (seed-
matched, hash-gated), both 6000 steps, identical batches/order;
only the loss differs (0.5CE + 0.5*T^2*KL T=2 from frozen 419
vs 1.0CE). Prior champion training compute is shared by both
arms and disclosed, not charged to either — the priced variable
is whether self-KD adds anything over plain continued training
at matched continuation compute. Continuation lr 0.625e-3 both
arms (quarter of locked 2.5e-3: full champion lr on converged
weights would mostly measure destruction/recovery, not KD;
stated up front, no lr rescue either way), wd0.01 locked (425),
alpha0.5/T=2 locked (423; 430 prices T separately on fresh
students). Predicted gap +0.010 (range -0.015..+0.035),
P(PROMOTE gap0>+0.01) ~45%, P(PASS 2-seed mean>+0.0235) ~20%
vs recipe-lane base rate (421/422/423/425 all sub-band, dynasty
fresh-init the exception). Honest risk: self-KD from identical
weights starts at KL~0, so early KD signal is near zero and the
effect, if any, is regularization toward the champion basin as
CE pulls away — that is exactly what is being priced. Novelty
honest: born-again / self-distillation is published; ours is
pricing warm continuation inside the exact ternary DeltaNet
ghost dynasty recipe, where fresh-init is the untested default.
Independent of 426/428/429/430 outcomes (single same-seed
teacher, WT2, T=2 all locked either way; a 429 raw-teacher PASS
would change which latents init/teach under a later number, not
this spec).

## Arms (per seed, identical init/batches/bytes)
- Treatment warmkd384: exact champion shape/ledger (d384,
  10blk, h528, params 12,486,000, est-coded 3,443,486B, state
  122,880), init = frozen 419 champion latents seed-matched
  hash-gated (dataset per 427 runner; hash failure = VOID),
  6000 steps WSD warmup200 stable to 5400 cooldown to 0 at
  6000, batch32 seq256, lr0.625e-3, loss 0.5CE + 0.5*T^2*KL
  T=2, KD teacher = frozen 419 latents (same hash as init,
  separate frozen copy).
- Control warmce384: identical everything (init hash, batches,
  schedule, lr, wd), loss 1.0CE, no teacher. Teacher forwards
  are treatment-only compute, disclosed; student steps/tokens/
  bytes matched exactly.
- LR probe: NONE (continuation lr pre-registered above; probe
  would confound the KD question). Stability: warmup200, grad
  clip / fail-fast inherited from 424/426/430 runner, tail64
  snaps 4800..6000 step200, ship-raw recorded both arms;
  tail64 carries bands. Leak 0 both arms + teacher at load.
- Engagement diagnostics (recorded, not gated): KL term mean at
  steps 0/1000/3000/6000 (must start ~0 and grow — if it stays
  ~0 the treatment never engaged and gap~0 is construction, not
  evidence), init val64 eval before step 0 (must reproduce
  champion tail64 within 0.01 or VOID — proves init identity).

## Bands (pre-registered, do not move; recipe-pricing)
Gap = warmce384 tail64 - warmkd384 tail64.
- PROMOTE gap0 > +0.01 + gates -> seed1 in-leg (elapsed-time
  quota guard fixed pre-push, elapsed-only; guard-blocked =
  SECOND-SEED-OWED).
- PASS iff seed1 runs AND 2-seed mean gap > +0.0235 AND abs
  treatment tail64 <= 2.9651 (champion 2.9416 + 0.0235: a
  continuation that ends worse than champion+band has not
  compounded anything, whatever the gap) + gates both seeds.
  Else KILLED-BY-BAND.
- KILL gap0 <= +0.01: self-KD continuation does not pay at
  falsifier scale; fresh-init dynasty stays the recipe, no
  lr/alpha/steps/init rescue under this number. A PASS earns
  warm continuation as a short-cycle generation candidate under
  a new number (driver decides gen accounting); it does NOT
  crown even if tail64 < 2.9416 — that outcome is flagged to
  Thomas as a breakthrough diagnostic and needs a driver-owned
  confirmation leg, since bands here price KD-vs-CE, not
  champion replacement.

## Gates
Leak 0 both arms + teacher; packed/materialized match both;
coded saving >=8% (entropy-noise disclosed-not-gated, 414
precedent); ledger/init-hash/batch identity both arms; init
val64 identity gate above; teacher hash asserted = init hash in
runner verify, fail-closed.

## Runner / cost / ETA
Clone kaggle/kernel-430-kaggle (424/426 lineage) ->
kaggle/kernel-431-kaggle/run_431_kaggle.py; changes: init from
frozen 419 latents both arms, lr0.625e-3, control alpha=0 (skip
teacher), KL/init diagnostics, bands. CPU-verify py_compile +
AST + diff-audit (VM has no torch, disclosed). Quota guard
before push: arch-tick spend --est 0 --kaggle-hours 5
--kaggle-account andrew must exit 0; log push in
logs/kaggle-queue-timing.md. Cost $0 AWS. ETA: seed0 pair
2x6000 steps (one with teacher forwards) ~1.8-2.2h from start;
full ~3.6-4.4h if PROMOTE seed1, plus Kaggle queue wait.
