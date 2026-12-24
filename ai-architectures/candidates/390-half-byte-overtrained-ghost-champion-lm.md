# 390 HALF-BYTE OVERTRAINED GHOST (same mind, half the bytes?)
DESIGNED Dec 24, 2026 ~11:00 EST, queue refill behind 388 > 389.
Spec only: NOT launched, runner NOT built, slots.json untouched.
Runner build is owed while 388 trains (see Driver action owed).
Source: DESIGN-size-hunt-2026-12-24.md Candidate C, repriced up:
its condition was 385 gap >=+0.05, and 385 landed +0.05683, so this
candidate is live at the higher odds below, not dead.
Champion xxlongghost384 3.0272 (385 PASS, 24000 steps,
compute-unmatched, identical bytes, cap 3,442,470B, ~0.027 from
under 3.0). Kaggle parked, refresh Dec 26. AWS $150.4/$200 reserve.

## Plain verdict / prediction
Horizon is the only lane paying, and it keeps paying per doubling:
373 +0.119 (3000->6000), 379 +0.081 (6000->12000), 385 +0.057
(12000->24000). This candidate spends that curve on size instead of
score: a half-byte ternary ghost trained 48000 steps (two doublings
past the 12000 control, expected horizon gain ~+0.09 at decay
~0.70/doubling: +0.040 + +0.028 on top of 24000-equivalent, ~+0.125
vs 12000 at same shape) against the penalty for halving stored
bytes. If it lands at parity, that is a measured 2x size proof:
same quality, half the bytes, paid in one-time training compute.
P(parity, defined below) ~32%. P(strict PASS) ~8%. Most likely
single outcome is near-parity killed-by-band, which still prices
exactly how much horizon buys in bytes. Novelty honest: overtraining
small models is published (Chinchilla-lineage, Ouro-style compute
trades); ours is the parity proof inside the pure DeltaNet ghost
shape at char scale with a pre-registered half-byte bar.

## Arms (per seed, identical batch stream prefix across arms)
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps in-leg
  per seed, shared by both students, discarded at export.
- Control: xlongghost384, 12000 steps, exact 379 champion recipe
  in-leg (WSD warmup400, lr1.25e-3), abs reference 3.0840.
- Treatment: halfghost320, 48000 steps, WSD stretched 4x vs control
  (warmup1600 = 48000/30, stable/cooldown scaled), same lr peak,
  same KD (0.5CE + 0.5*T^2*KL, T=2, shared teach512 discarded),
  batch stream extended (first 12000 batches identical to control;
  4x tokens vs control, ~393M tokens seen, is the treatment,
  disclosed). Candidate-only lr probe {0.625, 1.25, 2.5}e-3 x400.
- No Ocean data: 386 died with a control-drift anomaly and is out
  until diagnosed. WT2 only, same stream as every ghost leg.
- No diagnostic arm; the parity readout is the diagnostic.

## Shape / byte ledger (audited, asserted in runner)
halfghost320: d320 H5 dk32 dv64, 8blk, SwiGLU h552, vocab1153,
ternary trunk + ternary-coded tied embedding (bf16 embedding alone
would be 737,920B, 43% of the half-byte budget, so the embedding
raid is part of the design and disclosed as such).
Per block symbols: Wq/Wk 2x160x320=102,400; Wv 320x320=102,400;
Wgate/Wo 2x320x320=204,800; MLP 3x552x320=529,920; total
939,520/block, rows/block 160+160+320+320+320+552+552+320=2,704.
Trunk symbols 939,520x8 = 7,516,160 (0.63x champion trunk).
- Arithmetic-coded ternary trunk: ceil(7,516,160x1.5841/8)
  = 1,488,294B estimated at champion entropy (actual gated)
- Ternary-coded tied embedding: ceil(1153x320x1.5841/8) = 73,059B est
- Embedding fp16 row scales: 1153x2 = 2,306B
- Per-row fp16 scales: 2,704x2x8 = 43,520B
- Non-quant per block (norms/Wbeta/Walpha/holders, fp16): champion
  6,168 params at d384 scaled by d (6,168x320/384=5,140 params)
  x2B x8 = 82,240B (estimate; runner asserts exact count)
- Final LN: 2x320x2 = 1,280B
- Stream overhead allowance: 64 streams x16B = 1,024B
- ESTIMATED TOTAL = 1,691,467B <= half cap 1,721,235B
  (= 3,442,470/2), headroom 29,768B (1.7%) for entropy variance.
  If VERIFY_ONLY exact ledger exceeds half cap, h trims by 8
  (pre-registered build fix before training, ~12,400B per step of
  h) until it fits; recorded, not a rescue.

## Bands (pre-registered, do not move)
House bands govern the verdict; parity is a separate pre-registered
readout and is NEVER relabeled PASS.
- PROMOTE seed0 gap0 (xlongghost384 - halfghost320, tail64) >+0.01
  OR seed0 abs <=3.1075 (parity zone) + all gates -> seed1 same leg.
- Strict PASS: two-seed mean gap >+0.0235 AND abs <=3.1075
  (3.0840+0.0235) AND gates both seeds. Would crown only if
  abs <3.0272 (xxlongghost384), which is not the expectation.
- PARITY PROOF (readout, not PASS): two-seed mean abs <=3.1075 at
  actual stored bytes <=1,721,235B. That sentence, if earned, is
  the 2x size claim: xlongghost384 quality at half the bytes.
- KILL seed0 gap0 <-0.01 AND abs >3.1075 (both miss: no promote,
  no parity, no seed1). Mean gap +0.01..+0.0235 without parity =
  killed-by-band. Parity without strict PASS = parity proof stands,
  verdict recorded as PARITY-NOT-PASS, champion unchanged.
- No rescue: no step-count/lr/WSD/shape/data variants under this
  number. A 96000-step version, if wanted, is a new candidate.

## Gates
Leak 0 both arms; packed/materialized match (eval from coded
stream, standing 0.005); actual stored total <=1,721,235B measured
(the half-byte claim lives or dies on this number); coder roundtrip
exact; batch/init identity per seed; VERIFY_ONLY first; heartbeat.
Mechanism-engagement gate: horizon actually spent as registered
(48000 steps completed, WSD schedule as spec, tail64 snapshot
averaging as 379/385) and train/val gap recorded to price WT2
repetition overfit (~393M tokens over WT2 is the named risk; a
large train/val split with val parity still counts as parity, but
is reported as the ceiling warning for any 96000-step follow-up).
Shuffled-scale recorded-not-gated per precedent.

## Compute disclosure
Compute-unmatched by design, stated in every report: treatment
trains 48000 student steps (4x control, 16x original ghost384),
sees 4x tokens vs control, at 0.63x trunk symbols per step.
Stored bytes are HALF the cap; that trade (one-time training
compute for permanent storage halving) is the vessel claim. Never
quote as equal-compute or equal-bytes.

## Cost / ETA (long leg, stated plainly)
PC slot only, $0 (Kaggle parked to Dec 26, AWS reserve untouched).
Scaled from 379 measured ~0.103s/step-unit: seed0 units ~ teach3000
+ 48000x0.63x1.15 (KD) + 12000x1.15 ~ 51,600 units ~88min; seed0
ETA ~1.5h, full two-seed ~3h. This is the longest leg in the queue
behind 388; it runs after 389 for that reason. Driver notes longer
ETA in slots.json after launch; heartbeat governs running state.
Preloaded 48000 train batches ~3.2GB at batch32 seq256 int64, fine
on the 16GB card; runner must stream or chunk if memory asserts.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc pattern into kaggle/kernel-390-pc/.
Changes: d320 H5 8blk h552 shape, ternary-coded embedding
export/decode, 48000-step WSD (warmup1600), TRAIN_BATCHES extended
to 48000 (stream seeds 1000+s, first 12000 identical to control),
tail snaps proportional (48000: 38400..48000 step1600), half-cap
ledger assert with h-trim rule, summary verdict states
PASS / PARITY-NOT-PASS / KILLED-BY-BAND / KILL. VERIFY_ONLY asserts
exact ledger and batch-stream prefix identity before training.

## Driver action owed
Build runner while 388 trains, verify locally, queue order
388 > 389 > 390 > 391. Nothing launched by this spec; slots.json
is the driver's alone.
