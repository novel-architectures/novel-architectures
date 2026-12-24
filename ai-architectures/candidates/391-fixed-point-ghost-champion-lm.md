# 391 FIXED-POINT GHOST (one block, iterated: depth you don't buy)
DESIGNED Dec 24, 2026 ~11:00 EST, queue refill behind 388 > 389 > 390.
Spec only: NOT launched, runner NOT built, slots.json untouched.
Runner build is owed while 388 trains (see Driver action owed).
Source: vessel trip Dec 24 morning session, top idea FIXED-POINT
GHOST. Champion xxlongghost384 3.0272 (385 PASS, 24000 steps,
compute-unmatched, identical bytes, cap 3,442,470B, ~0.027 from
under 3.0). Kaggle parked, refresh Dec 26. AWS $150.4/$200 reserve.

## Plain verdict / prediction
Wildest idea in the queue and the longest shot. One weight-tied
ghost block iterated K=4 times per token with learned damping:
stored bytes are one (wide) block no matter how deep it thinks, and
depth becomes a runtime dial (K=2 chat, K=8 hard problems, same
weights). If iterated depth pays at matched stored bytes, it stacks
with horizon and codebook and breaks the bytes-vs-intelligence
pricing the whole run uses. Honest odds ~12% PASS, ~35% weak-but-
real (positive gap under band), rest kill or instability. Named
risk up front: 353 looped-depth (5 unique blocks x2, widened to
cap) was killed at -0.015. This is NOT 353: single block iterated
toward a fixed point with learned contraction/damping, runtime
depth dial, reinvested far wider (d768 vs champion d384) because
only one block is stored. The distinction is real but 353 is still
the closest evidence and it is negative; that is priced into 12%.
Novelty honest: deep equilibrium / fixed-point iteration is a
published core (DEQ lineage, looped transformers, Ouro); ours is
the slice inside the pure DeltaNet ghost shape at matched stored
bytes, char scale, with damping and a runtime-K readout. Not an
invention claim.

## Mechanism
Single DeltaNet block (ternary trunk mats, SwiGLU MLP, norms,
Wbeta/Walpha all tied) applied K=4 times per token position in
training and headline eval. Update per iteration:
x <- (1-a_k)*x + a_k*Block(x), learned damping a_k in (0,1) via
sigmoid, one scalar per iteration, init a=0.5. DeltaNet state is
carried across positions as champion; iteration is over depth at
each position, causal, no future leak (leak gate verifies).
Eval-time dial readout recorded, not gated: tail64 at K=2 and K=8
with trained weights, no retraining. Ternary-coded tied embedding
on both arms so the tying axis is isolated from the embedding raid.

## Arms (per seed, identical batches across student arms)
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps in-leg
  per seed, shared by both students, discarded at export.
- Control (untied, matched stored bytes): untied448, d448 H7 dk32
  dv64, 10blk, h560 (ledger below), 6000 steps, ghost KD
  (0.5CE + 0.5*T^2*KL, T=2), WSD warmup200, lr1.25e-3 inherited.
- Treatment: fixed768, one tied block d768 H12 dk32 dv64, h5888,
  K=4, 6000 steps, same KD/WSD/batch stream as control. Candidate-
  only lr probe {0.3125, 0.625, 1.25}e-3 x400 (iterated block,
  stability unknown; probe divergence is recorded, not rescued).
- 6000 steps is the cheap falsification scale (373's scale): if
  iterated depth cannot beat untied at matched bytes here, horizon
  will not save the axis and it dies cheap. A PASS earns a new
  candidate number for 12000/24000-step fixed-point horizon.

## Shape / byte ledgers (audited, asserted in runner)
Treatment fixed768, 1 tied block: Wq/Wk 2x384x768=589,824;
Wv 768x768=589,824; Wgate/Wo 2x768x768=1,179,648;
MLP 3x5888x768=13,565,952; trunk symbols 15,925,248,
rows 384+384+768+768+768+5888+5888+768=15,616.
- Coded ternary trunk: ceil(15,925,248x1.5841/8) = 3,153,399B est
- Ternary-coded tied embedding: ceil(1153x768x1.5841/8) = 175,341B
- Embedding row scales 2,306B; row scales 15,616x2 = 31,232B
- Non-quant (norms/Wbeta/Walpha/holders, fp16): champion 6,168
  params at d384 scaled by d (6,168x768/384=12,336) x2B = 24,672B
  (estimate; runner asserts exact count)
- Final LN 2x768x2 = 3,072B; damping scalars 4x2 = 8B;
  stream overhead 8x16 = 128B
- ESTIMATED TOTAL = 3,390,150B <= cap 3,442,470B, headroom 52,320B.
Control untied448, 10blk h560: per block Wq/Wk 2x224x448=200,704;
Wv 200,704; Wgate/Wo 401,408; MLP 3x560x448=752,640; total
1,555,456/block, rows/block 224+224+448+448+448+560+560+448=3,360.
Trunk symbols 15,554,560.
- Coded ternary trunk: ceil(15,554,560x1.5841/8) = 3,079,998B est
- Ternary-coded tied embedding: ceil(1153x448x1.5841/8) = 102,283B
- Embedding row scales 2,306B; row scales 3,360x2x10 = 67,200B
- Non-quant: 6,168x448/384=7,196 params x2B x10 = 143,920B est
- Final LN 2x448x2 = 1,792B; stream overhead 80x16 = 1,280B
- ESTIMATED TOTAL = 3,398,779B <= cap, headroom 43,691B.
Arms matched within 8,629B (0.25%) estimated, both under cap;
actual coded bytes measured/gated both arms. If VERIFY_ONLY exact
ledger exceeds cap on either arm, that arm's h trims by 8
(pre-registered build fix before training; ~4,560B/step treatment,
~26,600B/step control) until it fits; recorded, not a rescue.

## Bands (pre-registered, do not move; house vs trip reconciled)
House bands govern the verdict. The trip's stricter band is kept as
the mechanism readout, because a >0.05 gap is what "depth you
don't buy" actually claims; a house PASS at +0.024 would be real
but would not prove the trip thesis.
- PROMOTE seed0 gap0 (untied448 - fixed768, tail64, K=4) >+0.01
  + all gates -> seed1 immediately same leg.
- PASS (house) two-seed mean gap >+0.0235 AND abs <=3.1885
  (6000-step-era anti-drift guard, longghost384 3.1650+0.0235;
  this is a mechanism test vs matched-byte untied control, PASS
  does NOT crown; crowning needs abs <3.0272 in a horizon follow-up)
  AND gates both seeds.
- TRIP READOUT: mean gap >0.05 = trip thesis confirmed at this
  scale; mean gap 0.02..0.05 = weak-but-real; reported either way.
- KILL seed0 gap0 <-0.01, or divergence/instability (NaN, damping
  saturating to a_k<0.02 all k = block bypassed, or state-norm
  blowup) in the headline arm. Mean +0.01..+0.0235 = killed-by-band.
- No rescue: no K/damping-init/lr-grid/shape/iteration-schedule
  variants under this number.

## Gates
Leak 0 both arms (iteration is depth-wise, future-probe mandatory);
packed/materialized match (eval from coded stream, standing 0.005);
actual stored <=cap both arms; coder roundtrip exact; batch/init
identity per seed; VERIFY_ONLY first; heartbeat wired.
Mechanism-engagement gates: (1) fixed-point residual
||x_{k+1}-x_k||/||x_k|| logged per iteration, must decrease k=1->4
on eval batches (contraction actually happening); (2) damping
a_k recorded, not all collapsed to ~0 or ~1; (3) K-dial readout
K=2/K=8 tail64 recorded. Residual not decreasing = mechanism did
not engage: verdict recorded as ENGAGEMENT-FAIL alongside the band
verdict, never silently relabeled. Shuffled-scale recorded-not-gated.

## Compute disclosure
Inference compute unmatched BY DESIGN and reported both ways:
val per stored byte AND val per FLOP. Treatment MACs/token
~K x trunk symbols = 4x15.93M ~63.7M vs control ~15.55M and
champion 12.42M, i.e. ~4.1x control, ~5.1x champion per token at
K=4 (K=2 halves it, K=8 doubles it; dial readout prices this).
Training compute likewise ~4x control per step at matched steps.
Stored-bytes-matched is the only matched axis; never quote as
equal-compute. Teacher compute disclosed separate, discarded.

## Cost / ETA
PC slot only, $0 (Kaggle parked to Dec 26, AWS reserve untouched).
Scaled from 379 measured ~0.103s/step-unit: seed0 units ~ teach3000
+ 6000x(63.7/12.42)x1.15 (treatment+KD) + 6000x(15.55/12.42)x1.15
(control+KD) ~ 47,000 units ~81min before sequential-iteration
overhead; seed0 ETA ~85-110min, full two-seed ~2.8-3.7h. Driver
notes longer ETA in slots.json after launch; heartbeat governs.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc pattern into kaggle/kernel-391-pc/.
New code: tied-block iteration wrapper with learned damping,
residual/damping logging, K-dial eval pass, untied448 control shape,
ternary-coded embedding both arms, dual ledger asserts with h-trim
rule, engagement gates in summary. VERIFY_ONLY must assert exact
ledgers, leak probe on iterated forward, and a smoke run showing
residual decreasing and no NaN at probe lrs before training launch.

## Driver action owed
Build runner while 388 trains, verify locally, queue order
388 > 389 > 390 > 391. Nothing launched by this spec; slots.json
is the driver's alone.
