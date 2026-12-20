# Candidate 325 — TERNDEEP-8: untied depth inside the ternary-MLP byte budget

Spec locked Dec 20, 2026 ~12:50 EST, BEFORE stage1 push, after 324
LOOP-CORE stage2 KILLED (collected, acked 86). Guard before build:
arch-tick spend --est 0 --kaggle-hours 0.8 --kaggle-account thomas
exit 0 (quota Thomas ~15.87h est left, refresh 2026-12-26, AWS
cumulative $150.4/$200 committed $0; Kaggle free, no AWS).

## Hypothesis

Two live signals, combined a different way than either parent leg:
323 PASS says at fixed ternary bytes, splitting the budget between
mixer width and a SwiGLU MLP (d448+h544, 6blk, tail64 3.3807) beats
all-width (ternwide 3.4281) by +0.0473 separated. 324 KILLED says
tied loop depth gives the depth gain back (loopcore 3.5192), but its
unrolled8 diagnostic — 8 untied blocks at plain width — beat plain
by +0.0638 (3.4795 vs 3.5433): untied depth allocation is real,
weight-tying is what failed. 325 spends the 323 byte budget on
untied depth instead of width: 8 blocks at d384 (MLP h544 held
exactly as champion) vs champion 6 blocks at d448, same stored
bytes. If depth beats width at fixed bytes inside the ternary-MLP
family, the allocation frontier moves again (314 width -> 323 MLP
split -> 325 depth); if not, 6-block d448 stands as the family
optimum and the depth axis closes at this budget. Novelty honest:
ternary STE, SwiGLU, DeltaNet, and depth/width scaling are all
published; ours is only the byte-matched allocation test on this
trunk. No mechanism claimed as invented.

## Byte / MACs / state audit (314/323 counter, computed Dec 20)

Counter identical to 323 (2-bit packed mats + fp16 row scales +
bf16 non-quantized, per block x n_blocks + tied emb + final LN);
plain/ternmlp448 reproduce 3,753,282 / 3,472,848 exactly. Shape
choice: d384 H6 8blk h544 is the widest trunk at 8 blocks holding
MLP h=544 under champion bytes (d448 8blk forces h240, confounding
depth with MLP shrink; d320 forces h928, confounding with MLP
widening). MLP size held = depth-vs-width is the only trade.

| arm | shape | params | stored B | vs plain | vs champ | state floats | MACs/tok |
|---|---|---:|---:|---:|---:|---:|---:|
| plain (stage2 ref) | d255 H4 dk32 dv64 6blk, no MLP | 1,876,641 | 3,753,282 | 1.000 | 1.081 | 49,152 | 1,860,735 |
| ternmlp448 (323 champion control) | d448 H7 dk32 dv64 6blk + SwiGLU h544 | 9,769,704 | 3,472,848 | 0.925 | 1.000 | 86,016 | 9,720,256 |
| terndeep384 (candidate) | d384 H6 dk32 dv64 8blk untied + SwiGLU h544 | 10,224,960 | 3,466,880 | 0.924 | 0.998 | 98,304 | 10,174,848 |

Candidate vs champion: stored bytes 0.998x (5,968B under), MACs/tok
1.047x, state 1.143x (98,304 = 2.000x plain) — storage-matched
claim only, compute/state declared not matched, same honesty class
as 314/323. State bytes fp32 = floats*4 (candidate 393,216B,
champion 344,064B, plain 196,608B); int8 resting = floats*1.

## Arms and recipes (exact, ARM-NAMES: same name = same recipe)

- terndeep384 (candidate): d384 H6 dk32 dv64 8blk untied. Block =
  delta mixer residual, then ternary SwiGLU MLP residual, exactly
  the 323 ternmlp448 block (all mixer+MLP mats ternary STE levels
  {-1,0,+1}*absmean-row, latent fp; Wbeta/Walpha/norms/emb
  unquantized). wd0.01 trunk+head, nodecay holders 0, WSD schedule
  (warmup100, stable peak to 2700, linear cooldown to 0 at 3000;
  318/320/323 tuned recipe), batch32 seq256, 3000 steps, tail-avg
  snaps 2400..3000 step100.
- ternmlp448 (323 champion, decisive baseline/control): d448 H7
  dk32 dv64 6blk + SwiGLU h544, recipe unchanged from 323.
- plain (stage2 reference): d255 H4 dk32 dv64 6blk, identity
  forward, wd0.01, cosine warmup100 to 10% peak, lr 2.5e-3
  inherited. Frozen recipe, unchanged.
- All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md),
  primary metric tail_val_ppl (tail-avg val64, eval seeds
  90000..90063), raw val64/val10 + test reported secondary.

## Staging (LEG-STRUCTURE, control-relative, stage1 launched alone)

Binding band is control-relative (vs 323 champion), so decisive
baseline = ternmlp448, not plain (LEG-STRUCTURE; 318/323
precedent). Deviation from in-session continuation, declared
(321-324 precedent): stage1 kernel runs probes + terndeep384 seed0
+ ternmlp448 seed0, full 3000 horizon each, and stops; stage2 is a
separate push inheriting probe-chosen lrs (no re-probe).
- Stage1 promote: gap0 = ternmlp448 seed0 tail64 - terndeep384
  seed0 tail64 > -0.02, AND candidate leak+packed gates pass.
  Gap0 <= -0.02 = KILLED stage1 (full-horizon seed0; seed1/plain
  not run; claims nothing about the plain/absolute bands).
- Stage2 (promoted only): terndeep384 seed1 + ternmlp448 seed1
  (lrs inherited) + plain seed0+seed1 (lr 2.5e-3 inherited).
  Summary proof-325-stage2-summary.json with 2-seed means (stage1
  seed0 carried for candidate/control).
- No PASS verdict before stage2 completes. Summary files:
  proof-325-summary.json (stage1), proof-325-stage2-summary.json.

## LR probes (trimmed, candidate + control)

Terndeep384 + ternmlp448, 2 lrs {1.25, 2.5}e-3 x 400 steps,
schedule_steps=3000, seed0, probe metric raw val64. Extensions
pre-registered (LEG-STRUCTURE): margin <0.015 -> extend both to
600; edge win >=0.05 -> add outside lr (5e-3 / 6.25e-4) x400.
Headline lr = probe-best per arm; divergence fallback to next
ranked lr, stubs written. Plain lr inherited 2.5e-3 (stage2).

## Bands (pre-registered here, never moved)

PASS (after stage2, 2-seed tail64 means, all must hold):
- (a) gap vs plain: plain tail64 - terndeep384 tail64 > 0.05, AND
- (b) gap vs 323 champion: ternmlp448 tail64 - terndeep384
  tail64 > 0.02, AND
- (c) absolute: terndeep384 tail64 <= 3.3607 (323 champion 2-seed
  mean 3.3807 minus 0.02; guards against passing on an in-leg
  control regression), AND
- (d) leak + packed-match gates pass on candidate seed1.
Any band failing = KILLED. Control band locked 0.0235
(Q-noise-floor, SE_diff_2v2 0.01177): band (b) at 0.02 sits inside
it, so a (b) gap in (0.02, 0.0235] is PASS-by-band, not separated —
verdict wording must say so, separation claim would owe a third
seed. Gap >0.0235 = separated. Close-call second seed satisfied by
stage2 design (2 seeds/arm); no third seed owed for the verdict
itself. verdict_spec carries candidate/control/plain arms, both
bands, and absolute max so arch-tick parses it.

## Verify gates + stability review (in-kernel, record-and-continue)

Pre-training asserts (fail before spend): bytes/params/state exact
per audit table all arms; candidate bytes <= champion bytes;
schedule multipliers (WSD 1.0@2700, 0.5@2850, 0@3000; plain cosine
0.1@3000); wd groups; batch identity preloaded == batch(seed); FLA
fp16 equiv vs fp32 chunkwise dk32/dv64 (out_rel <0.02, T=256/130);
quantizer values exactly {-1,0,1}s both arms incl MLP mats; init
determinism per arm seed0; STE latent grads >0 all quant mats incl
MLP, dead holders none; leak future-swap init both arms <1e-5,
leaky candidate must FAIL; RF lag7/100 >0.
Post-training gates RECORD pass/fail, never assert-crash a finished
leg (321 attempt1 lesson): tail snaps, post-train leak (<1e-5),
packed-match (bypass gate, threshold 0.005, 322-fixed),
shuffled-scale collapse recorded either way (not signal, 323
lesson). Timing guard projects stage1 total, abort >7200s. No
early-kill@1500.
Stability: 8 untied blocks is a modest depth increase over the
6-block champion with identical block/recipe; pre-LN residuals,
grad clip 1.0, WSD schedule, lr via probes {1.25,2.5}e-3 (champion
chose 1.25e-3; deeper+narrower may shift optimum, probes cover
both); delta state per block fresh/bounded as champion, no loop
gradient amplification (324's tied-core multiplier absent);
scaler-skip abort >2%, non-finite logged every 50 steps.
Local pre-push checks (Dec 20): py_compile OK; CPU fwd/grad both
arms (min quant-mat grad >0), bytes/params/state exact all arms,
packed-bypass diff exactly 0.0 both arms, leak future-swap 0.0
both arms, leaky diff >1.7 both arms (fails as required).

Expected JSON stage1: 4-6 probes + 2 headline + 1 summary = 7-9.
Stage2 (if promoted): candidate/control seed1 + plain both seeds
+ 1 summary.

## Result

Stage1 build/launch Dec 20, 2026: see STATE.md head + QUEUE
Q-proof-325 row for push/RUNNING times and ETA (recorded at launch;
this spec locked before push, bands unchanged).
