# Candidate 326 — TERN-EMB: ternary embedding/head byte raid, reinvested in untied depth + MLP width

Spec locked Dec 20, 2026 ~15:43 EST, BEFORE stage1 push, after 325
TERNDEEP-8 stage2 PASS. Control updated pre-launch to the new
champion terndeep384 (no 326 data exists yet, so the update is
fair). Guard before push: arch-tick spend --est 0 --kaggle-hours
<est> --kaggle-account thomas (result recorded in launch report;
Kaggle Thomas quota est ~14.36h left after 325 stage2, refresh
2026-12-26; AWS cumulative $150.4/$200 committed $0; Kaggle free,
no AWS).

## Hypothesis

Champion terndeep384 (325 PASS, 2-seed tail64 3.3585) stores every
block matrix ternary except one big matrix: the tied embedding/head
1153x384 bf16 = 885,504B, ~26% of its 3,466,880 stored bytes. 326
raids those bytes: make the tied embedding/head ternary STE with
the same quantizer as the blocks (levels {-1,0,+1} x per-row
absmean scale, latent fp32, wd0.01 head group unchanged), freeing
772,510B, and reinvest in the proven allocation axes — 325 showed
untied depth beats width at equal bytes, 323 showed MLP split beats
all-width — as +2 untied blocks (8->10) and wider MLP (h544->h584)
at d384 H6 held. If the embedding precision cost is smaller than
the depth+MLP gain, the frontier moves again; if not, bf16
embedding stands and the raid axis closes at this budget (no
embedding-precision rescue sweep).

Distinction stated up front: this is NOT 239-style factorization.
Full d384 width/rank is kept, every token keeps its own row, the
head is the same tied matrix; only the values are coarse
(ternary levels x row scale). 239 died on rank collapse; nothing
here reduces rank.

Novelty honest: ternary STE and quantized embeddings are published
(BitNet line and successors). Ours is only the byte-matched
raid-and-reinvest slice on this trunk: does embedding precision
trade profitably against untied depth + MLP width at fixed stored
bytes. No mechanism claimed as invented.

## Byte / MACs / state audit (314/323/325 counter, computed Dec 20)

Counter identical to 325 (2-bit packed mats + fp16 per-row scales
+ bf16 non-quantized, per block x n_blocks + tied emb + final LN),
extended with ternary embedding accounting: packed 1153x384/4 =
110,688B + fp16 row scales 1153x2 = 2,306B = 112,994B vs bf16
885,504B (freed 772,510B). Plain/terndeep384 reproduce
3,753,282 / 3,466,880 exactly under the extended counter.

Shape choice by grid audit (d384 H6 fixed, h multiple of 8,
stored <= 3,466,880): 9blk best h712 = 3,458,354B; 10blk best
h584 = 3,456,130B; 11blk best h480 = 3,456,242B (MLP shrinks
below champion h544, confounding depth with MLP shrink); 12blk
best h392 = 3,451,682B (same confound, worse). Chosen 10blk h584:
the deepest shape where nothing shrinks vs champion — blocks
8->10 and MLP h544->h584 both grow, embedding precision is the
only thing given up.

| arm | shape | params | stored B | vs plain | vs champ | state floats | MACs/tok |
|---|---|---:|---:|---:|---:|---:|---:|
| plain (stage2 ref) | d255 H4 dk32 dv64 6blk, no MLP | 1,876,641 | 3,753,282 | 1.000 | 1.083 | 49,152 | 1,860,735 |
| terndeep384 (325 champion control) | d384 H6 dk32 dv64 8blk + SwiGLU h544, bf16 emb | 10,224,960 | 3,466,880 | 0.924 | 1.000 | 98,304 | 10,174,848 |
| ternemb384 (candidate) | d384 H6 dk32 dv64 10blk untied + SwiGLU h584 + ternary tied emb/head | 13,131,120 | 3,456,130 | 0.921 | 0.997 | 122,880 | 13,068,672 |
| diag (stage2 only) | terndeep384 exact shape 8blk h544 + ternary emb/head | 10,224,960 | 2,694,370 | 0.718 | 0.777 | 98,304 | 10,174,848 |

Candidate vs champion: stored bytes 0.997x (10,750B under),
MACs/tok 1.284x, state 1.250x (122,880 = 2.500x plain) —
storage-matched claim only, compute/state declared not matched,
same honesty class as 314/323/325. State bytes fp32 = floats*4
(candidate 491,520B, champion 393,216B, plain 196,608B).

## Arms and recipes (exact, ARM-NAMES: same name = same recipe)

- ternemb384 (candidate): d384 H6 dk32 dv64 10blk untied. Block =
  delta mixer residual, then ternary SwiGLU MLP residual, exactly
  the 325 terndeep384 block (all mixer+MLP mats ternary STE).
  Tied embedding/head ALSO ternary STE: same quantizer, per-row
  absmean scale over the 384-wide row, applied in both directions
  (input embedding lookup and output head matmul use the same
  STE-quantized matrix). Wbeta/Walpha/norms unquantized. wd0.01
  trunk+head (embedding latent in head group, as champion),
  nodecay holders 0, WSD schedule (warmup100, stable peak to
  2700, linear cooldown to 0 at 3000), batch32 seq256, 3000
  steps, tail-avg snaps 2400..3000 step100.
- terndeep384 (325 champion, decisive baseline/control): d384 H6
  dk32 dv64 8blk + SwiGLU h544, bf16 tied embedding, recipe
  unchanged from 325, lr 1.25e-3 inherited (325 probe winner, no
  re-probe).
- plain (stage2 reference): d255 H4 dk32 dv64 6blk, identity
  forward, wd0.01, cosine warmup100 to 10% peak, lr 2.5e-3
  inherited. Frozen recipe, unchanged.
- diag (stage2 only): ternary-emb at exact champion shape (8blk
  d384 h544, 2,694,370B, under bytes) to locate the embedding
  precision cost alone.
- All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md),
  primary metric tail_val_ppl (tail-avg val64, eval seeds
  90000..90063), raw val64/val10 + test reported secondary.

## Staging (LEG-STRUCTURE, control-relative, stage1 launched alone)

Binding band is control-relative (vs 325 champion), so decisive
baseline = terndeep384, not plain. Deviation from in-session
continuation, declared (321-325 precedent): stage1 kernel runs
candidate probes + ternemb384 seed0 + terndeep384 seed0, full
3000 horizon each, and stops; stage2 is a separate push inheriting
probe-chosen lrs (no re-probe).
- Stage1 promote: gap0 = terndeep384 seed0 tail64 - ternemb384
  seed0 tail64 > -0.02, AND candidate leak+packed gates pass.
  Gap0 <= -0.02 = KILLED stage1 (full-horizon seed0; seed1/plain/
  diag not run; claims nothing about the plain/absolute bands).
- Stage2 (promoted only): ternemb384 seed1 + terndeep384 seed1
  (lrs inherited) + plain seed0+seed1 (lr 2.5e-3 inherited) +
  diag ternary-emb at champion shape (8blk d384 h544).
  Summary proof-326-stage2-summary.json with 2-seed means (stage1
  seed0 carried for candidate/control).
- No PASS verdict before stage2 completes. Summary files:
  proof-326-summary.json (stage1), proof-326-stage2-summary.json.

## LR probes (trimmed, candidate only)

Ternemb384 only (champion lr inherited), 2 lrs {1.25, 2.5}e-3 x
400 steps, schedule_steps=3000, seed0, probe metric raw val64.
Extensions pre-registered (LEG-STRUCTURE): margin <0.015 -> extend
both to 600; edge win >=0.05 -> add outside lr (5e-3 / 6.25e-4)
x400. Headline lr = probe-best; divergence fallback to next
ranked lr, stubs written. Plain lr inherited 2.5e-3 (stage2).

## Bands (pre-registered here, never moved)

PASS (after stage2, 2-seed tail64 means, all must hold):
- (a) gap vs champion: terndeep384 tail64 - ternemb384 tail64
  > 0.02, AND
- (b) absolute: ternemb384 tail64 <= 3.3385 (325 champion 2-seed
  mean 3.3585 minus 0.02; guards against passing on an in-leg
  control regression), AND
- (c) gap vs plain: plain tail64 - ternemb384 tail64 > 0.05, AND
- (d) leak + packed-match gates pass on candidate seed1.
Any band failing = KILLED, no embedding-precision rescue sweep.
Control band locked 0.0235 (Q-noise-floor, SE_diff_2v2 0.01177):
band (a) at 0.02 sits inside it, so an (a) gap in (0.02, 0.0235]
is PASS-by-band, not separated — verdict wording must say so,
separation claim would owe a third seed. Gap >0.0235 = separated.
Close-call second seed satisfied by stage2 design (2 seeds/arm);
no third seed owed for the verdict itself. verdict_spec carries
candidate/control/plain arms, both bands, and absolute max so
arch-tick parses it.

## Verify gates + stability review (in-kernel, record-and-continue)

Pre-training asserts (fail before spend): bytes/params/state exact
per audit table all arms; candidate bytes <= champion bytes;
schedule multipliers (WSD 1.0@2700, 0.5@2850, 0@3000; plain cosine
0.1@3000); wd groups; batch identity preloaded == batch(seed); FLA
fp16 equiv vs fp32 chunkwise dk32/dv64 (out_rel <0.02, T=256/130);
quantizer values exactly {-1,0,1}s both arms incl MLP mats AND
candidate embedding rows; init determinism per arm seed0; STE
latent grads >0 all quant mats incl MLP and candidate embedding,
dead holders none; leak future-swap init both arms <1e-5, leaky
candidate must FAIL; RF lag7/100 >0.
Post-training gates RECORD pass/fail, never assert-crash a finished
leg (321 attempt1 lesson): tail snaps, post-train leak (<1e-5),
packed-match (bypass gate incl embedding/head, threshold 0.005,
322-fixed), shuffled-scale collapse recorded either way (embedding
row scales shuffled too; not signal, 323 lesson). Timing guard
projects stage1 total (candidate headline+worst probes at measured
candidate s/step + champion headline at 0.18 s/step bound + slack),
abort >7200s, well under the 42,000s Kaggle limit. No
early-kill@1500.
Stability: 10 untied blocks is a modest depth increase over the
8-block champion with identical block/recipe; ternary embedding
adds STE noise at input/head only, latent fp32 with wd0.01 as
champion; pre-LN residuals, grad clip 1.0, WSD schedule, lr via
probes {1.25,2.5}e-3 (champion chose 1.25e-3; deeper+ternary-emb
may shift optimum, probes cover both); delta state per block
fresh/bounded as champion; scaler-skip abort >2%, non-finite
logged every 50 steps.
Local pre-push checks: recorded in launch report (py_compile, CPU
fwd/grad both arms, bytes/params/state exact, packed-bypass delta
~0, leak 0.0 with leaky control failing, init deterministic).

Expected JSON stage1: 2-3 probes + 2 headline + 1 summary = 5-6.
Stage2 (if promoted): candidate/control seed1 + plain both seeds
+ diag + 1 summary.

## Result

Stage1 build/launch Dec 20, 2026: see STATE.md head + QUEUE
Q-proof-326 row for push/RUNNING times and ETA (recorded at launch;
this spec locked before push, bands unchanged).
