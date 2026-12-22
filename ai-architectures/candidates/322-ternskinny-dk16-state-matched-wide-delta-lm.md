# Candidate 322 — TERNSKINNY dk16: state-matched ternary wide delta (vessel track)

Spec locked Dec 20, 2026 ~04:20 EST, BEFORE stage1 push, after 321
QUAD-576 KILLED (stage2 collected ~04:14 EST). Source design: mega2
lane 9 (logs/mega2-design-run-2026-12-19.md item 5), QUEUE
Q-proof-322 row (pre-registered bands, not moved).

## Hypothesis

314 ternwide's win (+0.1107 over plain at 92.9% stored bytes) came
with 2.25x plain's recurrent state (dk32 dv64 H9). For the vessel
that state is resting memory per stream. Halving the key dim
dk32->dk16 at ternwide width halves state exactly: ternskinny576
state = 1.125x plain, ternskinny512 (d512 H8 dk16) state = plain
exactly. Question: how much of the ternary-width win survives when
state is clawed back to plain's? Key capacity per head is the thing
being spent; width/transformation (the mega2 signal) is kept.
Novelty honest: dk/dv allocation and ternary STE are published;
ours is the state-matched allocation test on the pure DeltaNet
trunk, same slice as 314/321. No mechanism invention claimed.

## Byte / state / compute audit (done Dec 20, before push, 314 counter)

Counter = 321 stored_bytes(): 2-bit packed block mats (mp//4) +
fp16 per-row scales (rows*2) + non-quantized params bf16 (non*2),
per block x6 + tied embedding 1153*d*2 + final LN. Recomputed
locally Dec 20; plain/ternwide reproduce 3,753,282 / 3,487,536
exactly, so the counter is the same instrument.

| arm | shape | params | stored B | vs plain | vs ternwide | state floats | state vs plain | MACs/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain | d255 H4 dk32 dv64 | 1,876,641 | 3,753,282 | 1.000 | 1.076 | 49,152 | 1.000 | 1,860,735 |
| ternwide (314 ref) | d576 H9 dk32 dv64 | 8,697,240 | 3,487,536 | 0.929 | 1.000 | 110,592 | 2.250 | 8,626,752 |
| ternskinny576 | d576 H9 dk16 dv64 | 7,701,912 | 3,235,248 | 0.862 | 0.928 | 55,296 | 1.125 | 7,631,424 |
| ternskinny512 | d512 H8 dk16 dv64 | 6,151,872 | 2,691,456 | 0.717 | 0.772 | 49,152 | 1.000 | 6,095,360 |
| grouped512 (stage2) | d512 H4 dk16 dv128 | 5,733,984 | 2,542,272 | 0.677 | 0.729 | 49,152 | 1.000 | 5,702,144 |

State math: per head dk*dv floats. ternwide 32*64=2048/head,
x9 heads x6 blk = 110,592. ternskinny576 16*64=1024/head x9x6 =
55,296 = exactly half ternwide state, 1.125x plain (2048x4x6 =
49,152). ternskinny512 1024x8x6 = 49,152 = plain exactly.
grouped512 16*128=2048/head x4x6 = 49,152 = plain exactly.
State bytes: fp32 = floats*4 (plain/512/grouped 196,608B,
skinny576 221,184B, ternwide 442,368B); int8 resting = floats*1.
Compute declared, not matched: candidate MACs/tok ~3.3-4.1x plain,
0.71-0.88x ternwide (Wq/Wk shrink with dk). This is a
storage+state-matched claim, same honesty class as 314
(storage-matched only). No compute-matched claim.

## Arms and recipes (exact, ARM-NAMES: same name = same recipe)

- ternskinny576 (candidate A): d576 H9 dk16 dv64 6blk, no MLP.
  Block matrices Wq/Wk/Wv/Wgate/Wo ternary STE: s_row =
  absmean(W_row) detached, Q = s * round(clamp(W/s,-1,1)), levels
  {-1,0,+1}s, latent fp weights, STE gradient (314/318/320/321
  ternwide exact quantizer). Wbeta/Walpha/norms/embedding
  unquantized. wd0.01 trunk+head, nodecay holders 0, WSD schedule
  (warmup100, stable peak to 2700, linear cooldown to 0 at 3000;
  318/320 tuned ternwide recipe), batch32 seq256, 3000 steps,
  tail-avg snaps 2400..3000 step100.
- ternskinny512 (candidate B): identical recipe, d512 H8 dk16 dv64.
- plain (decisive baseline, shared once stage1): d255 H4 dk32 dv64
  6blk, identity (unquantized) forward, wd0.01, cosine warmup100
  to 10% peak, lr 2.5e-3 inherited, tail-avg same snaps. Frozen
  ARM-NAMES recipe, unchanged.
- grouped512 (stage2 only, rival allocation): d512, scan heads H4,
  dk16 dv128 (grouped state: half the scan heads, double dv, same
  total state as plain/skinny512), ternary STE + WSD as above.
  Distinct-hypothesis rival: is state better spent as 8 narrow
  heads (skinny512) or 4 grouped wide-value heads? FLA dk16/dv128
  support smoke-checked in stage2 verify; if FLA rejects dv128,
  declared fallback is the chunkwise scan for this arm only,
  recorded in summary (timing guard still applies).
- All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md),
  primary metric tail_val_ppl (tail-avg val64, eval seeds
  90000..90063), raw val64/val10 + test reported secondary.

## Staging (LEG-STRUCTURE multi-candidate, stage1 launched alone)

Parent driver instruction Dec 20: launch stage 1 ONLY. Deviation
from LEG-STRUCTURE's in-session continuation, declared (321
precedent): stage1 kernel runs probes + ternskinny576 seed0 +
ternskinny512 seed0 + plain seed0 (shared plain once), full 3000
horizon each, and stops; promote decisions recorded per arm in the
summary; stage2 is a separate push inheriting probe-chosen lrs
(no re-probe). Promote rule and bands unchanged.
- Stage1 promote (per arm): gap0 = plain seed0 tail64 - candidate
  seed0 tail64 > -0.02. Gap0 <= -0.02 = that arm KILLED stage1
  (full-horizon seed0; seed1 not run for it).
- Stage2 (promoted arms only): promoted arm(s) seed1 + plain seed1
  + grouped512 seed0+seed1 (grouped runs if at least one arm
  promotes; if none promote, leg closes KILLED stage1 and grouped
  does not run — declared saving, grouped question stays open).
- No PASS verdict before stage2 completes. Summary files:
  proof-322-summary.json (stage1), proof-322-stage2-summary.json
  (stage2, distinct, ack-able).

## LR probes (trimmed, candidate arms only)

Ternskinny576 + ternskinny512, 2 lrs {1.25, 2.5}e-3 x 400 steps,
schedule_steps=3000, seed0, probe metric raw val64. Extensions
pre-registered (LEG-STRUCTURE): margin <0.015 -> extend both
probes to 600 steps; edge win by >=0.05 -> add outside lr (5e-3 if
2.5e-3 wins, 6.25e-4 if 1.25e-3 wins) x400. Headline lr =
probe-best per arm; divergence fallback to next ranked lr, stubs
written. Plain lr inherited 2.5e-3 (no probe). Grouped512 probes
in stage2 kernel with same protocol before its headline (declared
here so stage2 does not improvise).

## Bands (pre-registered QUEUE row, never moved) + metric resolution

QUEUE bands as written: PASS ternskinny576 <= 3.4476 at half
ternwide state; PASS ternskinny512 <= 3.4583 at state <= plain.
Metric mismatch, resolved explicitly BEFORE push (321 precedent:
gap bands primary, bands not weakened): those absolute bars were
derived in the raw-val era — 3.4583 = plain raw 3.5083 - 0.05;
3.4476 = ternwide 314 raw 3.3976 + 0.05. The primary metric is now
tail64, where plain reads higher (noise-floor 5-seed tail64 mean
3.5452, SD 0.01177; 321 in-leg plain tail64 3.5341). Applying the
absolute bars to tail64 would silently strengthen them to a
~0.09-0.10 gap over plain, which is not what was pre-registered.
Resolution, both criteria must hold (AND), neither weakened:
- (a) Absolute bar on the metric it was derived on: 2-seed mean
  raw64 <= 3.4476 (576) / <= 3.4583 (512).
- (b) Tail64 gap vs in-leg plain (2-seed means, same leg, shared
  plain): plain tail64 - candidate tail64 > 0.05 (both arms; for
  576 this is the plain-relative form of its bar, and (a) keeps
  the ternwide-relative intent binding).
PASS per arm = (a) AND (b) after stage2. Either failing = KILLED
for that arm. Control band locked 0.0235 (Q-noise-floor): a tail64
gap in (0.05, 0.05+0.0235] is PASS-by-band; separation wording
must note gap vs 0.0235 control band (gap >0.05 is >2x the band,
so separation is not in doubt at PASS; the band matters only for
near-miss wording). Close call within 0.15 of a band edge is
already covered by 2 seeds/arm; no third seed owed unless a final
gap lands within 0.0235 above the 0.05 edge AND raw64 within
0.0235 below its bar, in which case verdict wording says
PASS-by-band, margin inside control band.
Grouped512: no PASS band of its own (rival/diagnostic); reported
as gap vs plain and vs ternskinny512 at equal state. If grouped
beats skinny512 by >0.0235 (control band) that is a located
finding spawning a follow-up candidate, not a 322 PASS.

## Int8-state horizon eval (eval-only, ~$0, record-only)

QUEUE: "int8-state horizon eval first ~$0". No saved ternwide
checkpoint exists in the repo to eval standalone, so the eval
rides stage1's trained candidate arms (tail-avg weights) at
marginal cost, still before any stage2 spend or PASS claim —
declared deviation from literal "first", same information order.
Per candidate arm seed0 (and seed1 in stage2 if promoted):
sequential val streams, batch4, seq256 chunks carried to 16,384
tokens (64 chunks), state carried across chunks via chunkwise
scan with initial state, three conditions: fp32 state (reference),
int8 snapshot (state quantized per-tensor int8 once after chunk 1,
then fp32 carry), int8 live (state requantized to int8 after
every chunk). CE recorded at horizons 1k/4k/16k tokens. Record-
only vessel diagnostic: no PASS/KILL gate on it; failure/error is
recorded in the headline JSON, never crashes the leg. Mega2 priors:
snapshot P~85%, live ~60%.

## Verify gates (in-kernel, record-and-continue, never assert-crash)

Pre-training asserts (fail before spend): bytes exact per audit
table, skinny576 state == ternwide/2, skinny512/grouped state ==
plain; params exact; schedule multipliers (WSD 1.0@2700, 0.5@2850,
0@3000; plain cosine); wd groups; batch identity preloaded ==
batch(seed); FLA fp16 equiv vs fp32 chunkwise at dk16 (out_rel
<0.02, T=256/130); quantizer values exactly {-1,0,1}s both
candidate arms; plain forward identity (no quantization);
init determinism per arm at seed0; STE latent grads >0, dead
holders none; leak future-swap init both candidate arms + plain
<1e-5, leaky control must FAIL; RF lag7/100 >0.
Post-training gates RECORD pass/fail fields, never assert-crash a
finished leg (321 attempt1 lesson): tail snaps, post-train leak
(<1e-5), packed-match, shuffled-scale collapse (recorded either
way), int8 horizon eval. Leak/packed fail-loud via *_pass=False +
summary verify_gate_failures; driver blocks promotion on a genuine
leak/packed failure.
Packed-match gate fixed per 321 lesson: packed eval replaces
latent mats with exact ternary levels AND bypasses the STE
quantizer in forward (321 double-quantized, gate mathematically
unable to pass); reference is the same eager (uncompiled) model,
same autocast, latent weights, STE forward — identical quantized
weights both sides, so delta should be ~0. Threshold 0.005, set
from measured fp16 eval noise (321 quad marginal delta +0.00154
under the old mismatched path; eager-vs-eager same-weights noise
is far below 0.005, and 0.005 is still 4x under the 0.02 promote
band). Packed-vs-STE equality unit-checked locally per arm before
push (fp32 bypass diff exactly 0.0, double-quant diff large).
Timing guard projects stage1 total, abort >7200s. No
early-kill@1500. Stability: lr vs 3000 horizon via probes, state
blow-up watched via diag state/branch norms, grad clip 1.0,
scaler-skip abort >2%, non-finite logged every 50 steps.

Expected JSON stage1: 4-6 probes + 3 headline + 1 summary = 8-10.
Stage2 (if promoted): promoted seed1 + plain seed1 + grouped
probes/headlines + 1 summary.

## Result

Stage1 RUNNING Dec 20, 2026: pushed 04:22 EST Kaggle Thomas charlesblob/arch-322-ternskinny-stage1-s3000, RUNNING verified 04:22 EST, ETA ~05:05-05:20 EST. Guard exit 0 (1.0h need, live quota 20.89h left refresh 2026-12-26), $0 AWS cumulative $150.4/$200. Local pre-push checks pass: bytes/params/state exact all arms, ternary levels exact, packed-bypass diff 0.0 per candidate arm (double-quant path diff 0.42-0.48), plain identity, state-carry identity, manifest embed byte-identical.
