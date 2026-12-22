# Candidate 323 — TERNMLP-6 RESIZED: ternary SwiGLU MLP inside the wide delta trunk

Spec locked Dec 20, 2026 ~06:50 EST, BEFORE stage1 push, after 322
TERNSKINNY stage2 KILLED (collected ~06:44 EST, acked 82). Source:
QUEUE Q-proof-323 row (pre-registered bands, not moved); mega-2
TernMLP-6 shape byte-audited in 318 spec at 1,895,280B (~50% of
plain bytes, underfills) and ordered resized ~2x before any launch.

## Hypothesis

Every ternwide-family arm so far (314/318/320/321/322) is mixer-only:
no MLP/FFN at all, all stored bytes in the delta mixer + embedding.
314's win says ternary width is cheap storage; the open allocation
question is whether some of that byte budget earns more as a ternary
SwiGLU MLP (per-token transformation, the thing 312/317 hinted at:
mlp6narrow diag +0.0489, swiglu6 +0.0711 killed on control band)
than as pure mixer width. Candidate trades mixer width d576->d448
and spends the freed bytes on a ternary SwiGLU h544 in every block,
at (near-)identical stored bytes to ternwide. If it beats ternwide
by >0.02 at equal bytes, MLP allocation is a real axis for the
vessel; if not, mixer-only width stands and the axis closes.
Novelty honest: ternary STE (BitNet b1.58 line), SwiGLU, and
DeltaNet are all published; ours is only the byte-matched allocation
test on this trunk, same slice as 314/321/322. No mechanism claimed.

## Byte / MACs / state audit (done Dec 20, before push, 314 counter)

Counter = 322 stored_bytes() extended with MLP mats: 2-bit packed
block mats (mp//4) + fp16 per-row scales (rows*2) + non-quantized
params bf16 (non*2), per block x6 + tied embedding 1153*d*2 + final
LN. MLP arms add a second LN per block (2d in non). Recomputed
locally Dec 20: plain/ternwide reproduce 3,753,282 / 3,487,536 and
the original mega-2 TernMLP-6 (d320 H5, SwiGLU h320) reproduces
1,895,280 exactly, so the counter is the same instrument.
Resize choice: d448 H7 with SwiGLU h544 is the widest-MLP shape
under ternwide bytes at h multiple of 8 (h552 = 3,489,168B exceeds
ternwide by 1,632B; d512 forces h248, an MLP too narrow to test the
allocation question; d384 h920 spends more on MLP but cuts mixer
width/state further than the question needs).

| arm | shape | params | stored B | vs plain | vs ternwide | state floats | state vs plain | MACs/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain (stage2 ref) | d255 H4 dk32 dv64, no MLP | 1,876,641 | 3,753,282 | 1.000 | 1.076 | 49,152 | 1.000 | 1,860,735 |
| ternwide (314 control) | d576 H9 dk32 dv64, no MLP | 8,697,240 | 3,487,536 | 0.929 | 1.000 | 110,592 | 2.250 | 8,626,752 |
| ternmlp448 (candidate) | d448 H7 dk32 dv64 + SwiGLU h544 | 9,769,704 | 3,472,848 | 0.925 | 0.996 | 86,016 | 1.750 | 9,720,256 |
| gelumlp448 (MLP-form control, stage2) | d448 H7 dk32 dv64 + GELU h816 | 9,769,704 | 3,469,584 | 0.924 | 0.995 | 86,016 | 1.750 | 9,720,256 |

Candidate vs ternwide: stored bytes 0.996x (14,688B under), state
0.778x, MACs/tok 1.127x — storage-matched claim only, same honesty
class as 314 (compute and state declared, not matched; state is
actually lower than ternwide, which helps the vessel reading if it
passes). GELU control is params/MACs/state-identical to candidate
(2x816 = 3x544 MLP mats) and 3,264B (0.09%) under candidate bytes
(fewer scale rows) — form isolation at equal everything else.
State bytes: fp32 = floats*4 (candidate/control 344,064B, ternwide
442,368B, plain 196,608B); int8 resting = floats*1.

## Arms and recipes (exact, ARM-NAMES: same name = same recipe)

- ternmlp448 (candidate): d448 H7 dk32 dv64 6blk. Block = delta
  mixer residual, then MLP residual: x += Wo(gate * scan) as 314;
  x += Wmdown( silu(Wmgate(ln2(x))) * Wmup(ln2(x)) ). All mixer mats
  (Wq/Wk/Wv/Wgate/Wo) and MLP mats (Wmup/Wmgate/Wmdown) ternary STE:
  s_row = absmean(W_row) detached, Q = s * round(clamp(W/s,-1,1)),
  levels {-1,0,+1}s, latent fp, STE gradient (314 exact quantizer).
  Wbeta/Walpha/norms/embedding unquantized. wd0.01 trunk+head,
  nodecay holders 0, WSD schedule (warmup100, stable peak to 2700,
  linear cooldown to 0 at 3000; 318/320 tuned ternwide recipe),
  batch32 seq256, 3000 steps, tail-avg snaps 2400..3000 step100.
- ternwide (314 control, decisive baseline): d576 H9 dk32 dv64 6blk,
  no MLP, ternary STE + WSD as above (320 tuned recipe). Existing
  arm name/recipe, unchanged.
- gelumlp448 (MLP-form control, stage2 only): identical to candidate
  except MLP is 2-matrix GELU: x += Wmdown( gelu(Wmup(ln2(x))) ),
  h816. Isolates SwiGLU form vs plain GELU form at equal
  params/MACs/state/near-equal bytes. No PASS band of its own;
  candidate-vs-gelu gap reported (317 lesson: form alone was
  +0.015, under the 0.0235 control band).
- plain (stage2 reference): d255 H4 dk32 dv64 6blk, identity
  forward, wd0.01, cosine warmup100 to 10% peak, lr 2.5e-3
  inherited. Frozen recipe, unchanged.
- All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md),
  primary metric tail_val_ppl (tail-avg val64, eval seeds
  90000..90063), raw val64/val10 + test reported secondary.

## Staging (LEG-STRUCTURE, control-relative, stage1 launched alone)

Binding band is control-relative (vs 314), so decisive baseline =
ternwide, not plain (LEG-STRUCTURE: plain-gap staging on a
control-relative leg promotes everything and saves nothing; 318
precedent). Parent driver instruction Dec 20: launch stage1 ONLY.
Deviation from LEG-STRUCTURE in-session continuation, declared
(321/322 precedent): stage1 kernel runs probes + ternmlp448 seed0 +
ternwide seed0, full 3000 horizon each, and stops; promote decision
recorded in summary; stage2 is a separate push inheriting
probe-chosen lrs (no re-probe of candidate/ternwide). Promote rule
and bands unchanged.
- Stage1 promote: gap0 = ternwide seed0 tail64 - ternmlp448 seed0
  tail64 > -0.02. Gap0 <= -0.02 = KILLED stage1 (full-horizon
  seed0; seed1/controls/plain not run; claims nothing about the
  plain band).
- Stage2 (promoted only): ternmlp448 seed1 + ternwide seed1 +
  plain seed0+seed1 (lr inherited 2.5e-3) + gelumlp448 seed0+seed1
  (probes in stage2 kernel, same protocol, before its headline —
  declared here so stage2 does not improvise).
- No PASS verdict before stage2 completes. Summary files:
  proof-323-summary.json (stage1), proof-323-stage2-summary.json
  (stage2, distinct, ack-able).

## LR probes (trimmed, candidate + control)

Ternmlp448 + ternwide, 2 lrs {1.25, 2.5}e-3 x 400 steps,
schedule_steps=3000, seed0, probe metric raw val64. Extensions
pre-registered (LEG-STRUCTURE): margin <0.015 -> extend both probes
to 600 steps; edge win by >=0.05 -> add outside lr (5e-3 if 2.5e-3
wins, 6.25e-4 if 1.25e-3 wins) x400. Headline lr = probe-best per
arm; divergence fallback to next ranked lr, stubs written. Plain lr
inherited 2.5e-3 (no probe, stage2). Gelumlp448 probes in stage2
kernel with same protocol.

## Bands (pre-registered QUEUE row, never moved)

PASS (after stage2, 2-seed tail64 means, all must hold):
- (a) gap vs plain: plain tail64 - ternmlp448 tail64 > 0.05, AND
- (b) gap vs 314 control: ternwide tail64 - ternmlp448 tail64
  > 0.02, AND
- (c) leak + packed-match gates pass on candidate seed1.
Either numeric band failing = KILLED. Control band locked 0.0235
(Q-noise-floor, SE_diff_2v2 0.01177): band (b) at 0.02 sits inside
the control band, so a (b) gap in (0.02, 0.0235] is PASS-by-band,
not separated — verdict wording must say so, and a separation claim
would owe a third seed (321 precedent). Gap >0.0235 = separated.
Close-call second seed satisfied by stage2 design (2 seeds/arm);
no third seed owed for the PASS/KILL verdict itself. Gelumlp448:
diagnostic only, gap vs candidate reported against 0.0235.
verdict_spec in summary JSON carries candidate/control/plain arms
and both bands so arch-tick parses it (band_plain 0.05,
band_control 0.02, control_band_locked 0.0235).

## Verify gates (in-kernel, record-and-continue, never assert-crash)

Pre-training asserts (fail before spend): bytes exact per audit
table all stage1 arms + gelumlp448 counter check; params exact;
candidate bytes <= ternwide bytes; state candidate < ternwide;
schedule multipliers (WSD 1.0@2700, 0.5@2850, 0@3000); wd groups;
batch identity preloaded == batch(seed); FLA fp16 equiv vs fp32
chunkwise at dk32/dv64 (out_rel <0.02, T=256/130); quantizer values
exactly {-1,0,1}s both arms incl MLP mats; init determinism per arm
at seed0; STE latent grads >0 all quant mats incl MLP, dead holders
none; leak future-swap init both arms <1e-5, leaky candidate must
FAIL; RF lag7/100 >0.
Post-training gates RECORD pass/fail fields, never assert-crash a
finished leg (321 attempt1 lesson): tail snaps, post-train leak
(<1e-5), packed-match (bypass gate, threshold 0.005, 322-fixed:
packed eval replaces latent mats with exact ternary levels AND
bypasses STE quantizer; reference same eager model/autocast/latent
STE — identical quantized weights, delta ~0), shuffled-scale
collapse (recorded either way). Leak/packed fail-loud via
*_pass=False + summary verify_gate_failures; driver blocks
promotion on a genuine leak/packed failure. Packed-vs-STE equality
unit-checked locally per arm before push (fp32 bypass diff exactly
0.0 incl MLP mats).
Timing guard projects stage1 total, abort >7200s. No
early-kill@1500. Stability: lr vs 3000 horizon via probes, state/
branch/MLP norms watched via diag, grad clip 1.0, scaler-skip abort
>2%, non-finite logged every 50 steps.

Expected JSON stage1: 4-6 probes + 2 headline + 1 summary = 7-9.
Stage2 (if promoted): candidate/ternwide seed1 + plain both seeds +
gelu probes/headlines + 1 summary.

## Result

Stage1 RUNNING Dec 20, 2026: pushed 06:49 EST Kaggle Thomas
charlesblob/arch-323-ternmlp-stage1-s3000, RUNNING verified 06:57 EST (queued ~8min), ETA ~07:30-07:45 EST. Guard exit 0 (0.7h need, ledger
quota Thomas 20.89h left refresh 2026-12-26), $0 AWS cumulative
$150.4/$200. Local pre-push checks pass: bytes/params/state exact
all arms incl gelumlp448 counter, packed-bypass diff 0.0 per arm
incl MLP mats (double-quant diff 0.45-0.48), MLP forward/grad
smoke pass. Byte audit: candidate 3,472,848B (0.996x ternwide),
MACs/tok 9,720,256 (1.127x ternwide), state 86,016 (0.778x
ternwide, 1.75x plain); gelu control params/MACs/state-identical,
3,469,584B.
