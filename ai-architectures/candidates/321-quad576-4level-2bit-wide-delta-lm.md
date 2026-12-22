# Candidate 321 — QUAD-576: 4-level 2-bit wide delta (vessel track)

Spec locked Dec 20, 2026 ~01:25 EST, BEFORE stage1 push, after
Q-noise-floor gate lock. Source design: mega2 lane 1
(logs/mega2-design-run-2026-12-19.md), QUEUE Q-proof-321 row.

## Hypothesis

314 ternwide packs ternary {-1,0,+1} into 2 bits/weight and wastes the
fourth code. A 4-level quantizer {-1.5,-0.5,+0.5,+1.5} x s_row at the
exact same shape, bytes, compute, and state as ternwide should recover
part of the STE quantization cost (314: ternwide 3.3976 vs fpwide
3.3142, cost 0.0834 at 3000 steps) for free. At init (normal weights)
quad quant MSE is ~half ternary's (0.137 vs 0.263 at s=absmean).
Novelty honest: 2-bit/4-level QAT and STE are published; ours is the
byte-matched allocation test on the pure DeltaNet trunk, same slice as
314. No mechanism invention claimed.

## Free byte-ledger audit (done Dec 20, before push)

314/320 stored_bytes counter already prices ternary at 2-bit packing
(mp//4 bytes for block matrices + rows*2 fp16 per-row scales + non*2),
NOT base-3 packing. So there is no base-3 re-price: quad at identical
shape is byte-identical to ternwide, 3,487,536B (92.9% of plain
3,753,282B), params 8,697,240, state 2.25x plain, compute ~0.99x
ternwide (same mats, quantizer arithmetic only). Edge is purely the
fourth level. (Base-3 packing would price ternwide mats ~262,926B
cheaper; that packing is not what 314 claimed, so quad is not charged
for it.)

## Arms and recipes (exact, ARM-NAMES: same name = same recipe)

- quad (candidate): d576 H9 dk32 dv64 6blk, no MLP. Block matrices
  Wq/Wk/Wv/Wgate/Wo 4-level STE: s_row = absmean(W_row) detached,
  Q = s * clamp(floor(W/s)+0.5, -1.5, +1.5), levels
  {-1.5,-0.5,+0.5,+1.5}s, latent fp weights, STE gradient. Wbeta/Walpha/
  norms/embedding unquantized (314 precedent). wd0.01 trunk+head,
  nodecay holders 0, WSD schedule (warmup100, stable peak to 2700,
  linear cooldown to 0 at 3000; 318/320 tuned ternwide recipe),
  batch32 seq256, 3000 steps, tail-avg snaps 2400..3000 step100.
- ternwide (decisive baseline / in-leg control): identical shape and
  recipe, ternary STE Q = s * round(clamp(W/s,-1,1)), s=absmean row
  (314/318/320 exact quantizer).
- plain (stage2 only): d255 H4 dk32 dv64 6blk, wd0.01, cosine
  warmup100 to 10% peak, lr 2.5e-3 inherited, tail-avg same snaps.
- All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md), primary
  metric tail_val_ppl (tail-avg val64, eval seeds 90000..90063),
  raw val64/val10 + test reported secondary.

Deviation from mega2 sketch, declared: no MLP h560 (QUEUE row says
same shape/bytes/compute/state as 314 ternwide; an MLP would change
all three and confound the level-count question), and s_row is the
absmean statistic, not a learned LSQ log scale (keeps byte ledger and
optimizer identical to ternwide; learned scales are a follow-up if
quad separates).

## Staging (LEG-STRUCTURE, stage1 launched alone)

Parent driver instruction Dec 20: launch stage 1 ONLY. Deviation from
LEG-STRUCTURE's in-session continuation, declared: stage1 kernel runs
probes + quad seed0 + ternwide seed0 full 3000 horizon and stops;
promote decision is recorded in the summary; stage2 is a separate
push inheriting probe-chosen lrs (no re-probe). Promote rule and
bands unchanged.
- Stage1 promote: gap0 = ternwide seed0 tail64 - quad seed0 tail64
  > -0.02. Gap0 <= -0.02 = "KILLED stage1" (full-horizon seed0;
  seed1/plain not run; claims nothing about the control band).
- Stage2 (promoted only): quad seed1 + ternwide seed1 + plain
  seed0+seed1, same recipes/lrs.
- No PASS verdict before stage2 completes.

## LR probes (trimmed, candidate+control)

Quad + ternwide, 2 lrs {1.25, 2.5}e-3 x 400 steps, schedule_steps=3000,
seed0, probe metric raw val64. Extensions pre-registered
(LEG-STRUCTURE): margin <0.015 -> extend both probes to 600 steps;
edge win by >=0.05 -> add outside lr (5e-3 if 2.5e-3 wins, 6.25e-4
if 1.25e-3 wins) x400. Headline lr = probe-best per arm; divergence
fallback to next ranked lr, stubs written. Plain lr inherited 2.5e-3.

## Bands (pre-registered, never moved; gate locked Dec 20)

Noise floor (Q-noise-floor): plain tail64 SD 0.01177, SE_diff_2v2
0.01177, control band = max(0.02, 2*SE_diff) = 0.0235.
- PASS (stage2, 2-seed means, tail64): gap vs plain > 0.05 AND gap
  over ternwide > 0.02. Bands stand as pre-registered in QUEUE row,
  NOT moved after seeing noise data.
- Recorded call on 0.02 vs 0.0235: the >0.02 ternwide band sits below
  the 0.0235 control band. A final gap in (0.02, 0.0235] is
  PASS-by-pre-registered-band but NOT separated at 2*SE_diff; verdict
  wording must say so and a third seed (both arms) is owed before any
  separation claim. Gap > 0.0235 = separated. SE_diff is unpaired
  plain-only; same-seed pairing may tighten the real diff, so 0.0235
  is conservative.
- Kill: seed1 gain over ternwide < 0.01 (per-seed gap seed1), even if
  mean clears; stage1 gap0 <= -0.02 kill form above.
- Close call within 0.15 of a band edge is already covered by 2
  seeds/arm; the (0.02,0.0235] rule above is the extra-seed trigger.

## Verify gates (in-kernel, fail loud)

Bytes exact quad == ternwide == 3,487,536 < plain 3,753,282; params
exact; schedule multipliers asserted (WSD 1.0@2700, 0.5@2850, 0@3000);
wd groups; batch identity preloaded == batch(seed); FLA fp16 equiv
out_rel <0.02; init quad == ternwide exact at same seed (same latent
init, quantizer is the only difference); quantizer values exactly
{-1.5,-0.5,0.5,1.5}s quad / {-1,0,1}s ternwide; STE latent grads >0,
dead holders none; leak future-swap init + post-train (tail weights)
both arms <1e-5, leaky quad control must FAIL; RF lag7/100 >0;
packed-only eval: latent weights replaced by exact quantized levels,
val64 matches STE eval within 1e-3, packed-code sha256 recorded;
shuffled-scale collapse: quad tail weights with per-row scales
permuted within each matrix (perm seed 321) must collapse
(val64 > headline tail64 + 0.2), recorded either way.
Timing guard projects stage1 total, abort >7200s.

Expected JSON stage1: 4-6 probes + 2 headline + 1 summary = 7-9.
Stage2 (if promoted): 4 headline + 1 summary.

## Result

(pending stage1)
