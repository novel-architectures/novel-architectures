# Candidate 320 Critic 8K — tuned plain vs tuned ternwide, era decider

Dec 19, 2026 evening. Source: QUEUE Q-proof-320 (absorbs 318a),
logs/probability-ranking-2026-12-19.md. P(gap>0.02)=70%,
P(gap>0.05)=40%, E[gap]~+0.055. Purpose: falsify or confirm the
ternary era at a horizon where recipe/horizon effects can no longer
hide. 314 PASS gap +0.1107 at 3000 steps (ternwide 3.3976 vs plain
3.5083, storage-matched only, compute 2.6x, state 2.25x). 318: WSD
ternwide 3.3667 vs ternbase 3.3806 (+0.0139 sub-band), ternlal dead.
319 KILLED: no recipe lever beat plain on tail-avg (plain tail64
3.5306 best; wd01wsd 3.5397, wd10cos 3.5379, stack 3.5584), so per
319 spec 320 plain uses the plain recipe. UNSTAGED decider exception
per continuous-engine/LEG-STRUCTURE.md: era kill/keep needs both
seeds regardless of seed0. No early-kill.

## Arms (8000 steps, 2 seeds/arm, seq256 batch32, FLA bf16 scan)
- plain: d255 H4 dk32 dv64 6blk bf16, params 1,876,641, stored
  3,753,282B. Recipe = 319 winner: wd0.01 trunk+head, cosine
  (warmup 100, to 10% peak at 8000), tail-avg primary.
- ternwide: d576 H9 dk32 dv64 6blk STE ternary Wq/Wk/Wv/Wgate/Wo
  per-row absmean scale, params 8,697,240, stored 3,487,536B
  (92.9% of plain bytes). Recipe = best tern recipe measured (318
  ternwsd): wd0.01 trunk+head, WSD (warmup 100, stable peak to
  7200, linear cooldown to 0 at 8000), tail-avg primary.
Each arm gets its best measured recipe; that is the critic question.
Declared caveat: tail-avg helped cosine plain in 319 (raw64 3.5521
-> tail64 3.5306) and was ~neutral for WSD arms; applying the same
tail-avg primary to both is the pre-registered delivered-model
metric, raw gap reported secondary, no verdict shopping on raw.

## Primary metric + eval
Tail-avg checkpoint average, snapshots 6400,6600,...,8000 (9 snaps,
uniform, last 20% as 319), applied to both arms. Eval 64 fixed
batches (seeds 90000..90063) val+test as adopted in 319; first-10
subset reported for continuity with 3.5083/3.3976. Raw final
checkpoint val/test also reported. Mid-val at 4000 recorded only.
Leak future-swap at init AND post-train (tail-avg weights), leaky
reversed-scan ternwide must fail.

## LR probes (trimmed per LEG-STRUCTURE, both arms probed)
Recipe/horizon new for both arms at 8000, so no inherited lr.
2 lrs {1.25, 2.5}e-3 x 400 steps, schedule_steps=8000 (full
horizon shape), warmup 100, seed0, ranked by val64@400.
Extensions pre-registered: margin <0.015 -> extend both probes to
600 steps, choose by val64@600; winner margin >=0.05 at grid edge
-> add outside lr (5e-3 if 2.5e-3 wins, 6.25e-4 if 1.25e-3 wins)
x400. Headline lr = probe-best per arm; divergence fallback to next
ranked lr, stubs written (310 lesson), diverged stubs count in JSON.

## Bands (pre-registered, never moved; gap = plain tail64 - tern tail64)
- PASS (era retained): gap > 0.05.
- KILL-ERA: gap < 0.02 -> ternary derivatives pause, pivot
  (321-323 reprice/skip per QUEUE).
- WEAK (0.02 <= gap <= 0.05): gap retained sub-band; neither era
  confirmation nor kill; 321+ repriced by driver/Thomas, no
  automatic derivative launch on a WEAK read.
2 seeds/arm = close-call rule, no third seed owed. Per-seed gaps
reported; verdict on mean gap only.

## Audits (diagnostic, not banded)
- Recall probe on tail-avg weights, both arms identical probe:
  16 random key-value pairs at positions 0..31, filler to 192,
  8 distinct-pair queries at 192+4j, predict value token; acc +
  mean CE vs chance 1/1153. Measures state recall, not LM quality.
- Bytes/state/latency: stored bytes asserted exact; recurrent state
  floats total (plain 49,152 vs ternwide 110,592 = 2.25x) + fp32/
  bf16/int8 state bytes; train s/step + inference latency batch1/
  batch32 seq256; per-token matmul MAC estimate from shapes.
Storage-matched only caveat stands whatever the gap: compute and
state are not matched, latent fp weights in training.

## Gates / stability (in-kernel verify first, local CPU verify before push)
Bytes exact + tern < plain; schedule multipliers asserted (cosine
0.1@8000, WSD 1.0@7200, 0.5@7600, 0@8000); wd groups 0.01 trunk+head
both arms, nodecay holders 0; ternary values exactly {-s,0,+s};
STE latent grad >0 all matrices, dead holders exact; leak 0.0 init
both arms, leaky ternwide FAILS, post-train leak tail weights <1e-5;
FLA equiv out_rel <0.02; RF lag7/100/200 >0; recall-probe sanity
finite on untrained model; timing guard projected <=12,600s.
Stability: WSD holds peak to 7200 (long dwell is the 318 recipe's
known risk); grad clip 1.0, non-finite skip + >2% fail-fast,
divergence fallback per arm. Expected JSON 9-11 (4-6 probes +
4 headline + 1 summary, stubs incl).

Novelty honest: ternary/STE, WSD, tail-avg all published; ours is
the byte-matched wide shape + this matched-horizon critic test.
Compute: Kaggle Thomas free first (quota 25.53h/30 live Dec 19
~20:28 EST, refresh Dec 26; Andrew account fp16 bench running, do
not collide); projected ~2.1h; AWS spend guard committed $0,
cumulative ~$150.4/$200. 285/288/307 parked untouched.
