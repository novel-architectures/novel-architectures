# Candidate 293 — FIFO ring + fading summary (Scrap S-332, assigned by driver Dec 17, 2026)

## Core mechanism (plain words)
Plain 263 DeltaNet compresses all history into one fixed matrix state.
293 keeps the last W=16 tokens exactly in a FIFO ring (exact KV attention
over the ring) and folds each evicted token into the DeltaNet state as a
fading summary. Recent context is lossless; old context is compressed.
Spec: Scrap launch package q6-s332-launchpkg (scrap-read-1330), toy
cos=1.000 in-window, state -21.9%; projected 0.1538 s/step seq256
(0.375 ring/delta FLOP ratio), timing UNVERIFIED on GPU.

## Novelty, honestly
Exact-window + recurrent-summary hybrids are published territory
(sliding-window attention + SSM hybrids). Ours is the pure-263-shape
transfer test: does exact recent memory fix what the delta state loses,
at matched budget vs plain FLA 3.5083. Clean result if it wins, not an
invention. Different axis from the 281-292 add-on kills (memory layout,
not write algebra/gain/geometry/bias).

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds, FLA bf16:
- (b) ring16: FIFO W=16 exact KV + eviction fold into delta state.
- (c) plain: decisive plain 263 FLA, must replicate ~3.5083.
- (d) control: exact FIFO ring W=16, zero summary update (no eviction
  fold) — isolates the fading summary's contribution.
PASS (plain-ring16) > 0.05 AND (control-ring16) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3); timing guard
abort if >0.29 s/step seq256 (2.5x plain); leak/equiv/grad gates,
VERIFY_ONLY first. Step-1500 early-kill gate T=0.00 applies
(logs/eff-earlykill-2026-12-17.md).
Param-match note: ring KV projections must be counted in pre-leg; if
params exceed plain by >1%, trim width or record as confound before launch.

## Status
Queued Dec 17, 2026 behind relaunched 292 (ETA ~15:15 EST). NOT launched:
GPU busy, second-leg rule. Launch on 292 collect: spend guard est ~$0.9,
ps-check/GPU-idle, generic collector, registry, backstop shutdown.
288 demoted, 289 novelty-killed: do not launch. Q-scale-263fix gated
behind Kaggle refresh Dec 19.
