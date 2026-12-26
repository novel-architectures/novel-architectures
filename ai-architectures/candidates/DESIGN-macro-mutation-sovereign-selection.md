# DESIGN (provisional, driver assigns number) MACRO-MUTATION SCREEN
Thomas Dec 25, 2026 19:30 EST: mutation system allowing large-scale
massive purposeful architecture changes. Extends 418 Sovereign
Selection. Design: logs/hyper-evolution-2026-12-25/MACRO-MUTATION.md.
Engine: scripts/hyper_evolution/macro.py + test_macro.py ALL PASS
(768/1000 viable, 10 species, mean magnitude 0.67, zero-gate births,
speciation/fitness-sharing/novelty-decay/probation bars verified).
GPU runner NOT built, nothing launched, 414 undisturbed, STATE/QUEUE
untouched. Do not assign a number here; driver numbers it (418 said
next is 419, but queue may have moved).

## Plain verdict / prediction
8 macro-mutant children, one per operator family, each a whole-body
change with a written hypothesis, vs champion-shape control at
3000 steps, shared teach512, identical batches, byte/state/MAC
viability asserted pre-launch. Predicted best gap +0.01,
P(PROMOTE) ~15-20% (mechanism base rate 0-for-many; priors per
operator in macro.py). Prices whether ANY massive purposeful change
beats the champion body fast, for ~0.9 GPU-h. Champion
xxxlongghost384 2.9901 unchanged by this leg either way; promote
earns confirmation, never a crown.

## Arms
- Control: ghost384 champion shape/recipe, 3000 steps, ship-raw.
- Children (viable subset, one each): gated_delta_10, episodic_cache,
  program_cache, embedding_reclaim, loop_depth_2x, ngram_lookup,
  width_depth_inversion, sleep_consolidation. Sliding-attn child
  excluded: stillborn under 122,880-float state cap unless Thomas
  relaxes vessel state rule (frame decision, not runner's call).
- All: batch32 seq256, identical batch stream, one shared teach512
  discarded, KD 0.5CE+0.5T2KL, lr probe per species {0.625,1.25,2.5}e-3
  x400 steps locked pre-launch (393 confound lesson), zero-gate ramp
  fixed 0->1 steps 0-1000 where applicable, coded bytes <=3,443,486
  asserted actual, state <=122,880, MAC ratio <=1.3 measured wall-clock
  disclosed, leak 0.

## Bands (pre-registered, do not move)
Gap = control raw val64 - child raw val64, per child.
- PROMOTE: best gap > +0.0235 AND second-best gap > 0 AND gates pass.
  Earns ONLY 12k fresh-seed + valH confirmation as new candidate,
  macro island at 15% cap inside 418 system.
- KILL: all gaps <= +0.01. Macro lane closed; species archive kept;
  no operator/ramp/lr rescue variants under this number.
- Otherwise KILLED-BY-BAND. No rescue.
- ENGAGEMENT-FAIL if any child gate=0 never ramps, organ unused
  (ablation delta <0.01), or byte/state assert fails post-hoc.

## Cost / runner owed
9 organisms x 3000 steps + probes, ~0.9 GPU-h PC sequential, $0.
Runner: clone 414/418 population runner, per-species model builder
from Program descriptor, zero-gate ramp, organ ablation readout,
VERIFY_ONLY asserting viability ledger vs actual coded bytes/state/
step-time per species before any leg. Queue behind 414/399/415-417/418
per driver.
