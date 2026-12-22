# Candidate 314 — Ternary byte-matched wide delta (vessel track)

Dec 19, 2026. Queued behind 313. Vessel-first axis from mega memo
(Tern263 matched-bytes): judge equal BYTES, not equal params — the
regime the on-device vessel actually lives in. 307/285/288 parked.

## Novelty, honest up front
Ternary/1.58-bit weights are published (BitNet b1.58 line); QAT with
straight-through estimator is standard. Ours: byte-matched (not
param-matched) allocation test on a pure DeltaNet trunk at proof scale,
where state is already O(1) and weight bytes are the binding vessel
constraint (mega memo lane 5: batch-1 decode is weight-bytes-bound).

## Mechanism / hypothesis
Plain 263 at bf16: 1,876,641 params = 3.75MB. A ternary trunk can
afford ~8x the parameters at the same bytes (2 bits vs 16, minus
per-row fp16 scales). Candidate: wider/deeper delta trunk (target
~6-8M ternary params, exact shape locked at pre-leg by byte accounting
incl. scales + tied embedding kept bf16 and counted honestly) trained
with STE ternary quantization on block matrices (Wq/Wk/Wv/Wgate/Wo),
latent fp weights, per-row absmean scale. Hypothesis: at proof scale
the trunk is capacity-starved (every mechanism add-on at fixed params
died; scaling d512 passed Dec 18), so bytes spent on more ternary
capacity beat bytes spent on bf16 precision. If true, the vessel
design point shifts hard toward wide-ternary.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm)
- (a) plain d255 bf16 vs 3.5083 decisive (byte reference).
- (b) tern-wide: ternary STE trunk, total stored bytes <= plain bf16
  bytes (embedding + scales itemized; if embedding must shrink to fit,
  that theft is declared and counted).
- (c) fp-wide control: identical wide shape, full-precision weights
  (param-matched to (b), ~8x bytes). Isolates quantization cost: if
  (c) >> (b), ternary training is the problem; if (b) ties (c),
  precision was free to give up.
- (d) tern-plain-shape diagnostic: plain shape ternary (byte saving
  only) if timing allows; not in PASS band.

## PASS pre-registered
tern-wide val <= 3.4583 (>0.05 over plain at equal bytes) AND
fp-wide minus tern-wide gap reported (no band; if tern-wide passes
plain but trails fp-wide by >0.15, verdict is PASS-WITH-CAVEAT:
bytes win, STE cost large). KILL if tern-wide >3.4583. 2 seeds/arm =
close-call rule. No width/STE sweep on kill.

## Gates / stability (before any launch)
VERIFY_ONLY: leak 0.0 all arms + leaky tern (reversed scan) must FAIL;
byte accounting asserted in code (stored bytes computed from shapes,
not estimated); ternary values exactly {-s,0,+s} per row at eval;
STE grad probe (latent grads >0, dead holders exact); init (b)/(c)
identical latent weights; RF lag7/100>0; timing guard (STE overhead
measured, projected <=14400s / $2.5). Stability is the known risk:
lr probes {1.25,2.5,5}e-3 exact schedule, grad clip 1.0, non-finite
skip + >2% fail-fast, cross-arm divergence fallback (310 lesson),
latent-weight RMS logged per block (STE drift diagnostic).

## Verdict
(pending — queued)
