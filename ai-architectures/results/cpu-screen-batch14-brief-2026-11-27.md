# CPU Screen — Batch 14 Brief (2026-11-27)

**Result: no new best. All four perblock variants beat the control
on both seeds, but none beats perblock itself (8.249, mean gap
0.422). Two of them tie perblock exactly — one by construction
(concat IS perblock in different clothes), one by measurement
(scale adds nothing). The readout ladder looks saturated at this
scale: every refinement of the perblock form ties or loses.**

Batch 14 pushes on batch 13's new best: the perblock readout
(cd-headread-perblock, val 8.249 seed 0, 8.281 seed 1, mean gap
0.422 — the shared projection was the bottleneck, and per-lattice
linear maps beat shared (8.376), MLP (8.522) and gate). Four
genuinely different pushes on that form: perblock on the stack
lattices only, perblock plus a learnable per-lattice scalar,
perblock plus a per-lattice LayerNorm, and the concatenated
lattices through one projection. All on the comp101 base
(--lattice --causal-ttt).

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **da-headread-perblock-stackonly** | **8.426** | 8.384 | 476,138 | **−0.221** | 8.710 | ttt+headread-perblock-stackonly | **BEATS, below bar, confirmed seed 1 −0.204** |
| **db-headread-perblock-scale** | **8.254** | 8.256 | 488,431 | **−0.393** | 8.440 | ttt+headread-perblock-scale | **BEATS, below bar, confirmed seed 1 −0.453, ties perblock** |
| **dc-headread-perblock-norm** | **8.357** | 8.288 | 489,066 | **−0.290** | 8.500 | ttt+headread-perblock-norm | **BEATS, below bar, confirmed seed 1 −0.319** |
| **dd-headread-perblock-concat** | **8.249** | 8.243 | 488,426 | **−0.398** | 8.450 | ttt+headread-perblock-concat | **BEATS, below bar, confirmed seed 1 −0.443, ties perblock** |
| cd-headread-perblock (batch 13, for reference) | 8.249 | 8.243 | 488,426 | −0.398 | 8.450 | ttt+headread-perblock | **still the best screen number** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing meets the bar. Leak gate PASS (0.000e+00) for all four
before the batch ran. Batch ran clean, 12:29–13:09Z, all OK, 200
steps each, no NaN (no VM restart this time). Single-threaded
launch (OMP/MKL/TORCH_NUM_THREADS=1), alongside the MQAR 64-pair
batch (PIDs 1692/1725, untouched). Seed-1 runs done 14:05:14Z.

Mean gaps across seeds (seed-0 gap / seed-1 gap): da −0.213
(−0.221 / −0.204), db −0.423 (−0.393 / −0.453), dc −0.304
(−0.290 / −0.319), dd −0.421 (−0.398 / −0.443). Perblock for
reference: −0.422 (−0.398 / −0.445). db's mean gap (−0.423) is
0.001 better than perblock's — pure noise, not a new best.

## da-headread-perblock-stackonly — perblock on the 2 stack lattices only

- **Val 8.426, −0.221 vs c1. Test 8.384 (−0.181).** Params c1 +
  8,192 (476,138 — two zero-init 64→d projections, one per
  stack lattice; recall + TTT lattices unread).
- **Confirmed at seed 1: val 8.522 vs the seed-1 control 8.726
  (−0.204), test 8.432 vs 8.682.** Mean gap −0.213.
- **Worse than perblock-all by 0.177 on seed 0**, and the gap
  holds on seed 1 (8.522 vs perblock's 8.281). Diagnostics:
  readout norm 0.565 (seed 0) / 0.519 (seed 1), the smallest in
  the batch; lattice-zero costs 7.16 (15.59 vs 8.43); MLP tap
  costs 1.85; TTT tap ~0; stack ablation 0.28. TTT recon 0.467.
- **What it means:** the recall + TTT lattices DO contribute
  to the perblock readout — dropping them costs ~0.18. The win
  needs all five lattices, not just the stack ones. (Perblock on
  the last-stack lattice alone is exactly the plain headread,
  8.403 — already answered by batch 11 vs 13; stackonly was the
  untested version of that question, and it answers the same
  way: fewer lattices, worse number.)

## db-headread-perblock-scale — perblock + learnable per-lattice scalar

- **Val 8.254, −0.393 vs c1. Test 8.256 (−0.309).** Params c1 +
  20,485 (488,431 — perblock's five projections plus five
  scalars, init 1.0).
- **Confirmed at seed 1: val 8.273 vs 8.726 (−0.453), test
  8.221 vs 8.682.** Mean gap −0.423 — a dead tie with
  perblock's −0.422 (seed-0 gap 0.005 worse, seed-1 gap 0.008
  better, both far inside noise).
- Diagnostics: readout norm 0.799 / 0.779, lattice-zero costs
  7.82 (16.07 vs 8.25), MLP tap 0.85, TTT tap ~0, stack
  ablation 0.19. TTT recon 0.354 — essentially perblock's
  numbers throughout (perblock: norm 0.824, zero 7.78, MLP
  0.85, recon 0.353).
- **What it means:** per-lattice weighting adds nothing beyond
  per-lattice direction. The projections already learn their
  own scales; a separate scalar per lattice is redundant.
  Like the gate (batch 12) and the MLP (batch 13), it is
  decoration on the linear per-lattice form.

## dc-headread-perblock-norm — perblock + per-lattice LayerNorm

- **Val 8.357, −0.290 vs c1. Test 8.288 (−0.277).** Params c1 +
  21,120 (489,066 — perblock plus five LayerNorm(64)s).
- **Confirmed at seed 1: val 8.407 vs 8.726 (−0.319), test
  8.301 vs 8.682.** Mean gap −0.304.
- **Worse than perblock by 0.108 on seed 0** (0.126 on seed
  1), despite having the largest readout norm in the screen
  (1.013 seed 0 / 0.957 seed 1) and the best 30-step smoke val
  (14.06, vs perblock's 14.29). Diagnostics: lattice-zero
  costs **8.87** (17.23 vs 8.36), the largest zero cost yet;
  MLP tap costs only 0.36; TTT tap ~0; stack ablation 0.14.
  TTT recon 0.202, the best recon in the screen — another
  recon/LM dissociation (best recon, worse LM than perblock).
- **What it means:** normalizing the lattices before the
  readout makes the readout engage harder (norm 1.01, zero
  cost 8.87) and buys nothing — it costs ~0.11. The raw
  lattice scales carry information the projections use; the
  LayerNorm strips it. Readout norm does not track LM: the
  biggest norm in the screen belongs to a worse model.

## dd-headread-perblock-concat — concatenated lattices, one projection

- **Val 8.249, −0.398 vs c1. Test 8.243 (−0.322).** Params c1 +
  20,480 (488,426 — ONE zero-init Linear(320, d) over the
  concatenated five lattices; same param count as perblock).
- **Confirmed at seed 1: val 8.283 vs 8.726 (−0.443), test
  8.221 vs 8.682.** Mean gap −0.421, vs perblock's −0.422.
- **The numbers tie perblock to the third decimal on both
  seeds** (seed 0: val 8.24891 vs perblock's 8.24889, test
  8.24309 vs 8.24316; seed 1: val 8.283 vs 8.281, test 8.221
  vs 8.220). Diagnostics are perblock's throughout: readout
  norm 0.824 / 0.783, lattice-zero 7.77, MLP tap 0.85, TTT
  tap ~0, stack ablation 0.20, recon 0.353.
- **What it means:** this is not a tie between two mechanisms
  — it is the same mechanism twice. A linear map from the
  concatenated [z1;...;z5] to d IS the sum of five per-block
  linear maps (the column blocks of the one matrix), with the
  same zero init and the same gradients up to floating-point
  summation order (one big matmul vs five small ones — hence
  the 5th-decimal difference). Concat adds no cross-lattice
  mixing because the map is linear; any mixing would need a
  nonlinearity, and the MLP readout (batch 13) already showed
  the shared nonlinearity loses. Closed as a distinct
  direction: concat ≡ perblock.

## What it implies

The readout ladder is now plain 8.403 → all-shared 8.376 →
all-perblock 8.249, and batch 14 shows the top rung is flat:
stackonly loses (−0.177), norm loses (−0.108), scale ties
(−0.005), concat ties by identity. Four refinements, zero
improvement. The per-lattice linear readout looks like the
right final form of this mechanism at screen scale, and
further readout-form tweaks are unlikely to find the missing
~0.1–0.4 to the bar. What has NOT been tried yet on this
axis: perblock combined with the keytap (the keytap diluted
the SHARED readout in batch 12 — untested on perblock, a
long shot); perblock feeding the stack controller as well as
the head (combining the readout win with a block tap —
excluded from this batch as confounded with the readout read,
still untested); the readout at GPU scale (d=128, 1500 steps
— the screen gap may widen or vanish there, and the standing
rule says only scale things that are EXTREMELY promising, so
this needs a call, not an automatic launch); a second readout
stream at an intermediate depth (read the lattices at the
middle stack block as well as the head — a depth-wise
readout at two depths instead of one).

## Smoke check — param counts, all exact

- da 476,138 (expected 476,138), 30-step val 15.033,
  readout norm 0.400, zero 17.14.
- db 488,431 (expected 488,431), 30-step val 14.283,
  readout norm 0.782, zero 17.16.
- dc 489,066 (expected 489,066), 30-step val 14.060 (best
  of the four at 30 steps — barely trained, do not over-read;
  it did not hold at 200 steps), readout norm 1.247, zero
  19.69.
- dd 488,426 (expected 488,426), 30-step val 14.287,
  readout norm 0.789, zero 17.17 — already tied with
  perblock's 30-step smoke (14.287) at 30 steps.

## Totals

Batches 1–14: **45 candidates, twelve sub-control results, all
in the readout family** (plain headread ×2 seeds, headread-all
×2, headread-gate, headread+keytap, headread-ownwide seed 0
only, headread-mlp seed 0 only, headread-perblock ×2,
perblock-stackonly ×2, perblock-scale ×2, perblock-norm ×2,
perblock-concat ×2). Best screen number: **headread-perblock
8.249** (two-seed mean 8.265, mean gap 0.422; scale's mean gap
0.423 is a rounding-level tie, not a new best). Nothing has
met the >0.5 bar; perblock remains the closest yet, and the
closest any refinement has come to beating it is a tie. The
kill list now covers every TTT inner-loop variation, every
surround-the-lattice variant, the lattice recurrence itself,
the stack action set, three mixing families, a different
objective, more test-time compute, a different memory, the
full xLSTM[7:1], a learned reset gate, a product-unit
candidate, all four Latent Lattice conditioning forms (FiLM,
input injection, affine rule — dead; depth-wise readout —
alive), the readout-only lattice at two widths, and now four
perblock refinements (stack-only, per-lattice scalars,
per-lattice LayerNorm, concatenation — the last of which is
the same mechanism as perblock).

## Files

- Batch: `scripts/cpu-screen/batch14.txt`
- Results: `results/cpu-screen-da-headread-perblock-stackonly.json`,
  `results/cpu-screen-da-headread-perblock-stackonly-seed1.json`,
  `results/cpu-screen-db-headread-perblock-scale.json`,
  `results/cpu-screen-db-headread-perblock-scale-seed1.json`,
  `results/cpu-screen-dc-headread-perblock-norm.json`,
  `results/cpu-screen-dc-headread-perblock-norm-seed1.json`,
  `results/cpu-screen-dd-headread-perblock-concat.json`,
  `results/cpu-screen-dd-headread-perblock-concat-seed1.json`
- Smoke results: `results/cpu-screen-smoke-da-headread-perblock-stackonly.json`,
  `results/cpu-screen-smoke-db-headread-perblock-scale.json`,
  `results/cpu-screen-smoke-dc-headread-perblock-norm.json`,
  `results/cpu-screen-smoke-dd-headread-perblock-concat.json`
- Scripts: `scripts/cpu-screen/smoke14.sh`,
  `scripts/cpu-screen/seed1-14.sh`
- Log: `logs/cpu-screen-batch14.log` (batch done
  2026-11-27T13:09:33Z), `logs/cpu-screen-smoke14.log`,
  `logs/cpu-screen-da-db-dc-dd-seed1.log` (all four seed-1
  runs; done 2026-11-27T14:05:14Z)
- Code: `prototypes/torch_lab/comp85.py`
  (`lattice_headread_perblock_stackonly` /
  `lattice_headread_perblock_scale` /
  `lattice_headread_perblock_norm` /
  `lattice_headread_perblock_concat`, perblock projections
  reused + per-lattice scalars / LayerNorms / concat
  projection, branches in `charlm_hidden`),
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-headread-perblock-stackonly` /
  `--lattice-headread-perblock-scale` /
  `--lattice-headread-perblock-norm` /
  `--lattice-headread-perblock-concat` + result fields;
  flags passed into run_charlm85() AND into the Comp85Model
  construction inside it),
  `scripts/leak-check.py` (all four flags, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
