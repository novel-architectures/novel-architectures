# CPU Screen — Batch 15 Brief (2026-11-27)

**Result: no new best. All four beat the control on both seeds,
but none beats perblock itself (8.249, mean gap 0.422). The
closest is a tie in all but name: ea-keytap's mean gap is
−0.415, 0.007 behind perblock. The readout ladder is now
saturated in placement as well as in form — feeding the readout
to the controller, to a second depth, or back into the lattice
all tie or lose. The head is where the readout's value lives.**

Batch 15 stops refining the perblock form (batch 14 showed the
form is saturated: scale/concat tie, stackonly/norm lose) and
puts the readout somewhere NEW instead. Four genuinely different
placements, all perblock at the head plus one new path: the TTT
key tap, the stack controller, a second readout at an
intermediate depth, and feedback into the lattice recurrence.
All on the comp101 base (--lattice --causal-ttt).

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **ea-headread-perblock-keytap** | **8.281** | 8.234 | 490,474 | **−0.366** | 8.429 | ttt+keytap+headread-perblock | **BEATS, below bar, confirmed seed 1 −0.464, ties perblock** |
| **eb-headread-perblock-ctrl** | **8.284** | 8.217 | 488,426 | **−0.363** | 8.468 | ttt+headread-perblock-ctrl | **BEATS, below bar, confirmed seed 1 −0.446** |
| **ec-headread-perblock-midread** | **8.370** | 8.305 | 504,810 | **−0.277** | 8.449 | ttt+headread-perblock-midread | **BEATS, below bar, confirmed seed 1 −0.370** |
| **ed-headread-perblock-latfeed** | **8.266** | 8.246 | 504,810 | **−0.381** | 8.418 | ttt+headread-perblock-latfeed | **BEATS, below bar, confirmed seed 1 −0.429** |
| cd-headread-perblock (batch 13, for reference) | 8.249 | 8.243 | 488,426 | −0.398 | 8.450 | ttt+headread-perblock | **still the best screen number** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing meets the bar. Leak gate PASS (0.000e+00) for all four
before the batch ran. Batch ran clean, 14:36–14:58Z, all OK, 200
steps each, no NaN (no VM restart during the batch). Single-
threaded launch (OMP/MKL/TORCH_NUM_THREADS=1). Seed-1 runs done
15:08:29Z — after a VM restart killed the first seed-1 attempt
~15:01Z (ea, mid-run); relaunched 15:02:36Z, nothing lost. The
restart also killed the MQAR 64-pair batch (not this batch's
work — flagged to the coordinator); the seed-1 runs then took
78–80 s each vs 269–290 s for seed 0, with the CPU freed.

Mean gaps across seeds (seed-0 gap / seed-1 gap): ea −0.415
(−0.366 / −0.464), eb −0.405 (−0.363 / −0.446), ec −0.324
(−0.277 / −0.370), ed −0.405 (−0.381 / −0.429). Perblock for
reference: −0.422 (−0.398 / −0.445). ea's mean gap is 0.007
behind perblock's and its mean val (8.272) is 0.007 behind
perblock's (8.265) — pure noise, not a new best.

## ea-headread-perblock-keytap — perblock + the TTT key tap

- **Val 8.281, −0.366 vs c1. Test 8.234 (−0.331).** Params c1 +
  22,528 (490,474 — perblock's five projections plus the
  keytap's k_proj_lat, 2,048). No new code — an existing flag
  combination.
- **Confirmed at seed 1: val 8.262 vs the seed-1 control 8.726
  (−0.464), test 8.244 vs 8.682.** Mean gap −0.415. Seed 1
  actually beats perblock's seed 1 (8.262 vs 8.281); seed 0
  loses to it (8.281 vs 8.249). The two seeds disagree on the
  sign, and the mean is a tie.
- Diagnostics: readout norm 0.467 (seed 0) / 0.436 (seed 1) —
  nearly HALF perblock's 0.824 / 0.783 — yet the val nearly
  ties perblock. The keytap diverts something from the readout
  (gradient, capacity, or both) and the LM does not care: the
  readout engages half as hard and buys the same. Lattice-zero
  costs 7.58 (15.86 vs 8.28); MLP tap costs 0.82; TTT tap ~0;
  ctrl tap 0.06; stack ablation 0.15. TTT recon 0.257 / 0.337.
- **What it means:** the keytap dilutes the shared readout
  (batch 12) and does the same, mildly, to perblock on seed 0
  — but seed 1 erases the difference. Combined with the
  halved readout norm, the read is that the keytap and the
  readout are two ways of spending the same budget: the TTT
  keys get the lattice, the head gets less of it, the total
  stays the same. Not a win, not a loss — a tie that spends
  its win differently.

## eb-headread-perblock-ctrl — perblock + upstream lattices into the stack controller

- **Val 8.284, −0.363 vs c1. Test 8.217 (−0.348).** Params c1 +
  20,480 (488,426 — the head perblock projections only; the
  ctrl feed is the mean of the upstream lattices' z, no new
  params).
- **Confirmed at seed 1: val 8.280 vs 8.726 (−0.446), test
  8.273 vs 8.682.** Mean gap −0.405.
- Diagnostics: readout norm 0.834 / 0.793 — perblock's numbers
  (0.824 / 0.783). Lattice-zero costs 8.00 (16.28 vs 8.28);
  MLP tap 0.95; TTT tap ~0; ctrl tap 0.08 (8.36 vs 8.28) —
  the ctrl ablation zeroes the block's own z AND the feed
  (the feed joins z before the tap), so 0.08 is the combined
  cost of the controller's whole lattice input, feed included.
  Stack ablation 0.18. TTT recon 0.371 / 0.322.
- **What it means:** the controller already has what it needs
  from its own block's lattice; showing it the upstream
  lattices buys nothing. The readout's value does not flow
  through the controller — the head takes it all. The
  controller feed is decoration, like the gate and the scale
  before it.

## ec-headread-perblock-midread — perblock + a second readout at an intermediate depth

- **Val 8.370, −0.277 vs c1. Test 8.305 (−0.260).** Params c1 +
  36,864 (504,810 — head perblock plus four zero-init
  projections over recall x2, TTT, stack0, added to the
  residual stream before the second stack block).
- **Confirmed at seed 1: val 8.356 vs 8.726 (−0.370), test
  8.274 vs 8.682.** Mean gap −0.324 — the worst of the four,
  and the only one clearly behind perblock on both seeds
  (−0.121 seed 0, −0.075 seed 1).
- Diagnostics: midread norm 0.845 / 0.730 — the mid readout
  engages hard, and lattice-zero costs **8.80** (17.17 vs
  8.37), the largest zero cost in the screen: the model leans
  on the readouts more than any other variant. MLP tap costs
  only 0.41 (8.78 vs 8.37); TTT tap ~0; ctrl tap 0.07;
  stack ablation 0.08. TTT recon 0.257 / 0.274.
- **What it means:** a second readout at mid-depth is not a
  second helping — it is a tax. The model leans on it (big
  norm, big zero cost) and gets worse for it. Same dissociation
  as batch 14's norm variant: the readout that engages hardest
  is not the one that scores best. The head wants one read,
  at the head; an earlier read competes with the stack's own
  work instead of adding to it.

## ed-headread-perblock-latfeed — perblock + the mid readout fed back into the lattice

- **Val 8.266, −0.381 vs c1. Test 8.246 (−0.319).** Params c1 +
  36,864 (504,810 — same projections as ec, fed into stack
  block 1's lattice input instead of the residual stream).
- **Confirmed at seed 1: val 8.297 vs 8.726 (−0.429), test
  8.205 vs 8.682.** Mean gap −0.405. Closest to perblock on
  seed 0 (−0.017), behind it on seed 1 (+0.016) — a tie that
  flips sign across seeds, like ea.
- Diagnostics: midread norm 0.942 / 0.934 — the largest
  midread norm in the batch, and the lattice-zero cost is
  8.08 (16.35 vs 8.27). MLP tap 0.74; TTT tap ~0; ctrl tap
  0.05; stack ablation 0.15. TTT recon 0.266 / 0.316.
- **What it means:** feeding the readout back into the lattice
  recurrence engages the hardest of any batch-15 mechanism
  (norm 0.94) and still buys nothing over the plain head
  read. The lattice does not want a summary of itself handed
  back to it — it already is the summary. Recurrent readout
  is closed as a direction at this scale.

## What it implies

The readout ladder is now plain 8.403 → all-shared 8.376 →
all-perblock 8.249, and batches 14–15 show the top rung is
flat in every direction tried: form refinements tie or lose
(scale, concat, stackonly, norm), and placements tie or lose
(keytap, controller, mid-depth, lattice feedback). Eight
follow-ups, zero improvement over perblock. The perblock
head readout looks like the final form of this mechanism at
screen scale: a linear per-lattice read, at the head, and
nowhere else. What has NOT been tried yet on this axis: the
readout at GPU scale (d=128, 1500 steps — the screen gap may
widen or vanish there, and the standing rule says only scale
things that are EXTREMELY promising, so this needs a call,
not an automatic launch). The screen itself has now covered
every placement the architecture offers the readout; the next
live question is not where the readout goes but whether the
0.422 gap survives scale — or whether a new axis is needed.

## Smoke check — param counts, all exact

- ea 490,474 (expected 490,474), 30-step val 14.416,
  readout norm 0.419, zero 17.14.
- eb 488,426 (expected 488,426 — same count as perblock, so
  the val check matters: 14.278 vs perblock's 14.287,
  distinct), readout norm 0.783, zero 17.16.
- ec 504,810 (expected 504,810), 30-step val 14.766,
  readout norm 0.710, midread norm 0.672, zero 17.17.
- ed 504,810 (expected 504,810 — same count as ec, so the val
  check matters: 14.440 vs ec's 14.766, distinct), readout
  norm 0.786, midread norm 0.452, zero 17.16.
- Wiring verified before the batch by direct logit-diff
  checks (random midread weights: ec vs perblock 0.46, ed vs
  perblock 0.077, ec vs ed 0.46 max logit — genuinely
  different paths). Note for the record: uniform-weight fills
  make ec and ed look identical (the read is constant across
  features and LayerNorm removes it exactly) — random weights
  separate them.

## Totals

Batches 1–15: **49 candidates, sixteen sub-control results, all
in the readout family** (plain headread ×2 seeds, headread-all
×2, headread-gate, headread+keytap, headread-ownwide seed 0
only, headread-mlp seed 0 only, headread-perblock ×2,
perblock-stackonly ×2, perblock-scale ×2, perblock-norm ×2,
perblock-concat ×2, perblock-keytap ×2, perblock-ctrl ×2,
perblock-midread ×2, perblock-latfeed ×2). Best screen number:
**headread-perblock 8.249** (two-seed mean 8.265, mean gap
0.422; keytap's mean gap 0.415 is a rounding-level tie, not a
new best). Nothing has met the >0.5 bar; perblock remains the
closest yet, and the closest any follow-up has come to beating
it is a tie. The kill list now covers every TTT inner-loop
variation, every surround-the-lattice variant, the lattice
recurrence itself, the stack action set, three mixing families,
a different objective, more test-time compute, a different
memory, the full xLSTM[7:1], a learned reset gate, a product-unit
candidate, all four Latent Lattice conditioning forms (FiLM,
input injection, affine rule — dead; depth-wise readout —
alive), the readout-only lattice at two widths, four perblock
refinements (stack-only, per-lattice scalars, per-lattice
LayerNorm, concatenation — the last of which is the same
mechanism as perblock), and now four perblock placements
(keytap, controller feed, mid-depth readout, lattice feedback).

## Files

- Batch: `scripts/cpu-screen/batch15.txt`
- Results: `results/cpu-screen-ea-headread-perblock-keytap.json`,
  `results/cpu-screen-ea-headread-perblock-keytap-seed1.json`,
  `results/cpu-screen-eb-headread-perblock-ctrl.json`,
  `results/cpu-screen-eb-headread-perblock-ctrl-seed1.json`,
  `results/cpu-screen-ec-headread-perblock-midread.json`,
  `results/cpu-screen-ec-headread-perblock-midread-seed1.json`,
  `results/cpu-screen-ed-headread-perblock-latfeed.json`,
  `results/cpu-screen-ed-headread-perblock-latfeed-seed1.json`
- Smoke results: `results/cpu-screen-smoke-ea-headread-perblock-keytap.json`,
  `results/cpu-screen-smoke-eb-headread-perblock-ctrl.json`,
  `results/cpu-screen-smoke-ec-headread-perblock-midread.json`,
  `results/cpu-screen-smoke-ed-headread-perblock-latfeed.json`
- Scripts: `scripts/cpu-screen/smoke15.sh`,
  `scripts/cpu-screen/seed1-15.sh`
- Log: `logs/cpu-screen-batch15.log` (batch done
  2026-11-27T14:58:24Z), `logs/cpu-screen-smoke15.log`,
  `logs/cpu-screen-ea-eb-ec-ed-seed1.log` (all four seed-1
  runs; first attempt killed by a VM restart ~15:01Z,
  relaunched 15:02:36Z, done 2026-11-27T15:08:29Z)
- Code: `prototypes/torch_lab/comp85.py`
  (`lattice_headread_perblock_ctrl` /
  `lattice_headread_perblock_midread` /
  `lattice_headread_perblock_latfeed`, mid-readout projections,
  ctrl/lattice feeds in `charlm_hidden`, perblock head branch
  extended to the new flags),
  `prototypes/torch_lab/lattice.py` (`ctrl_feed` /
  `lattice_feed` on LatticeBlock),
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-headread-perblock-ctrl` /
  `--lattice-headread-perblock-midread` /
  `--lattice-headread-perblock-latfeed` + result fields,
  including the new `midread_norm`; flags passed into
  run_charlm85() AND into the Comp85Model construction inside
  it; ea is the existing `--lattice-headread-perblock` +
  `--lattice-keytap` combination, no new code),
  `scripts/leak-check.py` (all three new flags, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
