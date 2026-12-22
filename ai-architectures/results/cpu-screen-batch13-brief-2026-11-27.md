# CPU Screen — Batch 13 Brief (2026-11-27)

**Result: a new best screen number — cd-headread-perblock, val 8.249
vs 8.647 control (seed 0), confirmed at seed 1 (8.281 vs 8.726).
Mean gap 0.422 across seeds — the biggest two-seed gap in the
screen, but still below the >0.5 bar for a GPU proof test. The
other three: the readout-only lattices are dead or noise, the MLP
readout beats the control on seed 0 but does not confirm.**

Batch 13 pushes on batch 12's one live direction: the depth-wise
readout (headread-all, the best screen number yet at 8.376, mean
gap 0.275). Four genuinely different readout mechanisms: a
readout-only lattice (its own recurrence, not shared with the
blocks), the same at dim 128, headread-all through a small MLP,
and headread-all with a separate projection per lattice. All on
the comp101 base (--lattice --causal-ttt).

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **ca-headread-own (own lattice, dim 64)** | **8.566** | 8.478 | 492,650 | **−0.081** | 8.937 | ttt+headread-own | **DEAD, within noise** |
| **cb-headread-ownwide (own lattice, dim 128)** | **8.530** | 8.419 | 533,738 | **−0.117** | 8.910 | ttt+headread-ownwide | **BEATS, below bar, NOT confirmed (seed 1 −0.027)** |
| **cc-headread-mlp (all lattices, MLP readout)** | **8.522** | 8.436 | 484,458 | **−0.125** | 8.937 | ttt+headread-mlp | **BEATS, below bar, NOT confirmed (seed 1 −0.021)** |
| **cd-headread-perblock (all lattices, per-lattice proj.)** | **8.249** | 8.243 | 488,426 | **−0.398** | 8.450 | ttt+headread-perblock | **BEATS, NEW BEST, confirmed seed 1 −0.445, below bar** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing meets the bar. Leak gate PASS (0.000e+00) for all four
before the batch ran. Batch ran 10:38–11:18Z (a VM restart killed
the first attempt ~10:49Z, 1 min into cb — ca was already done,
the batch script is skip-safe, relaunched 10:49:37Z, nothing
lost), all OK, 200 steps each, no NaN. Single-threaded launch
(OMP/MKL/TORCH_NUM_THREADS=1). Seed-1 runs done 11:53:15Z.

## cd-headread-perblock — separate projection per lattice (the new best)

- **Val 8.249, −0.398 vs c1. Test 8.243 (−0.322).** Params c1 +
  20,480 (488,426 — five zero-init 64→d projections, one per
  lattice, summed at the head).
- **The best screen number yet by a clear margin**, beating
  headread-all (8.376) by 0.127 on seed 0 — and the gap holds on
  seed 1: **val 8.281 vs the seed-1 control 8.726 (−0.445),
  test 8.220 vs 8.682.** Mean across seeds: perblock 8.265 vs
  control 8.687, **mean gap 0.422** — the biggest two-seed gap in
  the screen (headread-all: 0.275; plain headread: 0.203). Still
  below the 0.5 bar, but the closest any candidate has come.
- **The readout is now the load-bearing path.** Diagnostics at
  eval: readout norm 0.824 (seed 0) / 0.783 (seed 1), the largest
  readout norm in any batch. Lattice-zero ablation (honest —
  the readout is zeroed too) costs **7.78 ppl** (16.03 vs 8.25),
  the largest zero cost yet (headread-all: 7.23). The MLP tap
  now costs only 0.85 (9.10 vs 8.25) — down from 1.50 for
  headread-all and 3.90 for the plain headread: as the readout
  gets better, the MLP tap matters less. The TTT tap costs
  nothing (8.25 vs 8.25) — see the note below. Stack ablation
  costs 0.20. TTT recon 0.353, the best recon in the batch.
- **What it means:** the shared projection was the bottleneck.
  Forcing five unlike lattices (recall, TTT, stack) through one
  mapping capped the readout; letting each lattice learn its own
  readout scale and direction buys another ~0.13 over the shared
  version. The readout family is now a ladder: plain 8.403 →
  all-shared 8.376 → all-perblock 8.249. Each step that gives the
  head a richer read of the lattices helps, and the per-lattice
  form is the best read yet.

## ca-headread-own — readout-only lattice, dim 64

- **Val 8.566, −0.081 vs c1 — inside noise.** Test 8.478
  (−0.087). Params c1 + 24,704 (492,650 — includes the own
  stream's unused w_m, +4,096 dead params: LatticeStream always
  builds it).
- **The readout engages (norm 0.345) and buys nothing.**
  Lattice-zero costs 5.21 (13.78 vs 8.57); MLP tap costs 4.72;
  the TTT tap costs nothing (8.57 vs 8.57). TTT recon 0.521.
- **What it means:** a summary the blocks never saw is not
  what the head wants. The head wants a read of the lattices
  that are doing the block work — the shared lattices carry
  information the decoupled one does not, even though the
  decoupled one reads the stack output directly. Decoupling the
  readout from the taps kills the win.

## cb-headread-ownwide — readout-only lattice, dim 128

- **Val 8.530, −0.117 vs c1. Test 8.419 (−0.146).** Params c1 +
  65,792 (533,738 — the most expensive candidate in the screen).
- **Beats the control on seed 0 but does NOT confirm: seed 1
  val 8.699 vs the seed-1 control 8.726 (−0.027), test 8.578
  vs 8.682.** Mean gap across seeds: −0.072 — inside noise.
  Diagnostics: readout norm 0.486, lattice-zero costs 5.28,
  MLP tap 4.62, TTT tap ~0. TTT recon 0.507.
- **What it means:** width does not save the decoupled readout.
  The dim-128 own lattice is no better than the dim-64 one
  (8.530 vs 8.566, inside noise), and neither confirms. The
  readout-only lattice is closed as a direction at both widths.

## cc-headread-mlp — headread-all through a small MLP

- **Val 8.522, −0.125 vs c1. Test 8.436 (−0.129).** Params c1 +
  16,512 (484,458 — 64→128 tanh →d, last layer zero-init).
- **Beats the control on seed 0 but does NOT confirm: seed 1
  val 8.705 vs the seed-1 control 8.726 (−0.021), test 8.544
  vs 8.682.** Mean gap across seeds: −0.073 — inside noise.
  Diagnostics: readout norm 0.679 (the largest of the three
  non-perblock variants — the MLP readout engages hard),
  lattice-zero costs 6.20, MLP tap 2.93, TTT tap ~0. TTT recon
  0.436.
- **What it means:** a nonlinear readout transform buys nothing
  over the linear one (8.522 vs 8.376 for the shared-linear
  headread-all — worse, in fact). The readout wants a linear
  per-lattice map, not a shared nonlinearity. The gate (batch
  12) was decoration; the MLP is also decoration — the plain
  linear form is the right one, just per-lattice instead of
  shared.

## A note on the TTT tap in this batch

In all four batch-13 variants, zeroing the TTT tap costs ~0.00
ppl (ca 8.57 vs 8.57, cb 8.53 vs 8.53, cc 8.52 vs 8.52, cd 8.25
vs 8.25) — the TTT query tap, which cost ~0.3-0.5 in earlier
batches, has stopped mattering once a readout sits at the head.
The head read appears to subsume whatever the TTT query tap was
contributing. The MLP tap still matters (0.85-4.72), the stack
controller tap still matters (0.06-0.20 on the ctrl ablation),
but the TTT tap is now dead weight on every readout variant.
Not a candidate on its own — just a read on where the lattice's
value now flows: head first, MLP second, TTT not at all.

## What it implies

The readout ladder is now plain 8.403 → all-shared 8.376 →
all-perblock 8.249, with the perblock form confirmed on two
seeds (mean gap 0.422). The mechanism story has sharpened: the
head wants a direct, linear, per-lattice read of the block
lattices — not a shared mapping, not a nonlinear one, not a
gated one, and not a decoupled summary. What has NOT been tried
yet on this axis: per-lattice projections WITH the plain
last-stack readout only (does perblock need all five lattices,
or is one per-lattice projection on the last stack block
enough?); a perblock readout at GPU scale (d=128, 1500 steps —
the screen gap may widen or vanish there, and the standing rule
says only scale things that are EXTREMELY promising, so this
needs a call, not an automatic launch); combining perblock with
the keytap (the keytap diluted the shared readout in batch 12,
so this is a long shot).

## Smoke bug — silent wiring miss, caught by the param count

The first smoke round ran all four candidates as the plain
control: the new flags were threaded through main() into
run_charlm85() but NOT into the Comp85Model construction inside
run_charlm85(), so the trained model never got the mechanism
(params 467,946, ca and cb val identical to all digits). The
flags and the result JSON both said True while the model never
had the code. Fixed before relaunching the smokes; the re-run
smokes show distinct param counts (492,650 / 533,738 /
484,458 / 488,426) and distinct vals. Lesson, recorded in
batch13.txt: a smoke must check the param count against the
expected count, not just finite loss — a flag can read True
while the mechanism is absent.

## Totals

Batches 1–13: **41 candidates, eight sub-control results, all in
the readout family** (plain headread ×2 seeds, headread-all ×2,
headread-gate, headread+keytap, headread-ownwide seed 0 only,
headread-mlp seed 0 only, headread-perblock ×2 seeds). Best
screen number: **headread-perblock 8.249** (two-seed mean 8.265,
mean gap 0.422). Nothing has met the >0.5 bar; perblock is the
closest yet. The kill list now covers every TTT inner-loop
variation, every surround-the-lattice variant, the lattice
recurrence itself, the stack action set, three mixing families,
a different objective, more test-time compute, a different
memory, the full xLSTM[7:1], a learned reset gate, a product-unit
candidate, all four Latent Lattice conditioning forms (FiLM,
input injection, affine rule — dead; depth-wise readout —
alive), and the readout-only lattice at two widths.

## Files

- Batch: `scripts/cpu-screen/batch13.txt`
- Results: `results/cpu-screen-ca-headread-own.json`,
  `results/cpu-screen-cb-headread-ownwide.json`,
  `results/cpu-screen-cb-headread-ownwide-seed1.json`,
  `results/cpu-screen-cc-headread-mlp.json`,
  `results/cpu-screen-cc-headread-mlp-seed1.json`,
  `results/cpu-screen-cd-headread-perblock.json`,
  `results/cpu-screen-cd-headread-perblock-seed1.json`
- Smoke results: `results/cpu-screen-smoke-ca-headread-own.json`,
  `results/cpu-screen-smoke-cb-headread-ownwide.json`,
  `results/cpu-screen-smoke-cc-headread-mlp.json`,
  `results/cpu-screen-smoke-cd-headread-perblock.json`
  (first-round smokes, run as the plain control by the wiring
  bug, were deleted; the files above are the fixed re-runs)
- Scripts: `scripts/cpu-screen/smoke13.sh`,
  `scripts/cpu-screen/seed1-13.sh`
- Log: `logs/cpu-screen-batch13.log` (batch done
  2026-11-27T11:18:11Z; first attempt killed by a VM restart
  ~10:49Z, relaunched 10:49:37Z, ca skipped on relaunch),
  `logs/cpu-screen-smoke13.log`,
  `logs/cpu-screen-cd-headread-perblock-seed1.log` (all three
  seed-1 runs; done 2026-11-27T11:53:15Z)
- Code: `prototypes/torch_lab/comp85.py`
  (`lattice_headread_own` / `lattice_headread_ownwide` /
  `lattice_headread_mlp` / `lattice_headread_perblock`, own
  `head_lattice` stream, MLP + perblock projections, shared
  readout block in `charlm_hidden`),
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-headread-own` / `--lattice-headread-ownwide` /
  `--lattice-headread-mlp` / `--lattice-headread-perblock` +
  result fields; note the wiring fix: the flags are now passed
  into the Comp85Model construction inside run_charlm85()),
  `scripts/leak-check.py` (all four flags, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
