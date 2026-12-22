# CPU Screen — Batch 12 Brief (2026-11-27)

**Result: the readout direction holds — three of four variants beat
the control, and headread-all is the best screen number yet (val
8.376 vs 8.647). Still below the >0.5 bar for a GPU proof test.
The TTT-block-only readout is dead (within noise).**

Batch 12 pushes on batch 11's one live direction: the depth-wise
readout (ab-headread, the first mechanism ever to beat the control
— val 8.403 seed 0, 8.564 seed 1, mean gap 0.203). Four variants:
read all five lattices at the head, combine the readout with the
keytap, gate the readout, read the TTT block's lattice instead of
the last stack block's. All on the comp101 base (--lattice
--causal-ttt).

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **ba-headread-all (all 5 lattices)** | **8.376** | 8.304 | 472,042 | **−0.271** | 8.657 | ttt+headread-all | **BEATS control, best yet, below bar** |
| **bb-headread-keytap (readout + keytap)** | **8.480** | 8.453 | 474,090 | **−0.167** | 8.790 | ttt+headread+keytap | **BEATS control, below bar** |
| **bc-headread-gate (gated readout)** | **8.443** | 8.384 | 472,107 | **−0.204** | 8.795 | ttt+headread-gate | **BEATS control, below bar** |
| **bd-headread-ttt (TTT lattice only)** | **8.626** | 8.522 | 472,042 | **−0.021** | 9.012 | ttt+headread-ttt | **DEAD, within noise** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing meets the bar. Leak gate PASS (0.000e+00) for all four
before the batch ran. Batch ran clean, 09:09:39–09:45:49Z (relaunched
after a VM restart killed the first attempt ~7 min in; the batch
script is skip-safe, nothing was lost), all OK, 200 steps each, no
NaN. Single-threaded launch (OMP/MKL/TORCH_NUM_THREADS=1).

## ba-headread-all — read all five lattices at the head

- **Val 8.376, −0.271 vs c1. Test 8.304 (−0.261).** Params c1 +
  4,096 (472,042 — ONE shared zero-init projection, summed over
  the five blocks' lattices, so it costs the same as the plain
  headread).
- **The best screen number yet**, beating the plain headread
  (8.403) by 0.027 — inside noise, so "all" is not proven better
  than "last-stack"; but the direction holds and the extra
  lattices do not hurt.
- **The readout engages and the lattice+readout is now the
  load-bearing path.** Diagnostics at eval: readout norm 0.613,
  gate 0.518. Lattice-zero ablation (now honest — the readout is
  zeroed too, see the fix note below) costs **7.23 ppl** (15.61
  vs 8.38), against 5.61 for the GRU lattice in c1. The MLP tap
  costs 1.50 (9.88 vs 8.38); the stack ablation costs 0.28.
  TTT recon 0.459.
- **Seed-1 re-run: val 8.448 vs the seed-1 control 8.726 (−0.278),
  test 8.418 vs 8.682.** Mean across seeds: headread-all 8.412 vs
  control 8.687, mean gap 0.275 — the best two-seed mean in the
  screen (plain headread: 8.484, gap 0.203). The "all" variant
  holds on both seeds.

## bb-headread-keytap — readout + lattice-shaped fast-weight write

- **Val 8.480, −0.167 vs c1. Test 8.453 (−0.112).** Params c1 +
  6,144 (474,090).
- **Beats the control but is worse than the plain headread
  (8.403).** The keytap does not stack with the readout — it
  dilutes it slightly (gap 0.077, inside noise, but no
  improvement in either seed direction). Diagnostics: mixed
  b11 norm 0.258 (keytap norm from the TTT block averaged with
  the headread norm from the last stack block — read as "both
  taps alive" only), lattice-zero costs 5.94, MLP tap 4.11.
  TTT recon 0.399.
- **What it means:** the combination is not additive. The
  readout is the win; the keytap adds nothing on top of it.

## bc-headread-gate — gated readout

- **Val 8.443, −0.204 vs c1. Test 8.384 (−0.181).** Params c1 +
  4,161 (472,107 — gate linear d→1, bias init +2.0 so the gate
  starts near 1).
- **Beats the control, essentially ties the plain headread
  (8.403 vs 8.443, gap 0.040 — noise).** The gate buys nothing
  over the plain additive readout. Diagnostics: readout norm
  0.304, gate 0.444, lattice-zero costs 4.99, MLP tap 4.20.
  TTT recon 0.644.
- **What it means:** a learned per-position gate on the readout
  is decoration. The plain sum is the right form.

## bd-headread-ttt — TTT block's lattice only

- **Val 8.626, −0.021 vs c1 — inside noise.** Test 8.522
  (−0.043). Params c1 + 4,096 (472,042).
- **The readout engages (norm 0.331) and buys nothing.**
  Lattice-zero costs 5.41, MLP tap 4.82. TTT recon 0.401, the
  best recon in the batch — another recon/LM dissociation.
- **What it means:** the STACK lattices are the ones that matter
  at the head, not the TTT block's. Reading the recall-side
  lattice alone does nothing; the win comes from the stack-side
  lattices (the plain headread reads the last stack block; the
  all-variant reads all five, stack included).

## What it implies

The readout family now has five sub-control results across two
batches and two seeds (plain headread −0.244/−0.162, headread-all
−0.271, headread-gate −0.204, headread+keytap −0.167) against a
noise floor of ±0.08. The effect is real but small (~0.2-0.27),
and no variant gets near the 0.5 bar. The readout is a genuine
improvement to comp101, not a GPU-proof-test candidate on its own.
What has NOT been tried yet on this axis: a readout with its OWN
recurrence (a lattice that exists only to be read at the head, not
shared with the blocks); a wider readout (dim 128 lattice for the
head only); the readout at GPU scale (d=128, 1500 steps — the
screen gap may widen or vanish there, and the standing rule says
only scale things that are EXTREMELY promising, so this needs a
call, not an automatic launch).

## Fix note — ablation honesty

Batch 11's readout did not respect the lattice "all" ablation
(its zero number measured the taps only). Fixed in batch 12: the
readout is skipped when the lattice is ablated. The fix touches
diagnostic evals only — the main val/test path is unchanged, so
batch-11 val/test numbers stay comparable, but batch-11 zero
numbers (ab-headread 12.42) are NOT comparable to batch-12 zero
numbers (ba 15.61): the batch-12 numbers are the honest ones.

## Totals

Batches 1–12: **37 candidates, five sub-control results, all in
the readout family** (plain headread ×2 seeds, headread-all,
headread-gate, headread+keytap). Best screen number: headread-all
8.376. Nothing has met the >0.5 bar. The kill list now covers
every TTT inner-loop variation, every surround-the-lattice
variant, the lattice recurrence itself, the stack action set,
three mixing families, a different objective, more test-time
compute, a different memory, the full xLSTM[7:1], a learned reset
gate, a product-unit candidate, and all four Latent Lattice
conditioning forms (FiLM, input injection, affine rule — dead;
depth-wise readout — alive, and the only live direction).

## Files

- Batch: `scripts/cpu-screen/batch12.txt`
- Results: `results/cpu-screen-ba-headread-all.json`,
  `results/cpu-screen-ba-headread-all-seed1.json`,
  `results/cpu-screen-bb-headread-keytap.json`,
  `results/cpu-screen-bc-headread-gate.json`,
  `results/cpu-screen-bd-headread-ttt.json`
- Smoke results: `results/cpu-screen-smoke-ba-headread-all.json`,
  `results/cpu-screen-smoke-bb-headread-keytap.json`,
  `results/cpu-screen-smoke-bc-headread-gate.json`,
  `results/cpu-screen-smoke-bd-headread-ttt.json`
- Log: `logs/cpu-screen-batch12.log` (batch done
  2026-11-27T09:45:49Z; first attempt killed by a VM restart
  ~09:09Z, relaunched 09:09:39Z), `logs/cpu-screen-smoke12.log`,
  `logs/cpu-screen-ba-headread-all-seed1.log`
- Code: `prototypes/torch_lab/comp85.py`
  (`lattice_headread_all` / `lattice_headread_gate` /
  `lattice_headread_ttt`, shared `head_read` projection,
  `head_gate`, ablation-respecting readout in `charlm_hidden`),
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-headread-all` / `--lattice-headread-gate` /
  `--lattice-headread-ttt` + result fields),
  `scripts/leak-check.py` (all three flags, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
