# CPU Screen — Batch 11 Brief (2026-11-27)

**Result: the first candidate EVER to beat the control — ab-headread,
val 8.403 vs 8.647 (seed 0), confirmed at seed 1 (8.564 vs 8.726).
Mean gap 0.203 across seeds. Below the >0.5 bar for a GPU proof
test, but the first live direction in 33 candidates. The other three
are dead.**

Batch 11 was the first batch to change WHERE the lattice's
information flows instead of the recurrence rule, the mixer, the TTT
inner loop, or the stack. Batches 1-10 killed every TTT inner-loop
variation, every lattice recurrence rule (GRU works; LRU, minGRU,
LLLM-affine, LSTM all fail), the stack action set, three mixing
families, a different objective, more test-time compute, a different
memory, the full xLSTM[7:1], a learned reset gate, and a product-unit
candidate. The one axis never varied was the taps: they had always
been the same three additive ones (TTT query, MLP input, stack
controller). Batch 11 changes the taps, not the rule. All on the
comp101 base (--lattice --causal-ttt). Three of the four are the
Latent Lattice paper's own conditioning forms (FiLM, input injection,
depth-wise readout), explicitly noted as untested in the batch 9
brief.

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **aa-film (FiLM MLP tap)** | **8.732** | 8.614 | 488,426 | **+0.085** | 9.413 | ttt+film | **DEAD, just above noise** |
| **ab-headread (lattice → head)** | **8.403** | 8.340 | 472,042 | **−0.244** | 8.835 | ttt+headread | **BEATS control, below bar** |
| **ac-keytap (lattice → TTT keys)** | **8.617** | 8.573 | 469,994 | **−0.030** | 8.964 | ttt+keytap | **DEAD, within noise** |
| **ad-inj (lattice → block input)** | **8.803** | 8.652 | 488,426 | **+0.156** | 9.340 | ttt+inj | **DEAD, above noise** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing meets the bar. Leak gate PASS (0.000e+00) for all four
before the batch ran. Batch ran clean, 07:37:47–08:12:02Z, all OK,
200 steps each, no NaN. Single-threaded launch
(OMP/MKL/TORCH_NUM_THREADS=1) — see the run note below.

## ab-headread — the depth-wise readout (the live one)

- **Val 8.403, −0.244 vs c1. Test 8.340 (−0.225).** Params c1 +
  4,096 (472,042) — one zero-init 64→d projection from the last
  stack block's lattice state, added to the head input.
- **The win holds at seed 1: val 8.564 vs the seed-1 control
  8.726 (−0.162), test 8.470 vs 8.682.** Mean across seeds:
  headread 8.484 vs control 8.687, mean gap 0.203. Two seeds, same
  direction, both ~2-3x the noise floor. It is a real signal, not a
  lucky init — and it is the first time in 33 candidates that
  anything has beaten the control at all.
- **The readout engages and the lattice still does its work
  through the MLP tap.** Diagnostics at eval (seed 0): readout
  norm 0.355, gate 0.432. Lattice-zero ablation costs 4.02 ppl
  (12.42 vs 8.40); the MLP tap costs 3.90 (12.30 vs 8.40); the
  stack ablation costs only 0.43 (8.84 vs 8.40). TTT recon 0.461,
  much better than c1's 0.824 — though recon/LM dissociation has
  been seen before (batch 5, batch 10), so recon is not the story
  here.
- **Caveat (honest):** the batch-11 readout did NOT respect the
  lattice "all" ablation — the zero number above (12.42) measures
  the taps only, because the readout stayed live during that eval.
  The readout's own contribution was unmeasured. Fixed in batch
  12 (the readout is skipped when the lattice is ablated). The fix
  touches diagnostic evals only; the main val/test numbers are
  unaffected and stay comparable.
- **What it means:** giving the head a direct read of the
  lattice — a persistent, content-adaptive summary the MLP taps
  can only see through the block — buys ~0.2 ppl. The lattice
  carries information the head wants that the block MLPs are not
  passing through. The obvious next questions (batch 12): read
  ALL the lattices at the head, gate the readout, read the TTT
  block's lattice instead, combine with the keytap.

## aa-film — FiLM conditioning of the MLP input

- **Val 8.732, +0.085 vs c1 — just above noise, worse.** Test
  8.614 (+0.049). Params c1 + 4.4% (488,426 — gamma+beta replace
  w_m per block).
- **The FiLM tap engages hard and buys nothing.** Diagnostics at
  eval: gamma abs mean 1.073, beta norm 0.583, gate 0.566.
  Lattice-zero costs 4.70 ppl (13.44 vs 8.73) — the lattice
  carries. The multiplicative tap is alive, the model uses it,
  and the number is worse. TTT recon 0.675 (better than c1).
- **What it means:** the conditioning FORM is not the lever. A
  multiplicative scale+shift on the MLP input does not beat the
  plain additive tap. The Latent Lattice paper's FiLM form is
  closed as a tap change at this scale.

## ac-keytap — lattice conditions the TTT fast-weight keys

- **Val 8.617, −0.030 vs c1 — inside noise.** Test 8.573
  (+0.008). Params c1 + 2,048 (469,994).
- **The key tap engages and buys nothing.** Diagnostics at eval:
  keytap norm 0.111, gate 0.563. Lattice-zero costs 5.33
  (13.95 vs 8.62); MLP tap costs 4.80 (13.42 vs 8.62). TTT
  recon 0.824, identical to c1.
- **What it means:** shaping what the fast weight stores (keys)
  on top of shaping what the query reads adds nothing. The write
  side is not the lever; the read side was already conditioned
  and that was enough.

## ad-inj — lattice injected into the block input

- **Val 8.803, +0.156 vs c1 — above noise, worse.** Test 8.652
  (+0.087). Params c1 + 4.4% (488,426).
- **The injection engages and hurts.** Diagnostics at eval: inj
  norm 0.536, gate 0.562. Lattice-zero costs 5.88 (14.68 vs
  8.80). TTT recon 0.379, the best recon in the batch — another
  recon/LM dissociation (best recon, worst LM in the batch).
- **What it means:** putting the lattice into the mixer input —
  so it shapes what the mixer reads/writes — is worse than
  leaving the mixer alone and conditioning only the MLP after it.
  The LLLM paper's input injection is closed as a tap change at
  this scale.

## What it implies

Three of the paper's four conditioning forms are now closed as tap
changes (FiLM, input injection, and the affine update rule from
batch 9). The fourth — the depth-wise readout — is the only one
that moves the number in the right direction, and it does so on
both seeds. The mechanism story is now: the lattice is most useful
as a direct input to the head, not as a conditioner of the blocks.
That inverts the previous picture (the lattice conditioned the
blocks and the head read the blocks). Batch 12 pushes on the
readout: all five lattices, a gated readout, the TTT block's
lattice, and the headread+keytap combination.

## Run note — thread thrashing (worth keeping)

The first smoke attempt (default torch threads, 7 per process) took
30+ minutes for a 30-step run and was killed: three trainers
sharing 1.5 cores with 7 threads each thrashed. Single-threaded
(OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, TORCH_NUM_THREADS=1) the
same 30-step smoke took 194s, and full 200-step tests took ~7 min
each. On this VM, CPU-screen trainers must run single-threaded.
The batch was launched with those env vars via nohup + disown.

## Totals

Batches 1–11: **33 candidates, one sub-control result**
(ab-headread, mean gap 0.203 across seeds — real, below the 0.5
bar). The kill list now covers every TTT inner-loop variation,
every surround-the-lattice variant, the lattice recurrence itself
(GRU works; LRU, minGRU, LLLM-affine, LSTM all fail), the stack
action set, three mixing families, a different objective, more
test-time compute, a different memory, the full xLSTM[7:1], a
learned reset gate, a product-unit candidate, and three of the four
Latent Lattice conditioning forms (FiLM, input injection, affine
rule — dead; depth-wise readout — alive).

## Files

- Batch: `scripts/cpu-screen/batch11.txt`
- Results: `results/cpu-screen-aa-film.json`,
  `results/cpu-screen-ab-headread.json`,
  `results/cpu-screen-ab-headread-seed1.json`,
  `results/cpu-screen-ac-keytap.json`,
  `results/cpu-screen-ad-inj.json`
- Smoke results: `results/cpu-screen-smoke-aa-film.json`,
  `results/cpu-screen-smoke-ab-headread.json`,
  `results/cpu-screen-smoke-ac-keytap.json`,
  `results/cpu-screen-smoke-ad-inj.json`
- Log: `logs/cpu-screen-batch11.log` (batch done
  2026-11-27T08:12:02Z), `logs/cpu-screen-smoke11.log`,
  `logs/cpu-screen-ab-headread-seed1.log`
- Code: `prototypes/torch_lab/lattice.py` (`LatticeStream`
  `film` / `inj` branches, `LatticeBlock` film/inj forward +
  `last_z`), `prototypes/torch_lab/models.py`
  (`TTTFastWeightLayer.init_lattice(keytap)` + key tap),
  `prototypes/torch_lab/comp85.py` (`lattice_film` /
  `lattice_headread` / `lattice_keytap` / `lattice_inj`,
  `lattice_batch11_means`, head readout in `charlm_hidden`),
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-film` / `--lattice-headread` /
  `--lattice-keytap` / `--lattice-inj` + `lattice_b11_*`
  diagnostics), `scripts/leak-check.py` (all four flags,
  PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
- Follow-up: batch 12 (`scripts/cpu-screen/batch12.txt`) —
  headread-all, headread+keytap, headread-gate, headread-ttt —
  launched 2026-11-27 ~08:47Z after the seed-1 confirmation.
