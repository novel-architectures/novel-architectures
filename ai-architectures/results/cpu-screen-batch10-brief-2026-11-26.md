# CPU Screen — Batch 10 Brief (2026-11-26)

**Result: all three dead. 26 candidates across 10 batches, zero wins.**

Batch 10 tested three new lattice update rules, all with
STATE-DEPENDENT gating — the batch 9 lesson (LRU, minGRU and
the Latent Lattice affine rule all failed because their gates
never see the previous state; only the GRU, whose gate sees
[h; z], works). Each rule changes what the recurrence computes
while keeping state-dependent gating. All on the comp101 base
(--lattice --causal-ttt).

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **x-lstmlat (LSTM cell)** | **9.009** | 8.868 | 550,506 | **+0.362** | 9.614 | ttt+lstmlat | **DEAD, clearly worse** |
| **y-reset (learned reset gate)** | **8.704** | 8.587 | 509,226 | **+0.057** | 9.141 | ttt+reset | **DEAD, within noise** |
| **z-produnit (product-unit cand.)** | **8.806** | 8.703 | 509,226 | **+0.159** | 9.277 | ttt+produnit | **DEAD, just above noise** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by
>0.5. Nothing beats c1 at all. Nothing advances to a GPU proof
test. Leak gate PASS (0.000e+00 both cuts) for all three before
the batch ran. Batch ran clean, 17:52:00–18:21:15Z, all OK,
200 steps each, no NaN.

## x-lstmlat — the full LSTM cell as the lattice rule

- **Val 9.009, +0.362 worse than c1. Test 8.868 (+0.303).**
  Params c1 + 17.6% (550,506 vs 467,946) — four linears per
  lattice instead of the GRU's two. A loss with MORE params is
  a clear mechanism loss, not a capacity confound (capacity
  adds of this size have never moved the screen number by more
  than ~0.1, and here the extra capacity goes the wrong way).
- **The cell engages and carries less than the GRU.**
  Diagnostics at eval: forget gate 0.643 (remembers by
  default, per the bias-1.0 init), output gate 0.392, cell
  norm 9.28 (the cell carries substantial content), per-block
  forget gates [0.577, 0.654, 0.807, 0.585, 0.591]. But the
  lattice-zero ablation costs only **3.66 ppl** (12.67 vs full
  9.01), against **5.61** for the GRU lattice (14.26 vs 8.65).
  The MLP tap is the main carrier (12.51 vs 9.01, costs 3.50);
  the TTT tap is a no-op (9.009) and the ctrl tap costs 0.11
  — the same tap profile as the GRU, just weaker overall.
- **Another recon/LM dissociation.** TTT recon is BETTER than
  c1 (0.477 vs 0.824) while the LM is 0.36 worse. Recon is not
  the binding constraint.
- **What it means:** the full LSTM cell — the canonical gated
  recurrence, with a separate cell state and an output gate —
  is WORSE than the GRU as the lattice rule. The GRU's simpler
  form (single hidden state, no output gate, tanh candidate)
  is not a simplification that loses something; it is the
  right form for this lattice. The output gate and separate
  cell state actively hurt (or at least buy nothing). This
  closes the "maybe a richer recurrence" direction: the
  screen has now tested GRU (works), LRU, minGRU, LLLM-affine
  and LSTM (all fail). The GRU is the local optimum over
  every gated recurrence tried.

## y-reset — learned state-dependent reset gate on the GRU lattice

- **Val 8.704, +0.057 vs c1 — within noise, but worse.**
  Test 8.587 (+0.022). Params c1 + 8.8% (509,226).
- **The reset gate engages and the lattice carries MORE than
  the GRU — yet the LM is worse.** Diagnostics at eval: GRU
  gate 0.503, reset mean 0.333, reset frac 0.31 (31% of steps
  reset — up from 0.261 / 0.20 at the 30-step smoke, so the
  model learns to segment more as training proceeds). The
  lattice-zero ablation costs **6.02 ppl** (14.72 vs 8.70),
  MORE than the GRU's 5.61. The lattice carries the model
  more, yet the number is (slightly) worse. Stack ablation
  costs 0.44 (vs c1 0.31). TTT recon 0.773 (slightly better
  than c1).
- **What it means:** this is the most interesting result in
  the batch. "The lattice carries more" is NOT sufficient for
  a better LM. The reset segmentation changes WHAT the lattice
  carries, not just how much — and episodic reset is worse
  than the GRU's continuous blending at this scale. The
  segmentation does not help. The HM-RNN boundary-detection
  idea is closed as a lattice rule at this scale.

## z-produnit — product-unit candidate in the GRU lattice

- **Val 8.806, +0.159 vs c1 — just above noise, worse.**
  Test 8.703 (+0.138). Params c1 + 8.8% (509,226).
- **The product engages and buys nothing.** Diagnostics at
  eval: GRU gate 0.568, candidate norm 0.411, product-term
  mean 0.483 (unsaturated — neither ~0 nor ~1, so the
  multiplicative term is genuinely active). Lattice-zero
  costs 4.81 (13.61 vs 8.81). Stack ablation costs 0.47.
  TTT recon 0.884 (worse than c1).
- **What it means:** a multiplicative candidate — the
  product-unit idea from Li et al. (arXiv:2611.18066) — does
  not help. The candidate's form (tanh vs product) is not
  the lever. The GRU's single tanh candidate stands.

## What it implies

The GRU lattice has now beaten FOUR other recurrence rules
as the lattice update: LRU (constant decay), minGRU
(input-only gate, linear candidate), the Latent Lattice
affine rule (input-only gate, SiLU candidate, worst loss in
the screen), and now the full LSTM cell (state-dependent
gates, separate cell state, output gate). The LSTM kill is
the strongest evidence yet that the GRU's specific form is
the local optimum — a richer, canonical recurrence does
worse, not better.

The kill list now covers every TTT inner-loop variation,
every surround-the-lattice variant, the lattice recurrence
itself (GRU works; LRU, minGRU, LLLM-affine, LSTM all fail),
the stack action set, three mixing families, a different
objective, more test-time compute, a different memory, the
full xLSTM[7:1], the Latent Lattice affine rule, a learned
reset gate, and a product-unit candidate.

The remaining levers are the ones that were already live:
scale (the d=512 rung-1 run, chunk 3 in progress), longer
context (a GPU-scale question — Hyena/S4D are long-context
mechanisms and any edge they have would show at seq 512+),
a different task, and the mLSTM-only xLSTM GPU proof test
(Nov 28). The mechanism space at d=64/seq-64/200 steps is
exhausted for this architecture family: 26 candidates, zero
wins, and the GRU lattice is the optimum over every rule
tried.

A small test that could still distinguish something: a
different TASK at CPU scale — a multi-query associative
recall (MQAR) screen, which tests recall directly rather
than LM. The MARCH leg failed MQAR (11.9% vs the 30% bar),
so recall is a known weakness of this family, and a
mechanism that helps recall might not show in the LM screen.
That is a genuinely different axis from the 26 LM-screen
kills, and it is the honest next direction if the loop is
to keep testing mechanisms at CPU scale rather than waiting
on the GPU tests (xLSTM proof Nov 28, rung-1 chunk 4).

## Files

- Batch: `scripts/cpu-screen/batch10.txt`
- Results: `results/cpu-screen-x-lstmlat.json`,
  `results/cpu-screen-y-reset.json`,
  `results/cpu-screen-z-produnit.json`
- Log: `logs/cpu-screen-batch10.log` (batch done
  2026-11-26T18:21:15Z)
- Code: `prototypes/torch_lab/lattice.py` (`LatticeStream`
  `lstm` / `reset` / `produnit` branches,
  `LatticeBlock.init_lattice`), `prototypes/torch_lab/comp85.py`
  (`lattice_lstm` / `lattice_reset` / `lattice_produnit`,
  `lattice_batch10_means`), 
  `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-lstm` / `--lattice-reset` /
  `--lattice-produnit` + `lattice_b10_*` diagnostics),
  `scripts/leak-check.py` (all three flags, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
