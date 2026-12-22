# CPU Screen — Latent Lattice LMs Brief (2026-11-26)

**Result: the paper's affine update rule is DEAD — clearly worse
than comp101, the worst single loss in the screen so far. The
Latent Lattice LMs direction is closed at this scale.**

The next direction after xLSTM was the runner-up from the xLSTM
research: Latent Lattice LMs (Duggal et al., arXiv:2611.21608,
MIT CSAIL + Adobe) — per-layer recurrent latent streams running
alongside the vertical residual stream, conditioning attention,
KV-cache writes, MLP and decoding. Paper: 406M improves
Transformer 15.41 → 14.40 on FineWeb-Edu.

## Honest scope note — read this first

comp101's lattice is **already** a loose transfer of this paper
(lattice.py docstring says so — a per-layer horizontal latent
conditioning the block). So this batch does NOT test a wholly
new mechanism. It tests the paper's **specific update rule**,
which comp101's GRU lattice does not have: the affine
Mamba-style recurrence (Sec. 3.2.2) whose decay and input
depend ONLY on the current layer input, never on the previous
state —

    n = Norm_in(h_t); Delta = softplus(W_D n + b_D);
    g = exp(-exp(a) * Delta); c = SiLU(W_r n + b_r);
    r_t = g * r_{t-1} + (1-g) * c; r_0 learned.

A THIRD lattice rule (after the GRU and batch 5's LRU/minGRU).
The taps are unchanged (additive w_m / TTT query / stack
controller), so this isolates the update rule. The paper's
FiLM conditioning, input injection and depth-wise readout
stream are NOT included. The verdict below is on the update
rule, not on the whole paper.

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| **w-lllm (paper affine rule)** | **9.875** | 9.624 | 428,266 | **+1.228** | 11.965 | ttt+lllm | **DEAD, clearly worse** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by
>0.5. This is +1.228 in the WRONG direction — the largest
loss in the screen so far (worse than batch 5's m-lru, +0.776).
Nothing advances to a GPU proof test. Leak gate PASS
(0.000e+00 both cuts) before the run. Batch ran clean,
17:30:42–17:37:06Z, all OK, 200 steps, no NaN.

## w-lllm — the paper's affine update as the lattice rule

- **Val 9.875, +1.228 worse than c1. Test 9.624 (+1.059).**
  Params c1 − 8.5% (428,266 vs 467,946) — the rule is CHEAPER
  than the GRU (its gate takes h only, not [h;z]), so this is
  not a capacity confound in the winning direction, and the
  loss is far too large to be a capacity effect: capacity
  changes of this size have never moved the screen number by
  more than ~0.1 (hierlat +11% params was +0.058).
- **The stream engages and is still much weaker than the GRU
  lattice.** Diagnostics at eval: gate mean 0.881 (retains
  ~88%/step — persistent, as designed; per-block gates
  [0.853, 0.899, 0.925, 0.856, 0.872], uniform), candidate
  norm 0.292 (writing non-trivial content), Delta mean 0.897
  (grew from init 0.73 — the model learned larger steps).
  But the lattice-zero ablation costs only **0.92 ppl**
  (10.797 vs full 9.875), against **5.61** for the GRU
  lattice (14.258 vs 8.647). The latent is alive but carries
  far less. Tap ablations: MLP tap costs 0.81 (vs 5.32 for
  the GRU lattice), ctrl tap 0.10 (vs 0.13), TTT tap a no-op
  (same as c1).
- **The model compensates by leaning on the stack.** Stack
  ablation costs **2.09 ppl** (11.965 vs 9.875), against
  0.31 for c1 — the same signature as batch 2's fixed-patch
  run (3.62), where the lattice was weak and the model leaned
  on the stack. When the lattice works, the stack barely
  matters; when it doesn't, the stack carries the run.
- **Another recon/LM dissociation.** TTT recon is BETTER
  than c1 (0.639 vs 0.824) while the LM is 1.23 worse — the
  same pattern as batch 4 (recon 0.511, LM far worse) and
  minGRU. Recon is not the binding constraint.

## What it implies

Three data points now point the same way about the lattice
recurrence:

- GRU (gate sees [h; z] — input AND previous state): works,
  lattice-zero costs 5.61.
- LRU (constant learned decay, no gate): dead (+0.776).
- minGRU (gate from input only, linear candidate): dead
  (+0.336).
- Paper's affine rule (gate from input only, SiLU candidate,
  (1−g) normalisation): dead, worst yet (+1.228).

**The gate must see the previous state.** A recurrence whose
gate and candidate are functions of the current input alone
cannot build the content-adaptive hierarchy the GRU lattice
builds, no matter how the decay is parameterised (constant,
sigmoid-gated, or exp-decay with a SiLU candidate). The
state-dependence of the gate is load-bearing, not incidental.

What is left of the paper — FiLM conditioning, input
injection, depth-wise readout stream — is untested, but the
update rule is the core of the mechanism and it fails this
badly, so those follow-ups are low priority: they condition
a stream that, with this rule, carries almost nothing. The
paper's own results are at 406M params / 20B tokens, so the
usual scale caveat applies (same as xLSTM/Focus — the edge
may only show at large scale). But the screen's job is to
kill cheaply, and this is a clear kill: the rule is worse
than the GRU lattice by 1.23 ppl at matched taps.

## Totals

Batches 1–9: **23 candidates, zero wins.** The kill list now
covers every TTT inner-loop variation, every
surround-the-lattice variant, the lattice recurrence itself
(GRU works; LRU, minGRU, and the Latent Lattice paper's
affine rule all fail), the stack action set, three mixing
families, a different objective, more test-time compute, a
different memory, the full xLSTM[7:1], AND the Latent
Lattice paper's update rule. The live tests left are the
mLSTM-only xLSTM GPU proof test (Nov 28) and the d=512
rung-1 run (chunk 3 in progress).

## Files

- Batch: `scripts/cpu-screen/batch9.txt`
- Result: `results/cpu-screen-w-lllm.json`
- Log: `logs/cpu-screen-batch9.log`
- Code: `prototypes/torch_lab/lattice.py` (`LatticeStream`
  `lllm` branch), `prototypes/torch_lab/comp85.py`
  (`lattice_lllm`), `prototypes/torch_lab/train_comp85_charlm.py`
  (`--lattice-lllm` + `lattice_lllm_*` diagnostics),
  `scripts/leak-check.py` (`--lattice-lllm`, PASS 0.000e+00)
- Default build verified unchanged (d=64 comp101 = 467,946
  params, leak-check PASS).
