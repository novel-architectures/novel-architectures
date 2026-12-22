# Candidate 110 — Integral DeltaNet: read the slow (integral) state

> Numbering note: originally filed as candidate 106; renumbered to
> 110 on Nov 28, 2026 with the uTTT file (candidate-number race
> with a sibling worker's H-Net candidate 103 — see
> candidates/107-uttt-dense-shared-memory.md). This is the CPU
> screen-track worker's research-pass leg (Nov 28, 2026): the best
> genuinely new and screenable idea from a fresh arXiv search after
> legs 1–4 all closed (Integral DeltaNet, arXiv:2611.32063, Nov 24,
> 2026).

## Name
Integral DeltaNet transferred to comp101 — adaptively read the slow
(integral) fast-weight state alongside the fast one.

## Core mechanism (in plain words)
DeltaNet/GDN compress history into one fast state, and their updates
can discard information future tokens need. Integral DeltaNet (Oh et
al., arXiv:2611.32063, Nov 24, 2026) keeps TWO
complementary recurrent states: a fast-updating delta state that
captures current key-value associations, and an integral state that
preserves a weighted history of the delta state. At readout the model
adaptively combines the two, accessing information across different
timescales. At 340M/1.3B it improves LM, commonsense, retrieval,
long-context understanding and length extrapolation over strong
recurrent baselines.

## The comp101 mapping
The base TTT layer ALREADY maintains exactly these two states: the
fast W, and the slow consolidation state (slow = 0.9·slow + 0.1·W;
W = 0.5·W + 0.5·slow). But the base layer only ever READS W — the
slow state reaches the read only indirectly, blended back into W.
This candidate reads it directly: at each chunk (causal,
read-before-update), o = q^T W + g_t · q^T slow, where slow is the
integral state as of the previous chunk and g_t is a learned
per-token gate (sigmoid of a linear projection of the input,
zero-init weight, bias -3 so g ≈ 0.05 at init and the read starts
essentially as the base read). The closest killed cousin is
two_timescale (batch 1, tied 8.647): but W2 there is an INDEPENDENT
delta-rule state updated every 4th chunk, while slow here is an EMA
of W itself — a weighted history of the delta state, which is the
paper's object — and the read combination is adaptive per token,
not a fixed sum.

## Why it could beat a transformer
It is the one DeltaNet-family idea never tried on this base: the
integral state is a different timescale of the SAME memory, not a
second memory, a second gate, or a bigger state. The paper's gains
are broad (LM + retrieval + long context), and the transfer costs
65 params.

## What it would fail at
The base layer already blends slow back into W every chunk, so the
direct slow read may be redundant — the model may already have the
information through W. The paper's gains are at 340M+ / long
context; at seq 64 the integral state holds ~4 chunks of history.
And two_timescale dying says a second timescale read buys nothing
here — this candidate's defence is only that slow is a different
object from W2.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. Diagnostics: integral_gate_mean
(mean g_t at eval) — near 0.05 the gate never engages (mechanism
did not engage); well above it the slow read is live.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(integral=True)` — learned gate
  + slow read in the causal branch; 65 new params (d+1).
- `comp85.py`: `--ttt-integral`, base-TTT-modifier guards (exclusive
  with every TTT swap, mixer swap, mheads, every other base modifier,
  proteus/miras/ttcd, uTTT, select, deltaproduct).
- `train_comp85_charlm.py`: `--ttt-integral`, `-integral` prefix,
  `ttt_integral` / `integral_gate_mean` result fields.
  `scripts/leak-check.py`: `--ttt-integral`.
- Params at d=64: 488,426 + 65 = 488,491 expected.

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,491 EXACT; val 14.336 (perblock
  14.287); gate_mean 0.032 (near the ~0.05 init level); recon 0.523.
- CPU screen, protocol v1: seed 0 val 8.298 / test 8.245 (control
  8.249, +0.049); seed 1 val 8.252 / test 8.263 (control 8.281,
  -0.029). Two-seed mean 8.275 vs perblock mean 8.265 (+0.010).
  Gate learned DOWN (0.011 / 0.005 at eval, below the 0.05 init) —
  the model suppresses the slow read. Recon 0.186 / 0.291 vs
  perblock 0.353 / 0.270 — recon improves, LM ties: recon/LM
  dissociation again.
- VERDICT: CLOSED (tie). Reading the integral state directly buys
  nothing — the base layer's blend of slow back into W already
  carries what the slow read would add, and the learned gate
  agrees (it turns the read off). No GPU proof test.
  Files: `results/cpu-screen-f1-integral-perblock.json`,
  `results/cpu-screen-f1-integral-perblock-seed1.json`,
  `results/cpu-screen-smoke-f1-integral-perblock.json`.
