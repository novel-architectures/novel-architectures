# CPU Screen — xLSTM[7:1] Brief (2026-11-26)

**Result: the full xLSTM[7:1] is DEAD (worse than comp101), and the
mLSTM-only tie is robust across two seeds. The xLSTM family now has
one live test left: the mLSTM-only d=128 GPU proof test, queued for
the Nov 28 Kaggle refresh.**

The new family is xLSTM (Beck et al., arXiv:2405.04517). The
mLSTM-only version (xLSTM[1:0]) TIED comp101 on the CPU screen
(val 8.655 vs c1 8.647, inside noise) — not a kill, not a win — so
the d=128 GPU proof test is a genuine test, queued for Nov 28.
This screen tests the FULL paper architecture (xLSTM[7:1]): 7
mLSTM blocks per 1 sLSTM block (sLSTM 2nd, official
slstm_at=[1]), each in its own pre-norm residual. It adds the
sLSTM state-tracking half (scalar cell memory + recurrent memory
mixing — the piece that gives sLSTM parity 1.0 vs mLSTM's 0.04)
and the deeper stack. If the sLSTM half were the missing piece,
this should beat the mLSTM-only version. It does not.

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control, seed 0)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| c1 comp101 (seed 1) | 8.726 | — | 467,946 | +0.079 | — | ttt | control seed-1 |
| xlstm mLSTM-only (seed 0) | 8.655 | 8.630 | 471,021 | +0.008 | 9.021 | xlstm | TIE |
| xlstm mLSTM-only (seed 1) | 8.789 | 8.722 | 471,021 | +0.063 vs c1-s1 | 9.076 | xlstm | TIE, robust |
| **v-xlstm71 (full [7:1], seed 0)** | **8.746** | 8.635 | 577,093 | **+0.099** | 9.129 | xlstm71 | **DEAD, worse** |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing beats c1 at all. The [7:1] does not advance to a GPU
proof test — it is worse than the mLSTM-only version, so there is
no basis to spend GPU time on it. The mLSTM-only GPU proof test
(Nov 28) is still the live test for the xLSTM family.

## v-xlstm71 — full xLSTM[7:1] (Beck et al., arXiv:2405.04517)

7 mLSTM layers + 1 sLSTM layer (sLSTM 2nd), each in its own
pre-norm residual, replacing the TTT fast-weight layer as a single
mixer on the comp101 base (--lattice --causal-ttt). The sLSTM
cell is faithful to the official NX-AI/xlstm sLSTMCell: 4 gates
(i, f, z, o), exp input/forget gates with a log-space stabilizer,
tanh cell input, sigmoid output gate, scalar cell state + normalizer,
and a per-head (DH x DH) recurrent matrix per gate mixing h_{t-1}
into the gates (the memory mixing). Recurrent weights zero-init
(official default); feedforward W default init. The official
layer's causal conv / up-projection are NOT included (same
simplification as the mLSTM-only version — the Block already
provides LayerNorm + residual + MLP).

- **Val 8.746, +0.099 worse than c1 — just above the noise floor,
  wrong direction. Test 8.635 vs c1 8.565 (+0.070, within noise).**
  Against the comp101 two-seed mean (8.687) it is +0.059 — still
  worse, and it is +0.091 worse than the mLSTM-only seed-0 number
  it was meant to improve on.
- **The sLSTM half engages and still buys nothing.** sLSTM
  diagnostics at eval: gate 0.599 (writes ~60%), forget 0.708
  (retains ~71%), cell 1.970, hidden 0.346 — the cell is alive,
  writing and retaining, not degenerate. The 7 mLSTM sub-layers
  engage too (mean gate 0.730, denom 185.0). The stack contributes
  (ablation 9.129 vs full 8.746, +0.383). The lattice-zero ablation
  costs 13.303 - 8.746 = 4.56, the same ~4.5-4.8 as every other
  batch — the lattice still does the work. The mechanism is
  healthy; the number is worse anyway.
- **Params 577,093, c1 + 23.3% (+109,147).** A capacity add on top
  of the mechanism, and it still loses. Capacity adds have never
  moved the number at this scale (gMLP +4.0%, MoE, PKM +4.9%,
  all dead) — this is the largest capacity add yet and it is the
  most clearly worse. The sLSTM half + the deeper stack does not
  do something the mLSTM alone does not, at this scale.
- 799s for 200 steps (~4.0 s/step vs ~2.1 for the mLSTM-only) —
  the 8-cell stack is ~2x the mixer cost, as expected.

**Takeaway:** the sLSTM half is not the missing piece at this
scale. The full xLSTM architecture is worse than the mLSTM-only
version on the screen, so the family's remaining hope is the
mLSTM-only GPU proof test, not the [7:1].

## xlstm seed-1 — the mLSTM-only tie is robust

The mLSTM-only screen was re-run at seed 1 (same v1 protocol,
result `results/cpu-screen-xlstm-s1.json`):

- Seed 0: val 8.655, test 8.630. Seed 1: val 8.789, test 8.722.
  Mean val 8.722 vs comp101 mean val 8.687 (8.647 + 8.726) — a
  **+0.035 gap, well inside the ±0.08 noise floor**.
- Seed 1 alone: 8.789 vs comp101 seed-1 8.726 = +0.063, within
  noise. The mLSTM-only tracks the control's seed variation, not
  a seed artifact in either direction.
- Diagnostics at seed 1: xlstm gate 0.408, denom 96.0, stack
  ablation 9.076 vs full 8.789 (stack contributes 0.287) —
  the mechanism engages at both seeds.

**Takeaway:** the tie is real. The mLSTM-only version is the same
number as comp101 within noise at both seeds. The screen cannot
distinguish it from comp101 — which is exactly why the d=128 GPU
proof test (Nov 28) is a genuine test, not a confirmation.

## Implementation notes (for the record)

- `SLSTMLayer` and `XLSTM71Layer` in `prototypes/torch_lab/models.py`;
  `--ttt-xlstm-7-1` wired through `comp85.py` /
  `train_comp85_charlm.py` / `scripts/leak-check.py`, default-off,
  mutually exclusive with every other TTT swap. Leak gate PASS
  (worst diff 0.000e+00, both cuts). Default build unchanged
  (d=64 comp101 = 467,946).
- **Init bug caught and fixed in the build check.** The sLSTM
  forget bias was first set to 3.0 (the low end of the mLSTM
  fgate linspace 3..6). In the exp formulation log_f = f_pre, so
  3.0 makes the stabilizer m grow by 3 per step and suppresses
  the input gate to exp(-m) ~ 0 — the cell retains perfectly but
  never writes (diagnostics at init: gate 1.5e-37, forget 1.0).
  That conflates the mLSTM's sigmoid-bias scale (bias 3-6 gives
  sigmoid 0.95-0.9975, i.e. log_f ≈ 0) with the sLSTM's exp
  scale, where log_f must be ≈ 0. Fixed to forget bias 0.0
  (log_f = 0, f = 1 at init, full retention, comparable to
  log_i ~ 0 so the input gate can write). At init after the fix:
  gate 0.281, forget 0.924, cell 0.823, hidden 0.081. The
  screened numbers above are all with the fixed init.
- Two shape bugs caught in the same build check: the stabilizer
  m is per-unit (B,NH,DH) in the sLSTM, not per-head (B,NH) as
  in the mLSTM (the sLSTM gates are per-unit); and the sLSTM
  outnorm is a per-head LayerNorm over DH, not over inner (h_all
  is (B,T,NH,DH)).
- 30-step smoke (before the screen): finite, train loss 7.54 ->
  3.93, val 14.35, sLSTM gate 0.58, cell 2.30. Removed after the
  screen (result file `cpu-screen-smoke-xlstm71.json` deleted).

## What this implies

Batches 1-8: 22 candidates, zero wins. The kill list now covers
every TTT inner-loop variation, every surround-the-lattice variant,
the lattice recurrence, the stack action set, three mixing families,
a different objective, more test-time compute, a different memory,
AND the full xLSTM[7:1] architecture (the sLSTM half + a deeper
stack). The xLSTM family is not dead — the mLSTM-only version
tied, and its GPU proof test on Nov 28 is the real test — but the
[7:1] variant is closed. If the mLSTM-only proof test also ties
(~3.8-3.9), the xLSTM family closes and the remaining levers are
scale (rung-1, in progress), longer context (a GPU-scale question),
or a different task.

## Files

- Brief: `results/cpu-screen-xlstm-7-1-brief-2026-11-26.md` (this file)
- Results: `results/cpu-screen-v-xlstm71.json`,
  `results/cpu-screen-xlstm-s1.json`,
  `results/cpu-screen-xlstm.json` (mLSTM-only seed 0)
- Batch: `scripts/cpu-screen/batch8.txt`
- Log: `logs/cpu-screen-batch8.log`,
  `logs/cpu-screen-xlstm-s1.log`
- Code: `prototypes/torch_lab/models.py` (`SLSTMLayer`,
  `XLSTM71Layer`), `comp85.py` (`ttt_xlstm71`),
  `train_comp85_charlm.py` (`--ttt-xlstm-7-1` + diagnostics),
  `scripts/leak-check.py` (`--ttt-xlstm-7-1`)
