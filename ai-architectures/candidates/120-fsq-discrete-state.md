# Candidate 120 — FSQ Discrete-State Bottleneck on the Lattice State

> Numbering note: numbers verified free before writing — the list ends at 119. 120 is the next free number.

## Name
Finite Scalar Quantization (FSQ) bottleneck on the carried lattice state — the memory the model keeps is discrete codes, not continuous vectors

## Core mechanism (in plain words)
Every state in this run is a continuous vector, and continuous vectors smear: when a new token is written into a state that already holds ten old tokens, the old ones blur a little, and after enough writes the state is a mush that no read can unmix — the pigeonhole limit that killed the TTT line is, at root, a smearing limit. Discrete codes do not smear. This candidate puts a finite scalar quantization bottleneck on the state the lattice carries across chunks: at each lattice step the carried state is projected to a small number of dims (e.g. 8) and each dim is rounded to one of a few fixed levels (e.g. 5 levels per dim → 5^8 = 390,625 possible codes, far more than the state will ever use, but each code is exact). Rounding uses a straight-through estimator so gradients still flow. The state the next step sees is therefore always one of a finite set of exact codes: writing a new token replaces a code with another code instead of nudging a vector, and reading a code returns exactly what was written. The claim is that a discrete memory can hold more distinct items than a continuous state of the same size, because items stop interfering with each other — the same reason a digital counter beats an analogue dial for exact recall.

## Why it could beat a transformer
- It is the hybrid discrete/continuous state the programme has never tried: not a bigger state, not a different write rule, but a different alphabet for the state itself. Product-key memory (candidate 16) is sparse lookup over a learned key set, not a quantized recurrent state — this is a different device, and PKM's verdict does not cover it.
- Exactness is the property MQAR and copy test and transformers fake with attention: a discrete code either matches or it does not, so retrieval stops being a soft average over near-matches. If the bottleneck works, the win should show first in reconstruction (the TTT recon diagnostic) and in long-context screens, where smearing is worst.
- It is cheap and falsifiable in one screen: FSQ has no codebook to learn and no collapse mode that needs babysitting (unlike VQ-VAE, where the codebook can die) — the only question is whether rounding helps or hurts, and the code-usage diagnostic answers it directly.

## What it would fail at
- Rounding throws information away, and at d=64 / 200 steps the model may simply not have enough training to learn codes that carry what the continuous state carried. The likely failure is a small, clean regression: val a few tenths worse than control, code usage healthy, recon worse. That is a kill, not a "needs more steps" — the screen is the test.
- The bottleneck could be bypassed. The lattice state is not the only path information takes through the model (the residual stream and the TTT read both carry signal). If the model routes around the quantized state, code usage will look healthy but the ablation (quantization off at eval) will show no change — the diagnostic catches that, and it is a kill as a state claim.
- FSQ's source results are all in image/audio generation (MaskGIT, UViM), not language modelling, and not on a recurrent state. There is no LM evidence that quantizing a carried state helps; this is a transfer bet, stated as such.

## What would falsify it (a test that could kill it)
- Protocol: char-LM CPU screen only — MQAR cannot separate comp101 variants (control saturated at 99.96% held-out at 64 distinct pairs), so no MQAR bar is set.
- Leak gate (mandatory, first): add the `--lattice-fsq` flag to `scripts/leak-check.py` and verify PASS. Quantization is elementwise and causal; any failure here is an implementation bug, and the screen does not start until it passes.
- Screen A (mandatory, seq-64 v1, 200 steps, seed 0 + seed 1): `bash scripts/cpu-screen/run_cpu_screen.sh fsq --lattice --causal-ttt --lattice-headread-perblock --lattice-fsq`. Bar: two-seed mean val ≤ 7.76, i.e. beat the perblock seq-64 control mean 8.265 by > 0.5. A tie (±0.08 noise) is a kill.
- Screen B (mandatory, seq-256, 200 steps, seed 0 + seed 1): `SEED=0 bash scripts/cpu-screen/run_cpu_screen_seq256.sh fsq ...` (same flags) and SEED=1. Bar: two-seed mean val ≤ 6.46, i.e. beat the perblock seq-256 control mean 6.956 by > 0.5. Smearing is worst at long context, so a Screen A tie with a Screen B pass is still interesting — but only as a WEAKENED PASS (long-context-only win), and it still needs the diagnostics below to be believed.
- Code-usage diagnostic (mandatory, report at both screens): fraction of the 5^8 code space actually used, and per-dim level histograms. Kill conditions: (a) fewer than 50% of levels used in any dim (the bottleneck collapsed to a smaller alphabet than designed — the code is not carrying what it claims); (b) usage concentrated in < 1% of codes (the state is effectively a tiny lookup, not a memory).
- Bypass ablation (mandatory, eval-only on the trained Screen A weights): quantization switched off at eval (continuous state passed through). If val does not move by more than 0.1 ppl, the model routed around the bottleneck — kill as a state claim whatever the screen numbers say. If val gets worse by > 0.3, the discrete state is load-bearing — the claim survives.
- Recon diagnostic (mandatory, report): `ttt_recon_loss_val` from the result JSON vs the perblock control's recon. A pass with recon worse than control means the win came from elsewhere, not from cleaner memory — verdict WEAKENED PASS at best.
- Verdict rule: Screens A + B pass (or B passes with A tied and all diagnostics clean) + healthy code usage + bypass ablation shows the state is load-bearing = PASS, propose GPU proof (d=128, 1500 steps, seq 128, bar 3.828). Any screen worse than control by > 0.1 = KILLED. A tie on both screens with healthy usage and a load-bearing ablation = "compression win, not quality win": do NOT propose a GPU proof on quality grounds; note it as a candidate for a bit-budget test (same val at a fraction of the state bits) and close the quality claim.

## Prototype plan
- New module: `FSQ(nn.Module)` in `prototypes/torch_lab/models.py` — project state to k=8 dims, per-dim levels [5,5,5,5,5,5,5,5], round to nearest level with a straight-through estimator (`x + (round(x) − x).detach()`), project back. Levels are fixed constants, not learned parameters; the only new learned parameters are the two small projections (≈ 2 × 64 × 8 + 8 × 64 ≈ 1.5k). Stash diagnostics on the module (`last_code_usage`, `last_level_hist`) read by the trainer the way `s4d_*` diagnostics are read.
- Insertion point: inside `LatticeBlock.forward` in `prototypes/torch_lab/lattice.py` — the carried lattice state is quantized after each update, before it is handed to the next step and before the readout tap. (Confirm the exact state tensor name in `LatticeBlock` at build time; it is the state that persists across chunks, not the per-token hidden.) The quantizer is on the state path only, never on the residual stream.
- Wiring: `--lattice-fsq` flag in `train_comp85_charlm.py` argparse, threaded through `run_charlm85()` → `Comp85Model` (`prototypes/torch_lab/comp85.py`, which already threads a dozen `lattice_*` flags into `LatticeBlock`) → `LatticeBlock`. Default-off = old behaviour exactly. Add the flag to `scripts/leak-check.py`.
- Cost: local CPU. Two screens × two seeds ≈ 2 hours total (seq-256 screens dominate). No Kaggle.
- Param budget: ≈ 1.5k new parameters; report the exact count from the result JSON.

## Sources
- Mentzer et al. 2023, Finite Scalar Quantization: VQ-VAE Made Simple, arXiv:2309.15505 (abstract read Dec 1, 2026): replace VQ with per-dim rounding to fixed levels; implicit codebook is the product of the level sets; no learned codebook, no collapse mode; used with MaskGIT/UViM for image generation and dense prediction. No LM or recurrent-state application in the paper — the transfer to a carried LM state is this candidate's own bet.
- Candidate 16 (Product-Key Memory): the nearest neighbour in this run — sparse learned-key lookup, tested at matrix 8. It is a lookup memory, not a quantized recurrent state; its verdict does not cover this design, but its lesson (a memory the trunk ignores is decoration) is why the bypass ablation above is mandatory.
- Jelassi et al. pigeonhole argument (cited in `candidates/brainstorm-divergent.md`): fixed-size continuous state vs arbitrarily long random strings is the limit this candidate attacks by changing the state's alphabet rather than its size.
- Base: comp101 + perblock readout (candidate 101); controls are the perblock means (seq-64 8.265, seq-256 6.956) from candidates 113–115.

## Result (fill in only after running it)

SCREENED Dec 1, 2026 on the AWS c6i.4xlarge (batch-119-121). Leak gate PASS (worst diff 0.000e+00). Smoke (30 steps, seq-64, seed 0): val 15.4993, params 493,906.
- Screen A (seq-64, 200 steps): seed 0 val 9.2318, seed 1 val 9.2877 → mean **9.2598** vs perblock control 8.265 (**+0.99 WORSE**). Bar ≤ 7.76.
- Screen B (seq-256, 200 steps): seed 0 val 7.7894, seed 1 val 7.8811 → mean **7.8353** vs control 6.956 (**+0.88 WORSE**). Bar ≤ 6.46.
- Code usage: fsq_minlvl 2.0–2.4 of 5 levels (min across dims) — only about half the levels used; not collapsed to a single code, but the bottleneck is underused.
- Bypass ablation: fsq_bypass val 37.76 / 57.16 (seq-64) and 89.98 / 164.68 (seq-256) vs on 9.23 / 7.79 — the bypass moves val enormously, so the model genuinely uses the FSQ path (not routed around). Note the bypass number is confounded — weights trained with FSQ break when the quantizer is removed at eval — so it establishes use, not value. The value is settled by the screens: the path it uses is worse than the control.

VERDICT: KILLED (hurts). The discrete-state bottleneck makes the LM worse by ~0.9–1.0 at both lengths. The Jelassi/pigeonhole bet fails here: quantizing the carried state destroys more signal than the discreteness buys.
Results: cpu-screen-fsq-perblock.json, cpu-screen-fsq-perblock-seed1.json, cpu-screen-seq256-fsq-perblock.json, cpu-screen-seq256-fsq-perblock-seed1.json, cpu-screen-smoke-fsq-perblock.json.
