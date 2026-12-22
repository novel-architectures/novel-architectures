# Fresh start — DeltaNet proof test: design brief

Date: Nov 23, 2026 ~00:25 EST. Owner: Cosmo. Status: gates in progress, smoke running.

## What it is

Thomas scrapped the 99b Nov 22 ~23:12 (wants ~2.0) and ordered a fresh start.
Carried over from the old model: the stack, the lattice (MLP tap), causal
memory, lr 5e-3 + warmup-100. Dropped: the plain TTT layer. New: DeltaNet
in its place, already wired behind `--ttt-deltanet` (default build
bit-identical, 1,196,074 params).

## Why DeltaNet

From the goated research (A2, top-3 recommendation): the delta rule *is* one
gradient step on the same reconstruction loss the TTT uses — the difference
is granularity and gating. TTT takes 1 step per 16-token chunk at a global
LR; DeltaNet takes 1 step per token with a learned per-token gate + decay.
At 128 chars, chunk-averaging plausibly washes out rare chars. Gated
DeltaNet: 1.3B Wiki ppl 16.42 vs Mamba-2 16.56. One mechanism per run, so
this leg tests the swap only — no second mechanism stacked on it.

## Recipe (proof test)

- Model: comp101 (stack + lattice) with `--ttt-deltanet`, `--lattice`,
  `--causal-ttt` (no-op on the DeltaNet path — causal by construction)
- d=128, 1500 steps, WT2, seed 0, batch 64, AdamW lr 5e-3, warmup 100, TF32 off
- Kernel: `kaggle/kernel-comp101-wt2-d128-causal-deltanet`
  (slug `charlesblob/arch-comp101-wt2-d128-causal-deltanet`)
- Result: `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet.json`

## Bar

- Val **3.828** (best clean d=128) — beat it or the leg doesn't scale.
- Reference: CPU 101-causal s1500 val 4.140. GPU-vs-CPU gap ~0.26 ppl at
  d=128, so a GPU number ~0.26 better than 4.140 is parity, not a win.
- Hard target stays 2.001; nothing causal has ever gone under it.

## Gates (pipeline, in order)

- (a) Leak check: **PASS** — `leak-check.py --lattice --causal-ttt
  --ttt-deltanet --d 128`, worst diff 0.000e+00.
- (b) Local 30-step smoke: **NaN — FAILED** (landed ~00:25 EST, 372.6s).
  Step 0 loss finite 7.481, then final train loss / val / test / all stack
  + lattice diagnostics NaN, heldout acc 0.005 (random). Params right
  (1,194,283), flags right (lattice, causal, deltanet). The leg does NOT
  queue until this is fixed. Probe v1 (15-step replay): loss falls
  cleanly 7.48 -> 5.03 through step 13, grad norms ~2-3, then NaN at
  step 14 — sudden, not gradual. DeltaLayer inputs stay finite at the
  blow-up (k-norm mean 3.66, beta 0.115, beta·k² ~1.55), so the mean
  stability story is wrong; the max k-norm (5.50) gives beta·k² ~3.6 on
  single tokens. Probe v2 (first-NaN module): **first NaN at
  `ttt_block.ln2`, step 14** — the DeltaLayer output goes inf (not NaN)
  inside the 128-step loop, and LayerNorm turns inf into NaN. Root cause:
  unnormalized keys let the delta-rule state S overflow (max-token
  beta·||k||² ~3.6 > ~2 edge). **Fix** (Nov 23 ~00:40, models.py
  DeltaLayer.forward only — default path untouched): unit-norm keys,
  `k = normalize(k_proj(x))`, the standard Gated DeltaNet practice;
  bounds beta·||k||² <= beta < 1 for every token however the
  projections grow in training. SurpriseDeltaLayer has its own forward
  with the same latent issue — unused by this leg, left alone, noted
  here. Probe re-run post-fix: **finite through step 14, loss 4.22 and
  falling** (vs 5.03 pre-fix at step 13), grad norms ~2.3-3.0.
  30-step trainer smoke re-running now to confirm the full path.
- (c) Time guard: **PASS** — total 3,162s at the S3-measured rate,
  8,723s at a conservative 3x, 15,383s stressed, all vs the 42,000s limit.
- (d) Queue via `queue-push.sh --eta-seconds 8723` once the smoke lands
  finite. Dataset READY, quota 16.07h GPU left (refresh Nov 28).
- 1B pool authorized ~00:21 EST — SLOW DOWN lifted for this leg.

## What happens next

Tick pushes the kernel when a slot is free (~1h on T4). On COMPLETE:
selective pull, file the JSON, verdict in the fixed template vs the 3.828
bar. Scale only on a beat. Next ideas on deck if it lands: GDN-2
decoupled erase/write (A6), finishing the lattice on the MLP side (A7).
