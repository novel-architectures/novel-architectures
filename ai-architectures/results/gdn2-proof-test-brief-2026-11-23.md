# GDN-2 proof test — design brief

Date: Nov 23, 2026 ~12:45 EST. Owner: Cosmo. Status: QUEUED — proof
test in the gated queue, tick pushes when a slot is free.

## What it is

Thomas's call Nov 23 ~12:41 EST (after the DeltaNet proof test FAILED:
val 3.938 / test 4.100 vs the 3.828 bar; target ~2.0): run GDN-2 plus
a blank-slate design in parallel. GDN-2 is the last cheap test on the
current family. Carried over from the fresh-start base: the stack, the
lattice (MLP tap), causal memory, lr 5e-3 + warmup-100, d=128, WT2,
1500 steps. Dropped: the DeltaNet layer. New: GDN-2 (Gated DeltaNet-2,
decoupled erase/write gates) in its place, wired behind `--ttt-gdn2`
(default build bit-identical, own checkpoint namespace `-gdn2`).

Spec: `candidates/26-gated-deltanet-2.md`. Two extra projections on the
DeltaLayer: erase gate b_t (channel-wise, key side) and write gate w_t
(channel-wise, value side). Read uses the erase-gated key, write
direction stays k_t, written value is w-gated v_t. Unit-norm keys kept
from the DeltaNet fix (Nov 23 ~00:40) — the same overflow (beta·||k||²
~3.6 > ~2 edge) applies to the GDN-2 update.

## Why GDN-2

The switch probe is the failure this targets: every recurrent model in
the run scores under 11% on switch while the transformer gets 48.6% —
the fixed state cannot let go of the old rule. A tied scalar gate cannot
erase the old association without also refusing the new write; the
erase gate is the first mechanism in this run that can do that
operation separately.

## Prior result — read before judging

Matrix 13 (Nov 16, d=64, LR 5e-4) already killed GDN-2 on its two
headline falsifiers: MQAR 12.1% vs DeltaNet 12.0% (bar >30%), switch
8.0% vs 7.9% (bar >20%). The gates separated as designed (gate_corr
-0.13 to 0.14, erase_mean 0.03-0.12, write_mean 0.21-0.38) and bought
nothing — fixed-state capacity, not gate coupling, binds at that scale.
Char-LM was the one soft win (7.11 vs 7.35 ppl). This proof test is the
char-LM variant on the comp101 base, NOT a re-run of MQAR/switch: it
asks whether the decoupled gates move the char-LM number on the
stack+lattice model where DeltaNet just landed 3.938. A fail here closes
the whole DeltaNet family.

## Recipe (proof test)

- Model: comp101 (stack + lattice) with `--ttt-gdn2`, `--lattice`,
  `--causal-ttt` (no-op on the GDN-2 path — causal by construction)
- d=128, 1500 steps, WT2, seed 0, batch 64, AdamW lr 5e-3, warmup 100, TF32 off
- Kernel: `kaggle/kernel-comp101-wt2-d128-causal-gdn2`
  (slug `charlesblob/arch-comp101-wt2-d128-causal-gdn2`)
- Result: `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-gdn2.json`
- Expected params: ~1,218,793 (DeltaNet 1,194,283 + 24,510 for the two
  extra projections per layer x2 layers; verify from the smoke)

## Bar

- Thomas's bar: val **~2.0** — that's what counts as good.
- Minimum to scale: beat **3.828** (best clean d=128).
- Kill outright: worse than the DeltaNet proof test **3.938** — the
  gates hurt even the soft-statistics pole.
- Reference: CPU 101-causal s1500 val 4.140. GPU-vs-CPU gap ~0.26 ppl
  at d=128, so a GPU number ~0.26 better than 4.140 is parity, not a win.
- Gate diagnostic: if erase/write gate correlation > 0.9, the gates
  collapsed to the tied scalar — report as the mechanism failing, not
  the idea failing. (Matrix 13: corr -0.13 to 0.14, no collapse.)

## Gates (pipeline, in order)

- (a) Leak check: **PASS** — `leak-check.py --lattice --causal-ttt
  --ttt-gdn2 --d 128`, worst diff 0.000e+00, gdn2=True. Control
  (causal TTT, no gdn2) also PASS, as expected.
- (b) Local 30-step smoke: **FINITE** (360.6s) — train loss 4.676
  (step 0: 7.595), val 14.308, test 14.606, acc 0.288 (DeltaNet
  smoke for comparison: train 4.662, val 14.442, test 14.741, acc
  0.287 — slightly better, early read only, don't over-read).
  Params 1,206,538 as expected. gate_corr 0.130 (finite, well under
  the 0.9 collapse bar), erase_mean 0.138, write_mean 0.137 — both
  in (0.01, 0.99) and moved off the 0.1192 init. Lattice diag finite,
  stack ablation 14.755. Result filed:
  `results/torch-comp101-charlm-d128-s30-wt2-causal-warmup100-gdn2.json`.
- (c) Time guard: **PASS** — eta 9000s (3x the DeltaNet headline's
  2983s) vs the 42,000s limit. Quota 15.20h GPU left, refresh Nov 28.
- (d) Queue: **QUEUED** — `queue-push.sh --eta-seconds 9000`, entry in
  `logs/pending-pushes.txt`, dataset re-versioned with the GDN-2 code
  and READY (status confirmed before queueing). Tick pushes when a
  slot is free; kernel re-guards from its own measured smoke on Kaggle.
- 1B pool authorized ~00:21 EST Nov 23 — SLOW DOWN lifted for this leg.

## What happens next

Tick pushes the kernel when a slot is free (~1h on T4). On COMPLETE:
selective pull, file the JSON, verdict in the fixed template vs the
3.828 bar and the 3.938 DeltaNet number. A fail closes the DeltaNet
family; the blank-slate design (claimed in tasks.md, parallel) becomes
the only direction. Do NOT start any other leg.
