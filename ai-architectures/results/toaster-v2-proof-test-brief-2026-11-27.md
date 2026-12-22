# Toaster proof test v2 — brief (Nov 27, 2026)

## Verdict: CLOSED — finished clean, scored above the bar

comp101 + Toaster, d=128, 1500 steps, WT2, lr 2e-3: **val 4.1204 /
test 4.2779**. Above the 3.828 bar by 0.29, and worse than the plain
DeltaNet proof at the same size (3.938). The leg is closed. No second
seed: 0.29 above the bar is outside the 0.15 close-call band in the
fair-scoring rule.

## What v2 settles

The lr 2e-3 retry survived step 500, where v1 went NaN at lr 5e-3.
Loss fell cleanly the whole run (7.569 → 1.818 at 250 → 1.593 at 500
→ 1.529 at 750 → 1.484 at 1000 → 1.437 at 1250 → final train 1.4222),
no NaN anywhere, toaster_hidden_mean 0.0328 (the MLP hidden layer was
alive). So the v1 divergence was lr, not a bug in ToasterLayer — the
CPU probe's verdict stands. But stability didn't buy a score: the
nonlinear fast weight scores *worse* than the linear DeltaNet it
replaces. "Better bits, same ceiling" — at 1.2M params the 2-layer
MLP fast weight buys nothing.

## Numbers

| | val | test |
|---|---|---|
| Toaster v2, lr 2e-3 | **4.1204** | **4.2779** |
| Bar (best clean, comp101) | 3.828 | — |
| DeltaNet proof, d=128 | 3.938 | — |
| xLSTM proof, lr 5e-3 | 3.929 | — |
| MoE proof | 3.7816 | — |
| Transformer baseline | 8.85 | 8.95 |

Heldout acc 0.588. Stack ablation val 4.8285 (stack still helps).
1,194,026 params. 3875.9s (~65 min, ~2.6 s/step).

## How the run was done (PC, not Kaggle)

Venue changed by the coordinator: ran on Thomas's PC (RTX 4060 Ti),
not Kaggle — the Nov 28 Kaggle refresh hadn't happened yet and the
PC was idle and free. Launched 01:26:47 EST Nov 27 via the idle
trainer (job.txt + start-now.txt), finished 02:31:39 EST, exit 0.
Recipe: AdamW lr 0.002, warmup 100, 1500 steps, seed 0, batch 64,
WT2, `--lattice --causal-ttt --ttt-toaster`, TF32 off, train-launcher.py.
Result: `results/torch-comp101-charlm-d128-wt2-causal-lr2e3-warmup100-s1500-deltanet-toaster.json`.
The idle trainer exited cleanly on its own (result found, power
restored to 165W); job.txt and flag files removed, no duplicate run.

## Next

Toaster is done — both its shots are spent (v1 diverged at 5e-3,
v2 finished at 4.12 at 2e-3). The candidate queue is empty; the
coordinator decides the next direction.
