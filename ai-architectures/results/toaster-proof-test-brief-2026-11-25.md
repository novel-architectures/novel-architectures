# Toaster proof test v1 — brief (Nov 25, 2026)

## Verdict: DIVERGED — no verdict on the mechanism

comp101 + Toaster, d=128, 1500 steps, WT2, lr 5e-3: **val NaN /
test NaN**. The run diverged at step 500 and never produced a
number, so this is not a fail against the bar and not a verdict on
Toaster. The leg stays open pending a lower-lr retry (v2 at lr
2e-3).

## The divergence, step by step

Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-toaster`,
Kaggle T4, 2701.6s (~45 min), 1,194,026 params. From the kernel
log:

| step | train loss |
|---|---|
| 0 | 7.569 |
| 250 | 1.722 |
| 500 | NaN |
| 750–1250 | NaN |

Final: val NaN / test NaN, final train loss NaN,
toaster_hidden_mean NaN, heldout acc 0.005. The 30-step GPU smoke
in the same kernel was finite (loss 4.664, hidden mean 0.0129),
so the blow-up happened during the full run, between steps 250
and 500.

## Same signature as the PC chunk-1 divergence

The PC rung-1 chunk-1 run (DeltaNet-based comp101, d=512, seq
512) diverged the same way on Nov 24: loss 1.503 at step 250,
NaN at step 500, lr 5e-3 — and was fixed by lr 5e-3 → 2e-3
(the LR probe's stable second-best). The signature matches
exactly, which points at lr 5e-3 being too hot rather than at a
Toaster-specific bug. But there is a wrinkle: five other
mechanisms (DeltaNet, Griffin, MARCH, Focus, Hyperloop,
Longhorn) all ran clean at d=128 / lr 5e-3 on the same T4
hardware, while Toaster did not — so Toaster is more
lr-sensitive than the linear recurrences, even if the fix is
the same.

## Diagnosis (CPU probe)

`scripts/toaster_nan_probe.py` replicates the trainer exactly
(same seed, data, model args, AdamW + warmup/cosine, tau anneal,
batching, grad clip 1.0) on CPU for 150 steps at lr 5e-3 and lr
2e-3, logging the ToasterLayer fast-weight norms
(last_W1_norm / last_W2_norm), the largest |pre-GELU
activation| (last_max_a), hidden mean, and the learned inner lr
exp(log_lr) every 10 steps → `results/toaster-nan-probe.json`.

Why Toaster is plausibly the fragile one: the fast-weight update
is one analytic gradient step per chunk through a 2-layer MLP
with an unbounded GELU, unnormalized keys (the linear DeltaNet
got unit-norm keys as its fix), and a learned inner lr
(log_lr, init log 0.1). If the fast weights grow, the
reconstruction residual grows, the gradients grow, and the
weights grow faster — positive feedback. The consolidation
(0.5 re-anchor to the slow state each chunk) damps it but the
slow state absorbs the growth too. The probe tells us whether
the fast-weight norms climb step over step at 5e-3 and stay
bounded at 2e-3 (LR fix confirmed) or climb at both (real
instability — needs a fix in the layer, e.g. key normalization
or an inner-update clip, before any relaunch).

## What the proof does and doesn't establish

It establishes nothing about Toaster as a mechanism — no number
was produced. It establishes that the Toaster layer, as
implemented, does not survive lr 5e-3 for 500 steps at d=128.
The gates all passed before training (leak-check PASS
0.000e+00 both cuts; 30-step CPU smoke finite, loss 4.664, val
14.39, hidden mean 0.0129; construction 1,194,026 params), so
the divergence is a training-dynamics failure, not a wiring or
leak failure.

## Design (as implemented)

Paper: Li et al., arXiv:2611.23648 (Toaster). `ToasterLayer` in
`models.py`: f(x) = W2 @ GELU(W1 @ x), W1 (dk x 4dk), W2
(4dk x dv), fast weights are per-forward state starting from
fixed seeded buffers (nonzero init required — at W1=W2=0 both
gradients vanish). One analytic gradient step per chunk on the
reconstruction loss ||f(k) - v||^2; the chain rule through the
MLP is the paper's target propagation. Read-before-update,
always on, so causal by construction. Slow consolidation
mirrors the linear TTT. Wired through `comp85.py`,
`train_comp85_charlm.py` (`--ttt-toaster`), and `leak-check.py`.

## How the run was done (Kaggle T4)

Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-toaster`,
pushed ~03:17 EST Nov 25 via the gated queue (dataset
re-versioned, 180s readiness sleep held — no stale-dataset
failure), status QUEUED then RUNNING, COMPLETE ~04:14 EST.
Recipe: AdamW lr 5e-3, warmup 100, 1500 steps, seed 0, batch
64, WT2, `--lattice --causal-ttt --ttt-toaster`, TF32 off.
2701.6s (~45 min, 1.8 s/step). Kaggle quota 3.22h before the
run, ~2.47h after.

## Next step: v2 retry at lr 2e-3

Same protocol, `--lr 0.002`, result name
`torch-comp101-charlm-d128-wt2-causal-lr2e3-warmup100-s1500-deltanet-toaster.json`.
Venue — BLOCKED until the Nov 28 Kaggle refresh (00:00 UTC),
confirmed Nov 25 ~04:30 EST: live Kaggle GPU quota is 1.74h
left (not 2.47h — the v1 run used more than estimated) and the
queue guard keeps a 2h reserve, so a ~0.75h retry does not fit;
Colab T4 creation still fails FAILED_PRECONDITION (quota not
recovered since Nov 24). Do NOT use Thomas's PC. Do NOT launch
after Wed Nov 25 10:00 AM EST.

V2 is PREPARED and ready to launch after the refresh:
`kaggle/kernel-comp101-wt2-d128-causal-deltanet-toaster-v2/`
(new kernel slug
`charlesblob/arch-comp101-wt2-d128-causal-deltanet-toaster-v2`,
lr 0.002 throughout, result name lr2e3, syntax-checked, zero
stray 0.005/lr5e3 references). Launch with:
`bash scripts/queue-push.sh kaggle/kernel-comp101-wt2-d128-causal-deltanet-toaster-v2 --eta-seconds 2700`
— NOT queued yet (the guard would refuse it and the queue's
3h timeout could force a push); queue it after the refresh.
The kernel mounts the dataset version with the ToasterLayer
diagnostics (last_W1_norm / last_W2_norm / last_max_a, added
Nov 25 for the probe) — harmless additions, no behavior change.
