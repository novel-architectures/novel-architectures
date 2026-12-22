# Fine-grained MoE scale test — brief (Nov 24, 2026)

## Verdict: FAIL — the win does not scale, MoE leg CLOSED

comp101 + fine-grained MoE, d=512, 1500 steps, WT2: **val 3.8827 /
test 4.0287**. Bar is 3.828 (best clean). The d=256 proof was val
3.7816 / test 3.9357, and the matched dense DeltaNet control (d=256)
is val 3.8580. So the scale leg is worse than the proof by 0.101,
misses the bar by 0.055, and is worse than the d=256 control. The
thin MoE win at d=256 did NOT grow with scale — wider got worse.
NOT sub-3.0 (3.88 vs 3.0). MoE leg is closed; program stays
scale-only. Next candidate is Hyperloop.

## The number in context

| run (1500 steps, WT2, causal) | val ppl | test ppl |
|---|---|---|
| best clean (recipe, d=128) | 3.828 | — |
| DeltaNet control (d=256) | 3.8580 | 3.9953 |
| **MoE proof (d=256)** | **3.7816** | **3.9357** |
| **MoE scale (d=512)** | **3.8827** | **4.0287** |
| plain d=256 causal (3000 steps) | 3.7315 | 3.8599 |
| kNN-LM variant B 40M | 3.3934 | 3.4329 |

The scale leg is the worst of the three MoE-adjacent numbers and the
only one above the bar. Going from d=256 to d=512 cost 0.101 val ppl
while roughly tripling the active compute — the scaling curve is
flat-to-negative, not steep. That is the opposite of what the
program is hunting for.

## The mechanism did engage

Router diagnostics from the result JSON: expert_usage 1.0 (all 8
experts used), router_entropy 0.819, max_load 0.147 (top-1 load vs
0.125 perfectly even — balanced, no collapse). This is a real
result, not a MARCH-style non-result: the router spread load and
the routed capacity was used, and it still lost.

Supporting numbers from the result JSON
(`results/torch-comp101-charlm-d512-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`):
- final train loss 1.3890, eval loss 1.3565, heldout acc 0.6000
  (proof: train 1.3632, eval 1.3302, acc 0.6085 — the scale leg is
  worse on every split, train and eval alike, so it is not a
  train/eval mismatch; the model itself is worse)
- lattice diag: TTT col 3.883 vs zero 22.57, mlp 19.22, ctrl 4.193
  — MoE beats its own control column (4.193 → 3.883), same as the
  proof did, but the absolute number went the wrong way
- stack ablation 6.884 (the stack still matters: 3.88 → 6.88
  without it)
- params 28,230,099 total; the result-level params_active is
  28,217,789 (nearly all params), while the model's own
  moe_active_params is 12,458,429 (vs 3,640,509 at d=256). Either
  counting, the scale leg used far more active compute than the
  proof and still lost — the extra capacity bought nothing.

## What the scale leg does and doesn't establish

It establishes: the d=256 MoE win (0.076 over its matched control)
was a small-scale effect, not the start of a steep scaling curve.
At d=512 the same mechanism, same recipe, more capacity and more
active compute is worse than the proof, worse than the bar, and
worse than the d=256 dense control. It does not establish that MoE
is useless in general — only that this fine-grained variant, in
this harness, at these scales, does not scale. No seed-1 re-run was
done, but the gap (0.101) is larger than the proof's whole margin
(0.076), so seed noise is not a plausible rescue.

## How the run was done (Kaggle T4)

The scale leg was built for Colab but Colab T4 creation was
quota-blocked for the day (FAILED_PRECONDITION, 5 attempts), so
Thomas redirected it to Kaggle ~20:19 EST. First Kaggle attempt
died 13s in at the 30-step smoke (`TypeError: run_charlm85() got
an unexpected keyword argument 'moe'`) — it mounted the old dataset
version, which predated the MoE wiring. Root cause: the queue
processor called push-kernel.sh with `--no-dataset`, so no new
dataset version was ever created. Fixed the same evening: dataset
re-versioned from the current tree, kernel re-pushed ~21:06 EST,
and the queue processor fixed so every queued push versions the
dataset. The re-run passed its smoke (params == 28,230,099
asserted, 4.1 s/step) and finished in 3161s (~53 min), much faster
than the ~4.5h estimate — the d=512 pace on the Kaggle T4 was 4.1
s/step, not the 10.4 s/step the LR probe measured. Kernel:
`charlesblob/arch-comp101-wt2-d512-causal-deltanet-moe`;
runner: `kaggle/kernel-comp101-wt2-d512-causal-deltanet-moe/`.
Result JSON pulled by the 22:12 tick self-loop. Quota: 8.27h left
before this run, ~4h after (the failed attempt burned seconds).

## Design (as implemented)

Same as the proof: every block's dense MLP (d → 4d → d) replaced
by FineGrainedMoE: N=8 routed experts (d → d → d) + 1 shared expert
(d → 2d → d), top-k=2 routing with renormalised weights,
Switch-style load-balancing aux loss (aux_coef 0.01, added to the
training CE only; eval is pure CE). TTT block stays DeltaNet, stack
column untouched, lattice wrap under `--lattice`. Flag `--moe`.
At d=512 the defaults give expert_hidden 512, shared_hidden 1024.
AdamW lr 5e-3, warmup 100, 1500 steps, seed 0, batch 64, WT2,
`--lattice --causal-ttt --ttt-deltanet --moe`, TF32 off.
