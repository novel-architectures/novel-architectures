# Fine-grained MoE proof test — brief (Nov 24, 2026)

## Verdict: PASS — scale

comp101 + fine-grained MoE, d=256, 1500 steps, WT2: **val 3.7816 / test
3.9357**. Bar is 3.828 (best clean). Matched dense DeltaNet control
(same session, same recipe): val 3.8580 / test 3.9953. MoE beats the
bar by 0.046 and the control by 0.076 — a real win, but a thin one,
and NOT sub-3.0 (3.78 vs 3.0). Per the proof-test rules a pass means
scale it: d=512 scale leg launched on the Colab T4.

## The number in context

| run (1500 steps, WT2, causal) | val ppl | test ppl |
|---|---|---|
| best clean (recipe, d=128) | 3.828 | — |
| DeltaNet proof (d=128) | 3.938 | 4.100 |
| Griffin proof (d=128) | 3.935 | 4.099 |
| MARCH proof (d=128) | 3.947 | 4.094 |
| Focus proof (d=128) | 3.9735 | 4.1201 |
| DeltaNet control (d=256) | 3.8580 | 3.9953 |
| **MoE proof (d=256)** | **3.7816** | **3.9357** |

First mechanism proof to beat the bar since the recipe run, and the
first to beat its matched dense control. But the margin is thin:
0.046 over the bar is within plausible seed noise, and the
d=128→d=256 width step alone bought the control 0.080 (3.938 →
3.858). The MoE win over the control (0.076) is the same size as
that width win — so at this scale MoE is worth roughly one width
doubling, not a breakthrough. The d=512 scale leg is the real test.

## The mechanism did engage

Router diagnostics from the result JSON: expert_usage 1.0 (all 8
experts used), router_entropy 0.577, max_load 0.137 (top-1 load vs
0.125 perfectly even — balanced, no collapse onto one expert). This
is not a MARCH-style non-result: the router spread load and the
routed capacity was used.

Supporting numbers from the result JSON
(`results/torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`):
- final train loss 1.3632, eval loss 1.3302, heldout acc 0.6085
  (control: train 1.3377, eval 1.3501, acc 0.6040 — MoE's train loss
  is HIGHER than the control's yet its val is better; the extra
  capacity regularizes rather than memorizes at this scale)
- loss trajectory: 7.609 → 1.714 (250) → 1.539 (500) → 1.512 (750)
  → 1.432 (1000) → 1.380 (1250) → 1.363 (1500) — still descending
  at the end (1.380 → 1.363), not flattened like Focus, so more
  steps might help a little
- lattice diag: TTT col 3.782 vs zero 22.26, mlp 19.88, ctrl 3.987 —
  MoE beats its own control column (3.987 → 3.782)
- stack ablation 6.838 (the stack still matters: 3.78 → 6.84
  without it)
- params 7,594,195 total (2.09x dense 3,633,835), active 3,640,509
  vs dense active 3,627,669 (+0.3%) — matched active FLOPs; the
  win is capacity, not compute

## What the proof does and doesn't establish

It establishes: at d=256 / 1500 steps, replacing every block's dense
MLP with 8 small routed experts + 1 shared expert beats the matched
dense model by 0.076 val ppl with the same active compute, and beats
the 3.828 bar. It does not establish that the win grows with scale
(the margin is thin and could be seed noise — no seed-1 re-run was
done), nor any path to sub-3.0 (3.78 is still 0.78 away). The d=512
scale leg decides whether the win steepens or flattens.

## Design (as implemented)

Paper: Krajewski et al., arXiv:2402.07871 (fine-grained MoE);
DeepSeek-V3-style. Every block's dense MLP (d → 4d → d) replaced by
FineGrainedMoE: N=8 routed experts (d → d → d) + 1 shared expert
(d → 2d → d), top-k=2 routing with renormalised weights,
Switch-style load-balancing aux loss (aux_coef 0.01, added to the
training CE only; eval is pure CE). TTT block stays DeltaNet, stack
column untouched, lattice wrap under `--lattice`. Flag `--moe`.
Defaults: expert_hidden = d, shared_hidden = 2d, so the
matched-active design holds at any d (active/block = shared + k
routed = the dense MLP exactly). Routing is per-token only — no
cross-token mixing — causal by construction.

## Gates (all passed before training)

- Construction check: dense control 3,633,835 params; MoE 7,594,195;
  active 3,640,509 vs 3,627,669 (+0.3%). Verified locally Nov 24
  2026 (and re-verified for the d=512 scale leg: 28,230,099).
- Leak gate: `scripts/leak-check.py --lattice --causal-ttt
  --ttt-deltanet --moe --d 256` → PASS, worst diff 0.000e+00 (both
  cuts). Re-run Nov 24 ~19:50 EST during verdicting — no record of
  it in the proof agent's logs, so it was re-run to close the gap
  rather than claimed unverified.
- 30-step CPU smoke: finite losses (step 0 loss 7.609).
- 30-step GPU smoke on the Colab T4: asserts passed (finite loss,
  flags on, `ttt_layer == "deltanet"`, params == 7,594,195, vocab
  1153, device cuda, moe on, router diagnostics present).

## How the run was done (Colab T4)

Runner: `kaggle/run_moe_colab.py` (modelled on the Focus/Griffin
Kaggle runners). Control first (1500 steps), then MoE (1500 steps),
both d=256, WT2, seed 0, batch 64, AdamW lr 5e-3, warmup 100,
`--lattice --causal-ttt --ttt-deltanet`, TF32 off. Data: HF parquet
reconstruction, sha256-verified byte-identical to the lab copy (the
S3 URL is dead, same as Focus). The control result JSON was pulled
back as soon as it landed, so a runtime reclaim mid-MoE would cost
only the MoE run. MoE: 3698.9s (2.47 s/step); control 3603.1s
(2.40 s/step) — MoE costs ~3% more wall time at d=256. Wall clock
launch (~15:11 EST) → MoE DONE ~17:31 EST, ~2h20m for both runs.
The first poll loop was SIGTERM'd after ~99 minutes; restarted, and
5-min heartbeat polls held runtime `r-073d3f5a` for the full run
(unlike Focus's first runtime, reclaimed ~30 min in).

Getting code onto the ephemeral runtime (no upload tool): the 12
needed modules + runner tarred, base64'd, sent in chunks via
`colab.py execute` (each appended to the bundle file), decoded and
extracted on the runtime. Same method as Focus.

## Scale leg

d=512, 1500 steps, WT2, same recipe (8 experts, top-k 2, aux 0.01),
MoE only — no new dense control (the d=256 control is the
comparator; a d=512 dense control would double the cost). Expected
params 28,230,099 (verified locally). Runner:
`kaggle/run_moe_scale_colab.py`. Bars: beat 3.7816 (the proof
number) to confirm the win grows with scale; beat 3.828 again at
minimum; sub-3.0 is a breakthrough.
