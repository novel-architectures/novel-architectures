# Matrix 27 — 85 (hybrid) — 86 (param-matched rematch) — 87 (balanced stack)

> Matrix 27 designed Nov 19, 2026 on the 81 findings. This section
> covers candidates 85, 86 and 87. Matrix 27 is now complete:
> 85 PASS, 86 PASS, 87 KILLED as an LM improvement.

## Candidate 85 — 81 + TTT Hybrid: PASS (new all-rounder + new LM crown)

**Verdict: PASS.** Joint passes the full 59 falsifier AND WT2 val
ppl 2.26 (bar ≤ 3.50) AND stack ablation 4.43× (bar ≥ 2×). The
hybrid replaces 81 as the base for Matrix 28 — and it beats
TRM+TTT on WT2 (2.26 vs 2.86), taking the run's LM crown too.

### Build

- `prototypes/torch_lab/comp85.py`: Comp68Model + trm_ttt's exact
  `TTTFastWeightLayer` (chunk=16) in a `Block` after the two TwoHop
  reads in the recall column. 81's recall column is a verbatim
  prefix; the TTT block's params draw after the 81 weights under
  the same seed, so the comparison to 81 is clean. TTT ablation
  bypasses the block (recall column == 81's). LM head reads
  `ln_recall(h_r) + ln_stack(h_s)`, the sum the 81 WT2 probe used.
- `train_comp85_joint.py`: 81 joint verbatim + TTT params owned by
  mqar in the gradient assembly; the read ablation also bypasses
  TTT, so dissociation_read tests the whole recall column.
  Checkpoint prefix `comp85-joint`.
- `train_comp85_charlm.py`: 81 charlm verbatim + TTT; logits via
  `model.charlm_logits`.
- Params recorded BEFORE running: joint d=64 218,281; WT2 d=128
  1,025,450 (TTT block 148,609) — both under the 1.1M ceiling.

### Joint headline (59 falsifier verbatim)

2000 steps, seed 1, d=64, local CPU, 3166.7 s, resumed_from null.
rcopy 100%, MQAR 89.77%, parity 100% at 16/32/64, sweep 61.94% at
64 pairs (34.53% at 128). Family PASS, sweep PASS-HOLDS-40-AT-64,
parity PASS-100-AT-16-32-64. All three dissociations clean (read
ablation MQAR 89.77 → 1.45%; stack ablation rcopy 100 → 6.41%;
register ablation parity 100 → 48.59%). vs 81's seed-1 joint:
MQAR +0.5, sweep-64 +0.3 — the TTT layer costs the joint nothing.
Smoke first: 200 steps seed 0, 318.3 s, smoke_pass TRUE (rcopy
49.9%, MQAR 79.2%, parity 100%). Result:
`results/torch-comp85-joint-seed1.json`.

Seed-2 replication (recorded Nov 20, 2026 ~15:12 EST self-loop):
2000 steps, seed 2, d=64, local CPU, 1535.1 s, resumed_from 1000
(self-loop restarts 13:42/14:12/14:42 EST — log stalls on slow CPU
steps, checkpoint resume each time; finished cleanly). rcopy 100%,
MQAR 91.70%, parity 100% at 16/32/64, sweep 62.17% at 64 pairs
(35.03% at 128). Family PASS, sweep PASS-HOLDS-40-AT-64, parity
PASS-100-AT-16-32-64. Dissociations clean (read ablation MQAR
91.70 → 1.33%; stack ablation rcopy 100 → 5.93%; register ablation
parity 100 → 48.59%). vs seed 1: MQAR +1.9 pts. The joint guard now
holds on TWO seeds — unlike 68-joint, 85 is not init-dependent.
Result: `results/torch-comp85-joint-seed2.json`.

### WT2 probe (same eval as the 81 probe)

1500 steps, seed 0, d=128, Kaggle T4, TF32 off, 1847.2 s. Val ppl
**2.264** / test **2.337** — beats 81 (4.690/4.886) by ~2× and beats
TRM+TTT (2.862/2.935). Stack-ablated val ppl 10.03, **4.43×**
intact — the stack is still load-bearing in the hybrid. Stack
diag on val: mean depth 38.8/29.8, push 36.1%/29.7%, pop
5.8%/6.5% (vs 81's ~0.1% pops — the hybrid actually pops on
text). Kernel `kaggle/kernel-comp85-wt2-d128`
(charlesblob/arch-comp85-wt2-d128, v1; queued ~28 min, ran
~32 min). Result: `results/torch-comp85-charlm-d128-wt2.json`.

### Reading

The gains are more than additive in the hoped direction: the
hybrid beats BOTH parents on WT2 instead of landing between them.
The stack and the fast weights do not interfere — they compose.
The joint half is unchanged from 81 (within half a point), so the
LM gain is pure composition, not a trade against exact memory.

## Candidate 86 — Param-Matched 81 Rematch: PASS (81 beats the transformer at equal params)

**Verdict: PASS.** WT2 val ppl 4.855 (bar < 8.847) AND stack ablation
5.17× (bar ≥ 2×) AND the joint guard holds the full 59 falsifier.
81's WT2 win over the transformer is a mechanism win, not a width
win — the claim hardens, and every later comparison is made at
matched params by default. 85 (2.26) keeps the LM crown; 86 is the
fairness proof, not a new crown.

### Build

- `prototypes/torch_lab/train_comp86_charlm.py`: the 81 charlm
  trainer verbatim, model name comp86, d parameterised. No other
  change — same adaptation (recall + stack columns in parallel,
  summed normalized states through the model's own vocab head, plain
  LM loss only, tau cosine 1.0 → 0.1, eval tau 0.1).
- d_shrunk = **110**, set from the param count BEFORE running: the
  WT2 model (vocab 1153) at d=110 has **692,953** params, 99.98% of
  the transformer's 693,121 — inside the ±1% bar. The matrix spec's
  d=112 estimate would have landed 712,361 (+2.8%), OUTSIDE the bar,
  so d=110 is the shrink (d=108 would be 673,801, −2.8%). Push_dim
  stays 16; only d shrinks. Joint model at d=110 (vocab 64) has
  452,284 params.
- Smokes passed first: joint smoke 200 steps seed 0, d=110, local
  CPU, 378.3 s, smoke_pass TRUE (rcopy 87.2%, MQAR 80.0%, parity
  100%); WT2 dry run 5 steps d=110 CPU, 70.0 s, finite loss 5.89,
  params confirmed 692,953. Results:
  `results/torch-comp81-joint-d110-s200.json` (seed 0 is falsy, so
  no -seed0 suffix — same naming quirk as 81) and
  `results/torch-comp86-charlm-d110-s5-wt2.json`.

### Joint guard (59 falsifier verbatim, reuses train_comp81_joint.py at d=110)

2000 steps, seed 1, d=110, local CPU, 3713.9 s, resumed_from null
(clean run, no restart). rcopy **100%**, MQAR **91.29%**, parity
**100%** at 16/32/64, sweep **62.55%** at 64 pairs (35.23% at 128).
Family PASS, sweep PASS-HOLDS-40-AT-64, parity
PASS-100-AT-16-32-64. All three dissociations clean (read ablation
MQAR 91.29 → 1.41%; stack ablation rcopy 100 → 6.12%; register
ablation parity 100 → 48.59%). Mean stack depth 1.92. The mechanism
survives the shrink: vs 81's seed-1 d=128 joint, MQAR +2.05 pts
(91.29 vs 89.24), sweep-64 +0.9 — the narrower model is, if
anything, slightly stronger on the joint legs. Result:
`results/torch-comp81-joint-d110-seed1.json`.

### WT2 probe (same eval as the 81 probe)

1500 steps, seed 0, d=110, Kaggle T4, TF32 off, 2151.1 s. Val ppl
**4.855** / test **5.049** — beats the transformer (8.847 / 8.946)
at equal params (692,953 vs 693,121), and only 3.5% worse than 81
at d=128 (4.690 / 4.886) despite 26% fewer params. Stack-ablated
val ppl 25.09, **5.17×** intact — the stack is still load-bearing
at the shrunk width. Stack diag on val: mean depth 70.6/62.1, push
55.8%/51.6%, pop 0.7%/3.1% — still a growing memory that barely
pops, same shape as 81's (depth 68/57, pop ~0.1%). Kernel
`kaggle/kernel-comp86-wt2-d128` (charlesblob/arch-comp86-wt2-d128,
v1; queued ~2 min, ran ~38 min). GPU smoke 30 steps passed first
(loss 3.31, val ppl 13.73). Result:
`results/torch-comp86-charlm-d110-wt2.json`.

### Reading

The width was not doing the work. Shrinking 81 by 26% costs 0.17
ppl (4.69 → 4.86) and the win over the transformer survives with
room to spare (4.86 vs 8.85). The joint legs even improved slightly
at the narrower width (MQAR 91.29 vs 89.24), so the shrink cost the
mechanism nothing on exact tasks and almost nothing on text. The
remaining gap to 85 (2.26) and TRM+TTT (2.86) is the TTT layer, not
params — 86 closes the fairness question, 85 holds the crown.

## Candidate 87 — Balanced Stack: KILLED as an LM improvement

**Verdict: KILLED as an LM improvement.** The balance fix worked
and the LM still lost — the stack is balanced on text now, but
val ppl is slightly worse than 81 in both runs. Not a weakened
pass (that needs ppl < 4.69 with depth/pop missing — the opposite
of what happened).

### Build

- `prototypes/torch_lab/train_comp87_charlm.py`: the 81 charlm
  trainer + depth budget (λ_depth=0.1 · mean(max(0, depth−16)/16),
  zero while depth ≤ 16) + push cost (λ_push=0.01 · mean(push
  rate)), charlm-only. The terms are rebuilt differentiably from
  each stack mixer's `last_ctrl_logits` each step (softmax at the
  current tau, depth replayed as max(0, depth + push − pop)) —
  no model change, Comp68Model unchanged, params 876,841, the
  exact 81 count. Checkpoint.py wired from the first build
  (`--resume` + `--ckpt-interval`, prefix comp87-charlm,
  `resumed_from` in the result JSON). Depth-trajectory diagnostic:
  mean end-of-seq depth per 200-step window.
- Joint legs inherited from 81 (passed both seeds d=64/d=128),
  NOT re-run — the pressures never touch joint steps.
- Smokes passed first: joint smoke 200 steps seed 0 d=128 (81
  trainer verbatim), 389.8 s local CPU, smoke_pass TRUE (rcopy
  81.5%, MQAR 78.5%, parity 100%); WT2 dry run 5 steps d=128 CPU,
  31.8 s, finite loss 5.68, depth diagnostics printing (depth
  term already live at 0.029 by step 5). Results:
  `results/torch-comp81-joint-d128-s200.json` and
  `results/torch-comp87-charlm-d128-s5-wt2.json`. (First joint
  smoke attempt died ~step 100 when the agent service restarted
  mid-run; re-ran clean under systemd-run --scope.)

### WT2 probe — full λ (kernel v1)

1500 steps, seed 0, d=128, Kaggle T4, TF32 off, 2030.7 s,
resumed_from null. Val ppl **4.779** / test **4.949** (81: 4.690 /
4.886) — misses the ≤ 4.69 bar by 1.9%. But every balance bar
passes: mean depth 16.96 / 2.46 (bar ≤ 32), push 29.8% / 21.4%
(bar ≥ 10%), pop 16.8% / 23.0% (bar ≥ 5%, vs 81's ~0.1%).
Depth trajectory (layers averaged): 7.5 @200, 8.67 @400, 8.9
@600, 9.01 @800, 9.11 @1000, 9.25 @1200, 9.41 @1400, 9.61 @1500 —
falls fast and holds ≤ 32 from step 200 on. Stack-ablated val
ppl 17.68, **3.70×** intact (bar ≥ 2×) — the balanced stack is
still load-bearing. GPU smoke 30 steps passed first (loss 3.20,
val ppl 12.90). Kernel `kaggle/kernel-comp87-wt2-d128`
(charlesblob/arch-comp87-wt2-d128, v1). Result:
`results/torch-comp87-charlm-d128-wt2.json`.

### WT2 probe — halved remedy (kernel v2, the ONE re-run)

Per the spec, one halving of each λ (0.05 / 0.005) and one re-run
— not repeated tuning. Val ppl **4.770** / test **4.939** —
barely moves (+0.01 vs full-λ, still +1.7% vs 81), so halving
does not recover the LM. Balance bars still pass: depth 19.57 /
13.38, push 30.8% / 27.1%, pop 15.7% / 17.3%; trajectory 8.97
@200, 11.52 @600, 14.2 @1000, 16.26 @1500 — deeper than full-λ
(the budget binds less) but ≤ 32 throughout. Ablation 17.78,
**3.73×**. 2089.8 s, resumed_from null. Kernel v2. Result:
`results/torch-comp87-charlm-d128-wt2-halved.json`.

### Reading

The growing memory was never the bottleneck — the LM loss
simply does not need a balanced stack. The controller learns to
pop the moment popping is priced (pop 0.1% → ~20% under either
λ, depth 68 → ~10-16), and the balanced stack stays
load-bearing (3.7× ablation), but the LM pays a small tax for
the balance either way and halving the tax does not buy the ppl
back. The next attempt at a better text stack must change the
SUPERVISION on text, not the pressures. 85 (2.26) keeps the LM
crown by a wide margin; 87's balanced stack is a mechanism
result, not an LM win. Matrix 27 closes: 85 PASS, 86 PASS, 87
KILLED.
