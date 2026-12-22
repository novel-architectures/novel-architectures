# Hyperloop proof test — brief (Nov 24, 2026)

## Verdict: FAIL — Hyperloop leg closed

comp101 + Hyperloop, d=128, 1500 steps, WT2: **val 3.9558 / test
4.1166**. Bar is 3.828 (best clean). Misses the bar by 0.13 and is
slightly worse than the DeltaNet proof at the same size (val 3.938 /
test 4.100). Hyperloop adds nothing over plain DeltaNet at this
scale. Per the proof-test rules a fail at the bar means the leg
closes — no scale leg.

## The number in context

| run (1500 steps, WT2, causal) | val ppl | test ppl |
|---|---|---|
| best clean (recipe, d=128) | 3.828 | — |
| DeltaNet proof (d=128) | 3.938 | 4.100 |
| Griffin proof (d=128) | 3.935 | 4.099 |
| MARCH proof (d=128) | 3.947 | 4.094 |
| Focus proof (d=128) | 3.9735 | 4.1201 |
| **Hyperloop proof (d=128)** | **3.9558** | **4.1166** |
| MoE proof (d=256) | 3.7816 | 3.9357 |
| kNN-LM B 40M (dead end) | 3.3934 | 3.4329 |

Hyperloop sits with the rest of the failed DeltaNet-family proofs,
all clustered 3.94–3.97 — worse than the bar, worse than the plain
d=256 causal run (3.73 val), and far from Thomas's sub-3.0 target
and worse than kNN 40M (3.39).

## The mechanism barely engaged

Hyperloop diagnostics from the result JSON: mixer offdiag 0.00836
(the learned (2,2) hyper-connection mixer is almost exactly the
identity — the two streams barely mix), stream entropy 0.693. This
is the DeepSeek audit's warning playing out in our harness: late
hyper-connection mixers go near-identity (+1.9% if removed), and
here the mixer learned essentially nothing, so the loop added
compute (one DeltaLayer run twice, weight-tied) without the
routing benefit the paper's parameter-efficiency claim rests on.
The loop itself did run (params 1,194,293 — dense DeltaNet +
exactly 10 mixer params), so this is a real negative, not a
non-result: looping + near-identity mixing does not beat plain
DeltaNet.

Supporting numbers from the result JSON
(`results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-hyperloop.json`):
- final train loss 1.3706, eval loss 1.3752, heldout acc 0.5974
  (DeltaNet proof: train ~1.37, acc 0.604 — essentially the same
  model in behaviour, as the near-identity mixer predicts)
- lattice diag: TTT col 3.956 vs zero 25.01 — the TTT column is
  doing the work, the stack ablation 5.061 vs 3.956 shows the stack
  is still load-bearing
- params 1,194,293 total, active 1,191,199 — same size as the
  DeltaNet proof (1,194,283), so this is a matched-size comparison

## What the proof does and doesn't establish

It establishes: at d=128 / 1500 steps, looping one DeltaLayer twice
weight-tied with a learned 2-stream hyper-connection mixer does not
improve on plain DeltaNet (3.956 vs 3.938), and the mixer stays
near-identity. It does not establish that Hyperloop fails at all
scales — the paper's win is parameter efficiency at 135M, and our
1.2M test may be too small for the mixer to matter — but at our
scale the mechanism contributes nothing, and the leg is closed per
the rules. The next candidate is Longhorn, the last ranked pick in
the crazy-scaling search.

## Design (as implemented)

Paper: Zeitoun et al., arXiv:2604.21254 (Hyperloop Transformers).
`HyperloopLayer` in `models.py`: one DeltaLayer looped 2x
weight-tied, with 2-stream hyper-connections mixed by a learned
(2,2) matrix once per loop. Wired through `comp85.py`,
`train_comp85_charlm.py` (`--ttt-hyperloop`), and `leak-check.py`.
TTT block stays DeltaNet-based, stack column untouched, lattice
wrap under `--lattice`. Flag `--ttt-hyperloop`.

## Gates (all passed before training)

- Construction: 1,194,293 params (dense DeltaNet + exactly 10
  mixer params). Verified locally Nov 24 2026.
- Leak gate: `scripts/leak-check.py --lattice --causal-ttt
  --ttt-deltanet --ttt-hyperloop --d 128` → PASS, worst diff
  0.000e+00 (both cuts).
- 30-step CPU smoke: finite losses (loss 4.698).
- 30-step GPU smoke on the Kaggle T4: asserts passed (finite loss,
  flags on, `ttt_layer == "hyperloop"`, params == 1,194,293,
  vocab 1153, device cuda).

## How the run was done (Kaggle T4)

Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-hyperloop`,
pushed ~23:44 EST Nov 24 via the gated queue (dataset versioned on
push — the queue processor no longer passes --no-dataset after the
Nov 24 stale-dataset fix), status RUNNING, smoke passed, COMPLETE
~00:45 EST Nov 25. Recipe: AdamW lr 5e-3, warmup 100, 1500 steps,
seed 0, batch 64, WT2, `--lattice --causal-ttt --ttt-hyperloop`,
TF32 off. 3417.6s (~57 min, 2.28 s/step). Kaggle quota was 5.11h
before the run, ~4.2h after.
