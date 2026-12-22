# Scaling law for comp101 — fit and d=512 12k prediction

Date: 2026-11-25. Author: Cosmo (subagent). Predictor: `scripts/scaling-law.py`.

## What was fit

Kaplan/Chinchilla-style power law on clean, leak-free, causal base-comp101
char-LM runs (lattice + causal DeltaNet TTT). All vals are tau-0.1 final
eval. Leaky runs (val ~1.2, non-causal trm_ttt ~2.7-3.0) excluded. The
d=512 chunk-1 tau-0.1 val (8.12) is a tau-mismatch artifact and was excluded;
its matched-tau val (3.328 at tau 0.868) is used only as a check.

Fit points (L = ln val ppl, N = params, D = tokens = steps x batch 64 x seq):

| config | N | D | val | L |
|---|---|---|---|---|
| d128 200st WT2 | 1,196,074 | 1,638,400 | 6.509 | 1.873 |
| d128 500st WT2 | 1,196,074 | 4,096,000 | 4.612 | 1.529 |
| d128 1500st WT2 | 1,196,074 | 12,288,000 | 3.942 | 1.372 |
| d128 3000st WT2 | 1,196,074 | 24,576,000 | 3.828 | 1.342 |
| d192 3000st WT2 | 2,251,882 | 24,576,000 | 3.725 | 1.315 |
| d256 3000st WT2 | 3,635,370 | 24,576,000 | 3.732 | 1.317 |
| d512 500st WT103 lr2e-3 | 16,397,497 | 16,384,000 | 3.826 | 1.342 |

## Fitted laws

Chinchilla: `L(N,D) = E + A/N^alpha + B/D^beta`
- E=1.2760, A=1.0e8, alpha=1.594, B=8.3e5, beta=0.991. Fit RMSE 0.0047 in L
  (~0.5% in ppl). Leave-one-out RMSE 0.011 in L, max err 0.018. Non-embedding
  N gives essentially identical parameters (E=1.276, alpha=1.609, beta=0.993).
- Token law at d=128: `L = 1.3033 + 1.267e6 / D^1.0213`, RMSE 0.0028.
- Compute law (L vs C=6ND): RMSE 0.016, worse — compute alone does not
  capture it (width saturates; a 16M-param model at 500 steps is undertrained
  for its size).

Width saturates: at 3000 steps, d128->d192 improves L by 0.027; d192->d256
is flat (+0.002). Treat the width benefit as capped at ~0.027 in L.

## Prediction: d=512, 12000 steps (N=16,397,497, D=393,216,000 tokens)

| model | predicted val ppl |
|---|---|
| Chinchilla (total N) | 3.59 |
| Chinchilla (non-emb N) | 3.59 |
| Token law + width corr | 3.59 |
| Token law (no width corr) | 3.69 |
| Compute law | 3.68 |

Consensus ~3.6. This is MORE PESSIMISTIC than the earlier rough estimate
(~2.5-3.0, and the original 2.1-2.3).

## Why the law is probably too pessimistic (read this)

The law's floor is E -> ppl 3.58. But the chunk-1 matched-tau val is ALREADY
3.328 at D=98M tokens -- below the law's floor. That means the model, at its
training tau, has already beaten what the law says is the best possible
tau-0.1 val. The law cannot see tau-adaptation: every fit point annealed tau
to 0.1 over a SHORT schedule (500-3000 steps), so each spent little time
training at low tau. The 12k run spends ~3000+ steps at tau < 0.3, so it
should adapt to low tau better than any fit point did. The train loss is also
still falling steadily (1.230 at step 3000 -> 1.159 at step 4750), which says
the model has not plateaued, contradicting the law's near-floor.

Realistic range for the finished run: ~3.0-3.6, central ~3.3. The scaling
law (~3.59) is the pessimistic bound; the matched-tau / train-loss trajectory
(~2.9-3.3) is the optimistic bound. The earlier ~2.5-3.0 estimate is probably
too optimistic; ~3.59 is probably too pessimistic.

Implication: the finished run will likely land ABOVE the 2.6 kill bar and
above sub-3.0, but well below the 3.828 best-clean bar. That is a solid
improvement, not a breakthrough. The kill rule (>2.6) was set from the
optimistic estimate; whether it still applies is Thomas's call, not the law's.

## Validation: MoE (the delta method can be optimistic)

MoE beat dense comp101 by 0.076 at d=256/1500st (3.782 vs 3.858). The delta
method predicted MoE at d=512/1500st would be 3.770. Actual: 3.883 -- the
edge vanished, and MoE landed exactly on the direct comp101 law (3.876).
Lesson: a candidate's small-scale edge over comp101 is NOT guaranteed to
persist at scale. The delta prediction is a best case. When it is much better
than the direct comp101 law at the target, treat it as fragile. The predictor
prints a warning in that case, and a scale-gate readout against the bars
(3.828 best clean / 3.0 sub-3.0 / ~2.0 bar).

## Predictor: scripts/scaling-law.py

- `python3 scripts/scaling-law.py --d 512 --steps 12000 --seq-len 512`
  predicts comp101 itself at a target size/steps.
- `python3 scripts/scaling-law.py --candidate-d 128 --candidate-steps 1500
  --candidate-seq-len 128 --candidate-val 3.90 --d 512 --steps 12000
  --seq-len 512` predicts a new candidate by the delta method (assumes it
  scales like comp101 from its own small-run val).
- Batch defaults to 64; override with --batch. Vocab defaults to 5008
  (WT103); use --vocab 1153 for WT2, or --params to pass N directly.
- It prints the scale gate (STRONG / PROMISING / MARGINAL / DO NOT SCALE)
  implementing the standing rule (Thomas, Nov 25 ~22:20): only scale
  EXTREMELY promising candidates -- a large run needs a small proof test
  that clearly beats the bar AND a scaling-law prediction of a strong result.

## Limits (when to still run the real thing)

- Extrapolation: the fit spans D=1.6M-24.6M tokens. D=393M is a 16x
  extrapolation; out there the prediction is mostly the law's floor.
- Tau: the law is fit to tau-0.1 evals of short-anneal runs. A run with a
  much longer low-tau phase can beat it; the law cannot see that.
- Same-architecture assumption: the delta method assumes the candidate scales
  like comp101. A genuinely different mechanism (different exponents, a phase
  change, emergence at scale) will not follow this law.
- LR/schedule and dataset are not modeled. A different LR, schedule, or
  dataset needs its own fit.
- A prediction is not a measurement. For the paper, a real large run is still
  needed to confirm. Use the law to SKIP a large run when the prediction is
  clearly bad; when it is borderline, run the real thing.
