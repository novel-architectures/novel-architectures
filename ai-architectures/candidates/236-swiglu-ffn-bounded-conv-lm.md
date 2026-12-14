# Candidate 236 — SwiGLU FFN + bounded gated conv LM

> Design batch 236–237, Dec 14, 2026, during 233 screen.
> Design only — nothing launched. 234/235 queued ahead.
> Evidence: every 214-family trunk (214/219/226/230/233)
> spends its whole block budget on the k2 conv; no
> per-block feedforward/MLP branch has ever been tested
> at matched params in 205–235 (206 top-k MLP was the
> whole model, no conv trunk; 210 separable+thin MLP
> was a weak construction, not an FFN allocation test
> on the 214 shape).

## Hypothesis (one line)

A 6L bounded gated conv trunk narrowed to fund a
per-block SwiGLU FFN beats the same params spent
widening the conv-only 214 trunk by >0.2 at seq256,
because per-position channel computation (FFN) is the
missing compute axis in a trunk that only mixes
adjacent positions.

## Why this is different

- Not 206: conv trunk stays; FFN is an allocation
  question inside the winning 214 shape, not a
  sparse-activation whole model.
- Not 210: full dense k2 conv kept (no separable),
  FFN is SwiGLU with real width, not a thin MLP.
- Not 222 crosses / 223 ISTA: plain two-layer gated
  MLP, no pairwise crosses, no dictionary iteration.
- Closed axes avoided: no tables, state, retrieval,
  sharing, attention, output-head change.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: 6L, each block = bounded gated k2 conv
(cand tanh, gate sigmoid bias +1, pre-LN, residual)
at d~144, then SwiGLU FFN (pre-LN, hidden ~192,
silu-gated, residual). No pos emb, tied head.
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) conv+SwiGLU primary.
- (c) conv-only DECISIVE: 214 shape widened to matched
  params (d168, 875,448 if exact); gap (c)-(b) > 0.2
  seq256 isolates FFN allocation vs conv width.
- (d) FFN-shuffled: FFN hidden units permuted in
  forward (fixed per-block perm, init identical to
  (b)); tying (b) means FFN capacity, not learned
  unit identity, is the lever. Record degeneracy
  check at impl (init forward diff > 0.01 required,
  226/233 lesson — permute gate/up rows jointly so
  the function actually changes).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: FFN gate saturation, branch norm ratio
conv vs FFN per block, gate/cand sat vs (c), buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (conv width beats FFN allocation;
214 shape stands). Leak gate: causal padding
asserted, future-swap diff 0.0 b/c/d both seq,
future-tap leaky conv must FAIL. Grad probe: FFN
gate/up/down grad nonzero every block, init b=d
params, shuffled forward diff > 0.01, RF lag6 live /
lag7 exactly 0 (perturbation diff).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are FFN branch norm growth swamping
the conv residual + silu gate saturation — pre-LN on
both branches, branch-ratio + gate-sat logged,
first-batch finite assert, clip 1.0, fail-fast.
Proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, FFN allocation
  adds nothing over conv width.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
