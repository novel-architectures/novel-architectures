# Candidate 231 — Mixture-of-softmaxes output head LM

> Design batch 230–231, Dec 14, 2026, during 228 screen.
> Design only — nothing launched. 229/230 queued ahead.
> Evidence: 219 showed capacity placed at the INPUT
> (hashed tables) wins where trunk capacity does not.
> The output side has never been varied in 205–230:
> every arm uses a single tied-embedding softmax, whose
> log-prob matrix is rank <= d. 231 places capacity at
> the output instead — a mixture of K softmaxes breaks
> the rank bottleneck (Yang et al. MoS) at matched params.

## Hypothesis (one line)

A bounded gated trunk (214 shape, narrowed to pay for
the head) with a K=4 mixture-of-softmaxes head beats
the same trunk widened to matched params with a single
tied softmax by >0.2 at seq256, because output-rank
capacity, like 219's input capacity, buys more than
trunk width at screen scale.

## Why this is different

- Not MoE (138/217 closed): no routing of tokens to
  experts, no retrieval; every position uses all K
  softmax components, mixing weights from the hidden
  state. Capacity is in the output distribution family.
- Not 219/229 table allocation: input untouched, char
  emb only; capacity moved to the head.
- Not a wider head linear: components share the tied
  embedding matrix; extra params are K low-rank logit
  offsets + mixing projection, recorded exactly at impl.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: 6L bounded gated k2 trunk d~160 (214 block
verbatim), ln_f, head: pi = softmax(W_pi h) K=4,
logits_k = h @ E^T + U_k (V_k h) low-rank r16 offsets
per component, p = sum_k pi_k softmax(logits_k), loss
= -log p[target] computed logsumexp-stable. No pos
emb. Screen lr 5e-3, warmup 10, batch 8. Proof d=256
seq256 batch32 1500, K/r scaled only if screen passes.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) MoS K=4 head primary.
- (c) single-softmax DECISIVE: trunk widened so total
  params match (b) (214 shape d168 if exact); DECISIVE
  (c)-(b) > 0.2 seq256 isolates output-mixture capacity
  vs trunk width.
- (d) uniform-pi MoS: pi fixed 1/K, same params/init;
  gap > 0.05 expected if learned mixing matters vs
  static mixture capacity (219 capacity lesson).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: pi entropy / component usage, per-component
logit RMS, offset norm growth, gate stats, buckets.
Pi collapse to one component recorded, not tuned.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED, output-capacity axis closed. Leak
gate: head is per-position, causal padding asserted,
future-swap diff 0.0 b/c/d both seq, pooled-context
head leaky (pi from full-seq mean h) must FAIL. Grad
probe: W_pi + every U_k/V_k grad nonzero, pi grad
exactly 0 in (d) by design, RF lag6 live / lag7
exactly 0 (perturbation diff, 228 lesson). Trainer
must support mixture NLL + ppl from mean NLL exactly;
smoke anchors a 26.0342 / e 13.9129 unchanged.
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, no GPU while 204 decider runs.

## Pre-train stability review (Dec 11 rule)

No state; risk is mixture collapse / logsumexp numeric
range — stable logsumexp form asserted, pi entropy +
clip fraction logged, first-batch finite assert,
pre-norm + residual + clip 1.0, fail-fast non-finite.
Screen lr 5e-3 decaying schedule as standing; proof/
16k lr probes as standing (probe past risk point).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, output-mixture
  capacity adds nothing over trunk width.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
