# Candidate 238 — LayerScale residual + bounded gated conv LM

> Design batch 238–239, Dec 14, 2026, during 235 screen.
> Design only — nothing launched. 236/237 queued ahead.
> Evidence: 234 showed additive stream growth is
> load-bearing (interpolation capping it lost 0.52);
> 224 alpha front-loaded across shared iterations.
> Per-channel learnable residual scale (LayerScale)
> on the unshared 214 trunk has never been tested:
> each channel learns how fast its stream accumulates
> instead of the gate alone deciding.

## Hypothesis (one line)

A 6L bounded gated k2 trunk with per-channel
LayerScale lambda (init 0.1, x + lambda*gate*tanh(v))
beats the same trunk without it by >0.2 at seq256,
because small-init residual scaling lets blocks grow
into the stream at learned per-channel rates instead
of full-strength updates from step 0.

## Why this is different

- Not 234 interpolation: stream stays additive and
  unbounded; lambda scales the branch, never replaces
  the carry term. (1-g)*x is absent.
- Not 224 shared-iteration alpha: unshared blocks,
  per-channel vector not per-iteration scalar, no
  weight sharing.
- Not 233/226 shape: gate and candidate unchanged;
  the residual branch gain is the variable.
- Closed axes avoided: no tables, state, retrieval,
  sharing, attention, depth, kernel change.

## Architecture sketch

Params near (e) 875,120, exact asserted, recorded at
impl: 6L bounded gated k2 trunk d168 (875,448) plus
6xd lambda vectors = 876,456 at d168 (or d167
867,231 if impl prefers b <= c; record choice pre-leg,
init lambda 0.1 all channels). Pre-LN, cand tanh,
gate sigmoid bias +1, no pos emb, tied head.
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) LayerScale primary, lambda init 0.1 learnable.
- (c) no-scale DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates residual scaling.
- (d) lambda frozen at 0.1 (identical params/init to
  (b), lambda not trained): (d) tying (b) means
  small-init branch damping, not learned per-channel
  rates, is the lever. Record lambda drift in (b).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: lambda mean/min/max per block, branch
norm ratio, gate/cand sat, stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (214 residual algebra stands as-is).
Leak gate: causal padding (1,0), future-swap diff 0.0
b/c/d both seq, future-tap leaky must FAIL. Grad
probe: lambda grad nonzero every block in (b),
exactly no lambda update in (d), value+gate grad
nonzero, init b=d bit-identical, RF lag6 live /
lag7 exactly 0 (perturbation diff).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risk is lambda 0.1 under-training the trunk
at screen steps (that is the priced-in bet, (d)
measures the damping alone) or lambda exploding —
lambda stats + first-batch finite assert logged,
pre-norm + residual + clip 1.0, fail-fast. Screen lr
standing; proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, residual scaling
  adds nothing; 214 algebra stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
