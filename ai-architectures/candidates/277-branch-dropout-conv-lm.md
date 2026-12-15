# Candidate 277 — Branch dropout bounded conv LM

> Design Dec 15, 2026 ~06:20 EST during 263 DeltaNet proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 264-276; driver dispatches.
> Evidence: regularization tried so far is input-side
> (259 mask, 261/262 embedding axes, 265 mixup queued,
> 242 stochastic depth = whole-block skip). Plain
> feature dropout on the branch output — the oldest
> regularizer in the book — has no dedicated candidate
> in this run. Proof trunk is underfit (train/val gap
> small), so this is a fair test of whether dropout
> helps or taxes at 1500 steps, not a screen artifact.

## Hypothesis (one line)

Exact 214-form trunk d256 with inverted dropout
p=0.1 on each block's branch output (train only)
beats exact trunk without dropout by >0.1 val ppl at
proof scale, because co-adaptation across the 6 gated
branches is a real cost even at 1500 steps.

## Why different / closed axes avoided

Not 242 (per-feature branch dropout, not whole-block
stochastic depth), not 259/261 (no input corruption,
targets and embeddings clean), not 260 EMA (no weight
averaging), not architecture (same params, same RF).
Dropout RNG seeded per step so arms see matched mask
streams where shapes allow; eval deterministic.

## Expected proof-scale behaviour

Judged at proof scale d256/1500 (PROTOCOL-V3.md):
PASS = gap (c)-(b) > 0.1 AND (d) embedding-dropout
control (same p, dropout on input embedding output
instead of branch) worse than (b) by >0.02 — (d)
tying means any dropout placement works and branch
placement is not the lever. Diagnostics: realized
drop rate, train/val gap vs (c) (dropout should widen
train loss, narrow gap), branch ratio, bucket CE.

## Arms

- (b) branch-dropout primary, exact 214-form d256,
  1,874,688 params, p=0.1 inverted, train only.
- (c) DECISIVE exact 214-form trunk d256, no dropout
  (anchor val ~3.8418 @2.5e-3).
- (d) embedding-dropout control: (b) params/init,
  p=0.1 on embedding output only, branches clean.
Leak: dropout is position-local, future-swap 0.0
b/c/d in eval; leaky control (future-shifted branch)
must FAIL. Probe: realized drop rate ~0.1 train,
0 eval, grad nonzero all blocks, init b=c=d
bit-identical (same width/shape), RF lag6 live/lag7 0.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first on (b) (Dec 11: dropout changes effective lr
tolerance — probe on exact schedule, clip 1.0,
fail-fast; do not assume (c)'s lr transfers).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue
(no p sweep), dropout axis closed for this run.

## Result (fill in only after running it)
