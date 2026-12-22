# Candidate 244 — Depthwise-separable bounded gated conv LM

> Design batch 244–245, Dec 14, 2026, during 240 screen.
> Design only — nothing launched. 241/242/243 queued ahead.
> Evidence: trunk width binds (218/225/227/235/236), but
> every widening attempt funded width by cutting a
> mechanism (FFN, tables, embedding rank). Dense k2 conv
> costs 4d^2/block; factorizing the KERNEL into depthwise
> spatial (k2, per-channel) + pointwise channel mixing
> (1x1) costs ~2d^2/block, funding d168->~224 at matched
> params without cutting anything else. 228 factorized
> through a learned rank bottleneck and collapsed;
> separable conv has no bottleneck — full-rank pointwise.

## Hypothesis (one line)

A 6L bounded gated trunk with depthwise-k2 + pointwise
separable conv widened to d~224 beats the dense k2 d168
trunk by >0.2 at seq256 at matched params, because
spatial and channel mixing do not need to be jointly
dense and the saved params buy binding trunk width.

## Why this is different

- Not 228 low-rank: no rank bottleneck, no learned
  projection to collapse; pointwise matrix is full
  d x 2d, depthwise taps are per-channel scalars pairs.
- Not 235 k3 / 221 RF: receptive field unchanged lag6,
  kernel still k2; only the kernel's factorization.
- Not 236 FFN: pointwise mixing is inside the conv
  branch producing value+gate, not an added per-block
  MLP funded by narrowing — trunk widens instead.
- Closed axes avoided: no state, retrieval, sharing,
  attention, candidate/gate shape, table, head change.

## Architecture sketch

Params near (e) 875,120, exact asserted, recorded at
impl: 6L pre-LN, per block depthwise Conv1d(d,d,k2,
groups=d, causal pad (1,0)) then pointwise Conv1d(d,2d,
k1); cand tanh, gate sigmoid bias +1 (pointwise bias),
tied head, no pos emb. d~224 sketch: emb 1153x224 +
6*(2d^2 + 2d depthwise + biases/LN) ~871k (record
exact d with b <= (c) pre-leg). Init: depthwise taps
init so t/t-1 share matches dense init scale (record;
e.g. tap weights N(0,1) scaled, pointwise default —
assert branch RMS at init comparable to (c) in probe).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) separable primary d~224.
- (c) dense DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates separable-width vs dense allocation.
- (d) pointwise-only control: identical params/init
  to (b) as far as construction allows, depthwise
  taps replaced by fixed [0,1] identity (no t-1 tap,
  RF lag0); (d) tying (b) means width alone, not
  spatial mixing, is the lever. Record init fwd
  diff > 0.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: depthwise tap norm share t-1 vs t per
block, gate/cand sat, branch ratio, stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (dense kernel allocation stands).
Leak gate: causal padding (1,0) depthwise asserted,
future-swap diff 0.0 b/c/d both seq, future-tap
leaky (pad (0,1)) must FAIL. Grad probe: depthwise
+ pointwise value/gate grad nonzero every block,
init b=d params bit-identical where shared, fwd
diff >0, RF lag6 live / lag7 exactly 0 (b/c),
(d) RF lag0 live / lag1 exactly 0.
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risk is depthwise+pointwise init scale
compounding (product of two layers) — branch/stream
RMS asserted at init vs (c) in probe, tap-share
logged; pre-LN, bounded cand/gate, clip 1.0,
fail-fast non-finite. Screen lr standing; proof/16k
lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, separable kernel
  does not fund width better than dense allocation.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
