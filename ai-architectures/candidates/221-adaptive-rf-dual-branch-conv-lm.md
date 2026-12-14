# Candidate 221 — Adaptive-RF dual-branch gated conv LM

> Design batch 220–221, Dec 14, 2026, during 216 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 217/218/219/220 queued ahead of this.
> Evidence: 214 bounded gated k2 dil1 (RF lag 6) beat (e)
> both lengths but missed bars by +0.2158; 212 dilation
> RF-chasing hurt; 215 grouped parallel scales weak and
> uniform-without-dil1 collapsed (fine detail is load-
> bearing). 221 keeps dense FULL branches (not grouped)
> and makes receptive field per-token adaptive: a learned
> gate mixes a fine dil1 branch with a coarse dil8 branch,
> so positions that need reach get it without forcing
> every position through dilation.

## Hypothesis (one line)

Per-token gated mixing of dense full k2 dil1 and k2 dil8
conv branches beats the same two branches mixed at a fixed
0.5 by >0.2 at seq256 at matched params, because adaptive
receptive field gets dilation's reach only where useful,
avoiding 212's always-on dilation harm.

## Why this is different

- Not 215 grouped multiscale: branches are dense full-
  channel, mixing is per-token gated selection, not
  channel groups + 1x1; fine branch always present.
- Not 212 GLU dilation: dilation is one gated branch, not
  the whole stack's RF; gate can shut it per position.
- Not 214: mechanism is branch/RF selection, not bounded
  candidate gating (branches plain GELU conv+proj).

## Architecture sketch

d~144-168 screen (params near (e) 875,120, exact asserted
±20%, recorded at impl): 6 blocks pre-LN, two FULL causal
k2 conv branches dil1 (taps t-1/t) and dil8 (taps t-8/t),
each GELU + shared-or-separate 1x1 proj (record exact),
per-token scalar-or-per-channel gate sigmoid(Linear u)
from current position mixes branch outputs, residual, no
pos emb, tied head. Branch width sized at impl to match
(e). Screen lr 5e-3, warmup 10, batch 8. Proof d=256
seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) adaptive-RF gated dual-branch primary.
- (c) fixed 0.5 mix DECISIVE: gate removed/constant,
  identical branch params AND init (gate params recorded;
  widen (c) proj if needed so (c) >= (b) params);
  DECISIVE (c)-(b) > 0.2 seq-256.
- (d) gate lag-16: gate from position t-16 (same statistics,
  wrong positions, causal); gap > 0.05 expected if gate
  alignment matters (214 (d) precedent).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: gate mean/saturation per block (must not pin
to 0 or 1 everywhere — that would mean single-branch),
branch output RMS ratio, buckets.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: both branches causal padding +
gate current-position only asserted, future-swap diff 0.0
b/c/d both seq, future-tap leaky must FAIL. Grad probe:
both branches + gate grad nonzero every block, RF lag48
nonzero via dil8 stacking / lag49 exactly 0 (record exact
RF at impl). Proof only on PASS/near-miss, lr probe first,
second seed if within ~0.15, no GPU while 204 owns Thomas
Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; gate pinning to one branch (dead branch) is the
risk (log gate mean/saturation + branch RMS per block,
first-batch assert finite); pre-norm + residual + clip
1.0, fail-fast, grad probe as above. Proof/16k lr probes
as standing (probe past 2000 on exact schedule before
any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, adaptive RF adds
  nothing over fixed dual-branch mix; per-token RF
  selection closed at screen scale.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
