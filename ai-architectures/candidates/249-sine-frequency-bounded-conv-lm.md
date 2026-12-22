# Candidate 249 — Learnable sine frequency bounded conv LM

> Design Dec 14, 2026, during 246 screen. Design only —
> nothing launched. 247/248 queued ahead.
> Evidence: 243 sine cand=sin(v) SCREEN PASS, best
> screen in run (5.5683/5.5213, gap vs tanh +1.0778
> seq256; softsign loses — periodicity pays). But
> frequency was fixed at 1 for every channel/block
> while v RMS ran 1.83-2.90 with 39-61% |v|>pi/2:
> channels sit at very different phases of the same
> fixed sine. Per-channel frequency is the untested
> degree of freedom inside the winning mechanism.

## Hypothesis (one line)

cand=sin(w_c * v) with per-channel learnable w init
exactly 1 (6L d168 bounded trunk, +1,008 params)
beats exact 243 fixed-frequency sine by >0.2 at
seq256, because channels can tune their period to
their v scale instead of sharing one fixed period.

## Why this is different

- Not 243 rerun: (c) IS exact 243; gap isolates
  frequency learning at near-matched params.
- Not 226 spline / 233 spline-gate: shape stays
  periodic sine; only its period per channel moves.
  No basis, no gate change (233: shape is
  candidate-path only — this stays on that path).
- Not 237 maxout / 234 interpolation / 238
  LayerScale: no candidate competition, residual or
  damping change; w init 1 = exact 243 at step 0.
- Closed axes avoided: no state, table, sharing,
  attention, kernel, depth or norm change.

## Architecture sketch

6L bounded gated k2 d168 pre-LN, gate sigmoid bias
+1, no pos emb, tied head, exact 243 trunk.
(b) w per block per channel (6x168=1,008), init 1.0,
cand=sin(w*v), w unconstrained (sign flips are phase
flips, logged), total 876,456 (+0.12% vs 875,448,
same overhead class as 238). Record exact at impl.
Screen lr 5e-3 (w same lr, no separate group —
recorded pre-leg), warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) learnable-frequency sine primary d168.
- (c) exact 243 sine DECISIVE (w fixed 1, 875,448;
  expect 5.5683/5.5213); gap (c)-(b) > 0.2 seq256
  isolates frequency learning. Note (c) already
  beats both bars, so bars are not the test here —
  the gap is.
- (d) frozen random frequency: w drawn log-uniform
  [0.5, 2.0] per channel (seeded, recorded pre-leg),
  never trained, same params; (d) tying (b) means
  frequency DIVERSITY, not learning, is the lever;
  (d) tying (c) means diversity alone buys nothing.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: w mean/std/min/max per block, frac
|w-1|>0.1, sign flips, v RMS, w*v RMS, frac
|w*v|>pi/2, cos-dead frac, cand abs, gate sat,
stream RMS, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst
miss <=0.15) proof-eligible; gap>0.2 miss>0.15
LOCATED; gap <=0.2 KILLED (fixed frequency stands;
243 proof shape unchanged).
Leak gate: causal padding (1,0), future-swap diff
0.0 b/c/d both seq, future-tap leaky must FAIL.
Grad probe: w grad nonzero every block in (b),
exactly 0 / absent in (c)/(d), value+gate grad
nonzero, init trunk b=c=d bit-identical and fwd
b==c exact at init (w=1), fwd d vs c > 0, RF lag6
live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first (w
compounds sine gradient oscillation, Dec 11),
second seed if within ~0.15, queued behind
Q-proof-243; PASS merges into sine proof shape —
driver/Thomas decides, not launched here.

## Pre-train stability review (Dec 11 rule)

No state; risks are w runaway (period collapse,
cos-dead channels) compounding lr 5e-3 near peak
on longer horizons — w stats + cos-dead logged,
fail-fast non-finite, bounded cand (|sin|<=1
regardless of w) + pre-LN + clip 1.0. Proof/16k
lr probe past risk point mandatory; do not assume
screen w trajectory transfers to 16k horizon.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, frequency
  learning does not pay; fixed sine stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
