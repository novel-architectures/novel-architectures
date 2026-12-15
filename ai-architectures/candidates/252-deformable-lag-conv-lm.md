# Candidate 252 — Deformable learned-lag bounded conv LM

> Design Dec 14, 2026, during 248 screen. Design only —
> nothing launched. 249-251 queued ahead.
> Evidence: every bounded-conv winner so far reads a
> FIXED window (k2 lag6; 251 tests fixed lag84).
> 221 adaptive-RF dual-branch (dil1+dil8, per-token
> gate mix) LOCATED with gap +1.0741 — content-chosen
> receptive field pays a lot, but the branch params
> cost too much width (worst miss +1.1529). 220
> dynamic kernel located too (gap +0.3892). Nobody has
> tested the cheap form: ONE extra tap whose LAG is
> predicted per position, ~1k params total, trunk
> width untouched. Deformable sampling is that form.

## Hypothesis (one line)

214 bounded trunk d168 where each block's second tap
samples LN(x) at t-1-lag, lag in [0,15] predicted per
position from LN(x_t) (init lag~0, exact-214-like at
init), beats exact 214 fixed-lag by >0.2 at seq256,
because content-chosen lookback gets 221's RF gain
without paying branch width.

## Why this is different

- Not 221: no second branch, no dilation pair, no
  mix gate — one tap moves. Predictor is d->1 per
  block (1,014 params, +0.12%, same overhead class
  as 249); trunk stays exact d168.
- Not 220 dynamic kernel: kernel weights fixed,
  sampling POSITION moves; no kernel mixture.
- Not 251: lag is content-dependent per position,
  not a fixed long window; the two can win or die
  separately (fixed window vs chosen window).
- Not attention (216 killed): single sampled point
  per block, no softmax over positions, no QK.
- Closed axes avoided: no state, retrieval, sharing,
  norm, optimizer, table or candidate-shape change.

## Architecture sketch

6L bounded gated k2 d168 pre-LN, cand=tanh(v), gate
sigmoid bias +1, no pos emb, tied head — exact 214
trunk. Per block: lag = 15*sigmoid(w.ln_x_t + b),
w init 0, b init -6 (lag~0.04 at init, fwd near-exact
214, diff recorded in probe). Second tap input
u2 = linear-interp(LN(x), t-1-lag) (both interp
endpoints <= t-1, causal; positions before 0 read
zero pad as in 214). Conv = W1*LN(x_t) + W0*u2 + bias,
value+gate both from the deformable tap. Total
876,462 (875,448 + 1,014; record exact at impl).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) deformable-lag primary d168.
- (c) exact 214 fixed-lag DECISIVE (875,448; expect
  5.9895/6.5991); gap (c)-(b) > 0.2 seq256 isolates
  learned lag at near-matched params.
- (d) rolled-lag: (b) shape/init, predicted lag
  sequence rolled by T//2 positions (same lag
  distribution, wrong content alignment); (d) tying
  (b) means lag DIVERSITY, not content choice, pays;
  (d) tying (c) means diversity alone buys nothing.
- (e) standing H-Net control in-screen — bars
  mean(e)-0.5 (expected 5.7737/6.4980).
Diagnostics: lag mean/std/max + frac lag>4 per
block, lag-vs-position bucket means, gate mean/sat,
cand abs/sat, stream RMS, buckets. Lag staying ~0
everywhere = mechanism did not engage, say so in
verdict even if numbers pass.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (fixed lag stands; 221's gain was
branch capacity, not RF choice).
Leak gate: interp endpoints <= t-1 asserted, future-
swap diff 0.0 b/c/d both seq, future-lag leaky
(lag signed, sample t+1) must FAIL.
Grad probe: lag-predictor grad nonzero every block
in (b) (interp grad path), value+gate grad nonzero,
init trunk b=c=d bit-identical, fwd b vs c small
(recorded, lag~0.04), RF: lag forced 15 in probe ->
input-grad live at lag96, exactly 0 at lag97.
Proof only on PASS/near-miss, lr probe first (lag
predictor + interp grads compound, Dec 11), second
seed if within ~0.15; driver/Thomas decides, not
launched here.

## Pre-train stability review (Dec 11 rule)

No state; risks are lag saturation at 15 (sigmoid
dead zone, predictor grad vanishes) and interp grad
splitting across two positions — lag stats logged,
bounded cand + pre-LN + clip 1.0, fail-fast
non-finite, init at exact-214 operating point.
Proof/16k lr probe past risk point on exact
schedule first; do not assume screen lag trajectory
transfers to 16k horizon.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, learned lag does
  not pay at screen scale; fixed window stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
