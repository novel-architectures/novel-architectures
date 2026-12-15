# Candidate 251 — Large-kernel depthwise bounded conv LM

> Design Dec 14, 2026, during 248 screen. Design only —
> nothing launched. 249/250 queued ahead.
> Evidence: 244 depthwise-separable k2 near-miss
> (5.8518/6.3833, gap +0.2158 vs dense d168, worst
> miss +0.0781) — separable factorization funds width
> d168->d224 and the spatial tap is load-bearing
> ((d) pointwise-only collapsed 11.97/11.70). But k2
> depthwise RF is still lag6, same as dense. 235 k3
> dense KILLED because dense taps cost width; depthwise
> taps cost almost nothing (15d vs 2d per block), so
> long RF is nearly free in the separable form and has
> never been tested. Long-context state axes all died
> (211/225/227) — this is not state, just a wider
> finite window bought at depthwise prices.

## Hypothesis (one line)

244's separable trunk with depthwise kernel k15
instead of k2 (d221, RF lag84 vs lag6) beats exact
244 (separable k2 d224) by >0.2 at seq256 at matched
params, because depthwise long taps buy real context
the k2 trunk cannot see, at ~zero width cost.

## Why this is different

- Not 235 k3: dense k3 paid width d168->d140 and
  died; depthwise k15 pays d224->d221. The variable
  is RF at fixed width, which 235 could not isolate.
- Not 215 grouped multiscale / 221 dual-branch dil:
  one uniform long depthwise kernel, no dilation
  groups, no branch gate. 221 located (gap +1.0741)
  says RF diversity pays something; 251 asks if plain
  long RF in the winning separable form pays more.
- Not 213 pool-U-Net / 227 Legendre / 225 reservoir:
  no hierarchy, no state, finite exact window.
- Not 250: cand stays tanh; kernel length is the
  only variable vs exact 244. Sine stacking is a
  later composition only if both pay separately.
- Closed axes avoided: no state, retrieval, sharing,
  attention, norm, optimizer or table change.

## Architecture sketch

6L separable bounded gated trunk: pre-LN, depthwise
k15 causal (pad 14,0) + pointwise 1x1 to 2d, cand=
tanh(v), gate sigmoid bias +1, no pos emb, tied head.
d221, params 866,541 (emb 1153x221 + 6 blocks;
record exact at impl; (c) 868,896, so (b) carries
-0.27% params — gap cannot be a param edge).
Table-free, 244 verbatim except kernel length and
the d221 width funding it. Screen lr 5e-3, warmup
10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) separable k15 primary d221.
- (c) exact 244 separable k2 DECISIVE (d224,
  868,896; expect 5.8518/6.3833); gap (c)-(b) > 0.2
  seq256 isolates kernel length at matched params.
- (d) tap-shuffled k15: depthwise tap order permuted
  per channel (seeded, recorded pre-leg), same
  params/init distribution; (d) tying (b) means tap
  IDENTITY/order does not matter, only window size;
  (d) tying (c) means long window alone buys nothing
  without learned tap placement.
- (e) standing H-Net control in-screen — bars
  mean(e)-0.5 (expected 5.7737/6.4980).
Diagnostics: depthwise tap norm share by lag
(0/1/2-4/5-8/9-14 buckets) per block, gate mean/sat,
cand abs/sat, stream RMS, buckets. Tap share
collapsing to lag0-1 = mechanism did not engage,
say so in verdict even if numbers pass.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (k2 separable stands, RF length is
not the lever at screen scale).
Leak gate: causal padding (14,0), future-swap diff
0.0 b/c/d both seq, centered-kernel leaky must FAIL.
Grad probe: depthwise tap grad nonzero at lag14 and
lag0 every block, pointwise value+gate grad nonzero,
init b/d shared bit-identical, RF lag84 live /
lag85 exactly 0 in (b) (lag6/lag7 in (c)).
Proof only on PASS/near-miss, lr probe first
(depthwise/pointwise grad scales, Dec 11), second
seed if within ~0.15, queued behind Q-proof-244;
driver/Thomas decides, not launched here.

## Pre-train stability review (Dec 11 rule)

No state; risks are depthwise tap grad imbalance
(far taps see padded/short context at seq64) and
pointwise/depthwise scale split — 244 inits verbatim,
bounded cand + pre-LN + clip 1.0, fail-fast
non-finite, tap-share logged. Proof/16k lr probe
past risk point on exact schedule first.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED as kernel-length
  claim; 244 shape stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
