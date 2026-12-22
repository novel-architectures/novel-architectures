# Candidate 247 — Sandwich-LN bounded gated conv LM

> Design batch 246–247, Dec 14, 2026, during 243 screen.
> Design only — nothing launched. 244–246 queued ahead.
> Evidence: 241 killed post-LN (gap -0.6214) but its
> sandwich diagnostic (pre-LN + post-LN, d168,
> 877,464) beat pre-LN (c) by +0.071 seq64 / +0.044
> seq256 — the only positive norm signal in the run,
> recorded diagnostic-only with the lesson that a
> future candidate needs its own decisive design to
> claim it. This is that design, at matched params.

## Hypothesis (one line)

A 6L bounded gated k2 trunk with sandwich norm
(u=LN_pre(x), out=LN_post(x+branch)) at d167 beats
the pre-LN-only d168 trunk by >0.2 at seq256 at
matched params, because renormalizing the stream
after every branch while keeping pre-norm branch
inputs controls stream growth without starving
block 0 the way post-LN did.

## Why this is different

- Not 241 post-LN: branch reads LN_pre(x), not the
  raw stream — block 0 is not starved (241's failure
  mode, cand_abs 0.15–0.27 vs 0.83–0.91).
- Not 234 interpolation / 238 LayerScale: residual
  stays additive full-strength; only a norm is added
  after it, no carry cap, no damping coefficient.
- Not 241(d) re-run: 241(d) was d168 at +2,016 params
  diagnostic-only; here sandwich is the primary at
  d167 (868,233 <= (c) 875,448) with a width-matched
  single-norm control (d) and pre-registered branches.
- Closed axes avoided: no state, retrieval, sharing,
  attention, kernel, gate, candidate, table or head
  change; norm placement only.

## Architecture sketch

(b) sandwich d167, 868,233: emb 1153x167, 6 blocks
(conv k2 d167->334, LN_pre + LN_post), ln_f, tied
head. Cand tanh, gate sigmoid bias +1, no pos emb,
causal pad (1,0). (d) pre-LN-only d167, 866,229:
identical construction minus LN_post — width-matched
control isolating the second norm. Init: LN init
deterministic (gamma 1, beta 0, no RNG), so b/d
share bit-identical emb/conv/LN_pre init at equal
seed (asserted); (c) is d168 exact 214. Screen lr
5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) sandwich-LN primary d167 868,233.
- (c) pre-LN DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  is the claim vs the standing trunk.
- (d) pre-LN-only d167 866,229, shared init with (b);
  (d) tying (b) means the second norm buys nothing
  and any (b) edge is width/init noise; (b)-(d) gap
  isolates LN_post at fixed width. Record init fwd
  diff b vs d > 0.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: stream RMS per block (post-LN should
pin ~1.0), branch ratio, gate/cand sat, LN_post
gamma RMS, grad norm/clip, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (norm-placement axis fully closed,
241(d) edge was diagnostic noise / param gift).
Leak gate: causal padding (1,0), future-swap diff
0.0 b/c/d both seq, future-tap leaky must FAIL.
Grad probe: value+gate+LN_pre+LN_post grad nonzero
every block, init b/d shared parts bit-identical,
fwd diff b vs d > 0, stream RMS pinned ~1.0 in (b),
RF lag6 live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first,
second seed if within ~0.15, queued behind
Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; double norm is stabilizing by construction
(stream RMS pinned, 241 showed clip b<=c). Risk is
the opposite: renormalization discarding stream
growth information (234/241 family) — stream RMS +
branch ratio logged per block, fail-fast non-finite.
Bounded cand + clip 1.0. Screen lr standing;
proof/16k lr probe as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, sandwich norm
  does not pay at matched params; norm axis closed.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
