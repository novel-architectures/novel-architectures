# Candidate 241 — Post-LN bounded gated conv LM

> Design batch 240-241, Dec 14, 2026, during 237 screen.
> Design only — nothing launched. 238-240 queued ahead.
> Evidence: every 208-240 trunk is pre-LN; norm
> placement itself was never the variable. 234 showed
> stream algebra is load-bearing (capping growth lost
> 0.52); post-LN renormalizes the stream every block,
> the opposite extreme of the same axis.

## Hypothesis (one line)

A 6L bounded gated k2 trunk with post-LN placement
(x = LN(x + gate*tanh(v)), branch reads raw stream)
beats the pre-LN trunk at identical params by >0.2 at
seq256, because per-block stream renormalization
keeps all six blocks on equal footing instead of
later blocks reading an ever-growing residual.

## Why this is different

- Not 238 LayerScale: no branch gain vector; the
  stream itself is renormalized, placement is variable.
- Not 234 interpolation: carry is full x, branch added
  at full strength, then LN — no (1-g) replacement.
- Not 224 alpha/shared: unshared blocks, no iteration.
- Closed axes avoided: no tables, state, retrieval,
  sharing, attention, depth, kernel/candidate change.

## Architecture sketch

Params exact: 6L bounded gated k2 d168, one LN per
block (post) + final LN = 875,448, identical count to
214 (recorded at impl). Cand tanh, gate sigmoid bias
+1, no pos emb, tied head. Branch conv reads x
directly (no pre-LN). Screen lr 5e-3, warmup 10,
batch 8 — same recipe as (c), placement only differs.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) post-LN primary d168 875,448.
- (c) pre-LN DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates norm placement at identical params.
- (d) sandwich-LN diagnostic: pre-LN + post-LN both,
  d168, 877,464 (+0.23%, recorded); (d) beating both
  means double norm, not placement, is the lever —
  diagnostic only, verdict rests on (c)-(b).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: stream RMS per block (post-LN should pin
it), branch ratio, gate/cand sat, grad norm/clip
fraction (post-LN instability signature), buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (pre-LN placement stands). Leak
gate: causal padding (1,0), future-swap diff 0.0
b/c/d both seq, future-tap leaky must FAIL. Grad
probe: LN weight/bias + value+gate grad nonzero every
block, RF lag6 live / lag7 exactly 0.
Proof only on PASS/near-miss, lr probe first
(post-LN lr sensitivity is the known risk — probe
past risk point on exact schedule), second seed if
within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; main risk is classic post-LN gradient
imbalance at lr 5e-3 warmup 10 — that is the priced-in
bet, measured by clip fraction + grad norms, not
rescued by a recipe change (same lr as (c) is the
fair test). Bounded cand + sigmoid gate cap branch
magnitude; clip 1.0, fail-fast non-finite, first-batch
finite assert. Divergence/non-finite in (b) = KILLED
by instability, recorded, no lr rescue rerun.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, pre-LN stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- (b) diverges at standing recipe -> KILLED unstable.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
