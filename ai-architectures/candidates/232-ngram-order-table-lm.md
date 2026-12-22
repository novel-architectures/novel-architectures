# Candidate 232 — N-gram order table allocation LM

> Design batch 232–233, Dec 14, 2026, during 230 screen.
> Design only — nothing launched. 231 queued ahead.
> Evidence: 219 hashed-table input capacity SCREEN PASS
> (5.7044/5.8483, gap +0.7508, shuffled ties — capacity,
> not identity); 229 showed doubling bi/tri table size
> while narrowing the trunk washes (gap -0.0965), so
> table *size* allocation is peaked at 219. Table
> *order* has never been varied: 219/229/230 all use
> bigram+trigram only. 232 asks whether spreading the
> same table budget over bi+tri+quadgram context buys
> more than 219's two orders at matched params.

## Hypothesis (one line)

Splitting 219's exact table budget across bigram,
trigram, and quadgram hashed tables (same total rows,
trunk narrowed only by the extra projection) beats the
exact 219 allocation by >0.2 at seq256, because
longer exact-context capacity is the one table axis
229's size-doubling did not test.

## Why this is different

- Not 229: 229 varied table size at fixed orders;
  232 holds total table rows/params at 219's budget
  and varies context order (adds x[t-3] reach).
- Not 219/230 rerun: (c) is exact 219 so the gap
  isolates order allocation; no spline (230's axis).
- Closed axes avoided: no long-context state (quadgram
  is exact local context, not compressed history),
  retrieval, shared iteration, crosses, attention.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%, recorded
at impl: bi+tri+quad hashed tables, total rows = 219's
8448 (split recorded at impl, e.g. 2816 each) x r16,
each projected r16->d, summed with char emb, 6L bounded
gated k2 trunk d~151-152 fixed-tanh (214 block
verbatim), residual, no pos emb, tied head char-emb
only. Zero feature t<1/t<2/t<3 per order. Table init
std 0.02, proj biases zeroed. Screen lr 5e-3, warmup
10, batch 8. Proof shape follows winner at d=256.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) bi+tri+quad order-split primary.
- (c) exact 219 allocation DECISIVE (4224xr16 bi/tri,
  6L d152 fixed-tanh, 874,040); DECISIVE (c)-(b) > 0.2
  seq256 isolates order allocation at matched budget.
- (d) shuffled-hash at (b) shape: bucket ids permuted
  all orders, identical params/init; (d) tying (b)
  confirms capacity-not-identity at the new orders.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: per-order coverage, input norm share per
order, gate stats, cand saturation, buckets. Coverage
per order recorded, not tuned (229 lesson).

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (order split adds nothing; 219 shape
stands). Leak gate: n-gram context x[<=t] only +
causal padding, future-swap diff 0.0 b/c/d both seq,
future-ngram leaky (quad hash includes x[t+1]) must
FAIL. Grad probe: hit table rows grad nonzero / unhit
exactly 0 all orders, gate grad nonzero every block,
RF lag6 live / lag7 exactly 0 on post-input h
(perturbation/grad diff, 228 lesson; composed token
RF is lag9 via quadgram input).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, no GPU while 204 decider runs;
queued behind Q-proof-219/Q-proof-226 (and Q-proof-230
if 230 earns one).

## Pre-train stability review (Dec 11 rule)

No state; risks are sparser per-order rows (2816
buckets/order, coverage logged) + input norm imbalance
across three features — 219 inits verbatim, norm share
logged, first-batch finite assert, pre-norm + residual
+ clip 1.0, fail-fast. Proof/16k lr probes as standing
(probe past 2000 on exact schedule).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED as order claim;
  219 allocation stands, table axis closed at 219.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
