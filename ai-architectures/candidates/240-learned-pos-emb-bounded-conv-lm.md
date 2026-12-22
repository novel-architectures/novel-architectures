# Candidate 240 — Learned positional embedding + bounded gated conv LM

> Design batch 240-241, Dec 14, 2026, during 237 screen.
> Design only — nothing launched. 238/239 queued ahead.
> Evidence: every 208-239 trunk is translation-invariant
> except zero-padding at the left edge (RF lag6); no
> candidate in the batch ever gave the model explicit
> absolute position. Char LM has position-dependent
> statistics (word starts, line structure) a k2 conv
> cannot see beyond lag 6.

## Hypothesis (one line)

A 6L bounded gated k2 trunk with a learned absolute
positional embedding table (256 x d, added at input)
beats the same trunk widened without it by >0.2 at
seq256, because explicit position breaks translation
invariance where char statistics actually depend on it.

## Why this is different

- Not 219/229/232 tables: those hash n-gram content;
  this table is indexed by position only, content-free.
- Not 221/235 RF: receptive field unchanged (lag6);
  position enters as an input feature, not wider taps.
- Not 207 any-order: order/causality untouched, plain
  left-to-right training.
- Closed axes avoided: no state, retrieval, sharing,
  crosses, attention, depth, candidate/gate shape.

## Architecture sketch

Params near (e) 875,120, exact asserted, recorded at
impl: 6L bounded gated k2 trunk d163 (24d^2+1435d =
871,741 incl. 256xd pos table; or nearest d with
b <= (c), record choice pre-leg), pre-LN, cand tanh,
gate sigmoid bias +1, tied head. Pos table rows
0..255 used for both seq64 (first 64) and seq256.
Init pos table N(0, 0.02) like token emb (recorded).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) pos-emb primary d163.
- (c) no-pos DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates position vs width.
- (d) shuffled-position control: identical params/init
  to (b), fixed permutation of table rows applied in
  forward; (d) tying (b) means table capacity, not
  position identity, is the lever (219 shuffled tie
  precedent).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: pos-table row norm by position bucket,
gate/cand sat, branch ratio, val bucket CE (position
effect should show in early buckets if real).

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (translation invariance is free at
screen scale; 214 stands). Leak gate: causal padding
(1,0) asserted, future-swap diff 0.0 b/c/d both seq
(pos table is per-position, causal by construction),
future-tap leaky must FAIL. Grad probe: pos-table grad
nonzero on used rows, exactly 0 on rows >= seq len,
value+gate grad nonzero, init b=d, shuffled fwd diff
>0, RF lag6 live / lag7 exactly 0 (perturbation diff;
note pos emb does not extend content RF).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risk is pos table dominating input norm at
some positions — row-norm diagnostic + first-batch
finite assert, pre-LN bounds block inputs, clip 1.0,
fail-fast non-finite. Screen lr standing; proof/16k
lr probes as standing. Seq >256 extrapolation is a
proof-scale question, recorded not solved here.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, explicit position
  adds nothing over padding cues + width.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
