# Candidate 229 — Input-table capacity allocation LM

> Design batch 228–229, Dec 14, 2026, during 220 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 221–228 queued ahead of this.
> Evidence: 219 SCREEN PASS (b 5.7044/5.8483, gap
> +0.7508) but shuffled-hash tied (b) — the mechanism
> is hashed-table capacity / random-feature input, NOT
> n-gram identity. Q-proof-219 is queued at the 219
> allocation (4224xr16 tables, d152 trunk). Before
> spending GPU on that shape, 229 measures the
> allocation curve: more table, narrower trunk, same
> total params. If bigger tables win, the proof shape
> should change; if not, 219's allocation is confirmed.

## Hypothesis (one line)

Doubling hashed input-table capacity (buckets x rank)
while narrowing the bounded gated trunk to matched
total params beats the exact 219 allocation by >0.2
at seq256, because 219's win was table capacity and
the trunk was still over-allocated relative to it.

## Why this is different

- Not a 219 rerun: allocation is the variable, (c) is
  an exact 219-shape replication as the decisive arm,
  so the gap is pure allocation, not seed noise.
- Not 217 product-key: tables are input features
  addressed by hash, no learned retrieval; 217's
  retrieval hurt, 219's input capacity won.
- Identity explicitly not claimed: shuffled arm (d)
  kept to confirm capacity-not-identity at the new
  allocation before any proof spends on it.

## Architecture sketch

Params near (e) 875,120, exact asserted ±20%,
recorded at impl: hashed bigram+trigram tables
~8448 buckets x r24 each, projected r24->d~136,
summed with char emb into 6L d~136 bounded gated
trunk (214 block verbatim), residual, no pos emb,
tied head char-emb only. Table init std 0.02, proj
biases zeroed (219 pre-leg fix). Screen lr 5e-3,
warmup 10, batch 8. Proof shape follows the winning
allocation at d=256 seq-256 batch 32 1500.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) big-table / narrow-trunk primary.
- (c) exact 219 allocation DECISIVE (4224xr16, 6L
  d152, 874,040); DECISIVE (c)-(b) > 0.2 seq-256.
- (d) shuffled-hash at (b) allocation: bucket ids
  permuted, identical params/init; (d) tying (b)
  confirms capacity-not-identity again.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: table row coverage, input-feature norm
share (table vs char), gate mean/saturation, buckets.
Coverage <5% rows = mechanism failure, not tuned.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED (219 allocation stands; Q-proof-219 shape
unchanged). Leak gate: n-gram context x[<=t] only,
future-swap diff 0.0 b/c/d both seq, future-ngram
leaky must FAIL. Grad probe: hit table rows grad
nonzero, unhit exactly 0, gate grad nonzero every
block, init identical b vs d. Proof only on
PASS/near-miss, lr probe first, second seed if within
~0.15, no GPU while 204 owns Thomas Kaggle; a PASS
here should reshape Q-proof-219, not add a second proof.

## Pre-train stability review (Dec 11 rule)

No state; sparse table gradients + input norm
imbalance (219's named risks, larger tables = sparser
rows) — table init std 0.02, zero proj biases,
norm-share + coverage logged, first-batch finite
assert; pre-norm + residual + clip 1.0, fail-fast.
Proof/16k lr probes as standing (probe past 2000 on
exact schedule before any 16k).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED as an allocation
  claim; 219 allocation confirmed, proof shape stands.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
