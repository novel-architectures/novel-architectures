# Candidate 217 — Product-key memory on dense conv trunk LM

> Design batch 216–217, Dec 14, 2026, during 214 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 215/216 queued ahead of this.
> Capacity axis: MoE (138) hurt — experts specialised and
> bought nothing. Product-key memory is the other capacity
> shape: sparse RETRIEVAL from a large learned value table
> addressed by the query, not routing tokens to compute.
> Dense conv trunk (208 champion shape) carries training;
> memory is the only new mechanism.

## Hypothesis (one line)

A product-key memory layer (top-k retrieval over a large
value table) on a dense k2 conv trunk beats the same
trunk widened to matched params by >0.2 at seq256,
because sparse retrieval capacity helps char LM where
MoE compute-routing did not.

## Why this is different

- Not 138 MoE: no experts/router/aux loss; retrieval from
  a value table by query-key match, read-only at inference
  shape, gradients sparse to retrieved rows only.
- Not 133 copy channel: memory is learned parameters, not
  a datastore of past tokens; no repetition mechanism.
- Not 206 sparse activation: sparsity is in memory rows
  retrieved, trunk stays dense.

## Architecture sketch

d~128-140 screen (params near (e) 875,120 counting memory
table, exact asserted ±20%, recorded at impl): 4-6 dense
k2 dil1 conv blocks pre-LN (208 shape) + 1 product-key
memory layer mid-stack: query from hidden, two half-keys
sets (e.g. 64x64 = 4096 rows), top-k=8 retrieval,
softmax-weighted value sum + proj, residual; tied head,
no pos emb. Memory table sized so total params match (e)
— trunk is narrower than (c) by construction, recorded.
Screen lr 5e-3, warmup 10, batch 8. Proof d=256 seq-256
batch 32 1500 steps.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) conv + product-key memory primary.
- (c) no-memory decisive: memory removed, trunk widened
  to matched total params. DECISIVE (c)-(b) > 0.2 seq-256.
- (d) shuffled-key memory: same table/params/top-k, key
  rows permuted against values (retrieval returns wrong
  rows, same statistics); gap > 0.05 expected if addressed
  retrieval is the mechanism.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: retrieval entropy, row usage coverage (dead
rows), top-1 weight mass, buckets. Dead-table check: if
usage coverage collapses to <5% rows, recorded as
mechanism failure, not tuned away mid-screen.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: memory is per-position (query
from current hidden only, no cross-position pooling)
asserted, future-swap diff 0.0 b/c/d both seq, leaky
control (query pooled over full sequence) must FAIL.
Grad probe: retrieved value rows + both key halves grad
nonzero, unretrieved rows grad exactly 0. Proof only on
PASS/near-miss, lr probe first, no GPU while 204 owns
Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; dead rows / retrieval collapse to few rows is
the risk (log coverage + entropy, first-batch assert
finite); sparse row updates at lr 5e-3 watched via grad
norm + clip fraction; pre-norm + residual + clip 1.0,
fail-fast. Proof/16k lr probes as standing (probe past
2000 on exact schedule before any 16k; memory table
scaling at proof recorded before launch).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, retrieval capacity
  adds nothing over widened conv; memory-capacity axis
  closed alongside MoE.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
