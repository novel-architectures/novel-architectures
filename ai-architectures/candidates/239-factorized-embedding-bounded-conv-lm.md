# Candidate 239 — Factorized embedding + bounded gated conv LM

> Design batch 238–239, Dec 14, 2026, during 235 screen.
> Design only — nothing launched. 236/237/238 ahead.
> Evidence: at d168 the tied embedding is 193,704 of
> 875,448 params (22%) spent on a V x d table; 219
> showed input-side capacity pays, 218/225/227 showed
> trunk width binds. Whether the embedding table
> itself is over-allocated — factorize it to rank r
> and spend the savings on trunk width — has never
> been tested in 205–238.

## Hypothesis (one line)

A 6L bounded gated k2 trunk widened to d~180 with a
rank-64 factorized tied embedding (E = A@P, A: V x 64,
P: 64 x d) beats the full-embedding d168 trunk at
matched params by >0.2 at seq256, because char
embeddings are low-rank and trunk width is the
binding constraint.

## Why this is different

- Not 219/229/232 tables: no n-gram/hash capacity
  added; the existing embedding budget is shrunk and
  reallocated to width. Opposite direction.
- Not 228 low-rank conv: factorization is on the
  embedding/head table only; conv kernels stay dense
  full-rank (228's learned-V collapse warning noted:
  if (b) collapses, (d) distinguishes).
- Not 231 output capacity: head stays tied, through
  the same factorized table; no mixture/rank added
  at output beyond the shared factorization.
- Closed axes avoided: no state, retrieval, sharing,
  attention, depth, kernel or gate change.

## Architecture sketch

Params near (e) 875,120, exact asserted, recorded at
impl: 6L bounded gated k2 trunk d~180, embedding
A (1153 x 64) + projection P (64 x d), tied head
logits = ln_f(h) @ (A@P).T; d180 r64 = 867,592
(record exact at impl, b <= c preferred). Pre-LN,
cand tanh, gate sigmoid bias +1, no pos emb.
Init: A normal std 0.02, P scaled so A@P row RMS
matches full-emb init (record factor pre-leg).
Screen lr 5e-3, warmup 10, batch 8.

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) factorized-emb widened primary d~180 r64.
- (c) full-emb DECISIVE: exact 214 d168 875,448
  (expect 5.9895/6.5991); gap (c)-(b) > 0.2 seq256
  isolates embedding-rank vs trunk-width allocation.
- (d) P shuffled: projection rows permuted in forward
  (fixed perm, identical params/init to (b)); (d)
  tying (b) means width alone, not aligned low-rank
  embedding structure, is the lever. Record init
  forward diff > 0 (226/233 degeneracy lesson).
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: effective rank / singular values of A@P,
embedding row RMS, gate/cand sat, buckets.

## Screen / proof protocol

Protocol v2, 23 files. PASS = (b) <= both bars AND
(c)-(b) > 0.2 seq256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED;
gap <=0.2 KILLED (full embedding allocation stands).
Leak gate: causal padding (1,0), future-swap diff 0.0
b/c/d both seq, future-tap leaky must FAIL. Grad
probe: A and P grad nonzero, value+gate grad nonzero
every block, init b=d bit-identical + shuffled fwd
diff > 0, RF lag6 live / lag7 exactly 0
(perturbation diff).
Proof only on PASS/near-miss, lr probe first, second
seed if within ~0.15, queued behind Q-proof-230.

## Pre-train stability review (Dec 11 rule)

No state; risks are factorized-emb init scale (row
RMS matched pre-leg, asserted in probe) and rank-64
bottleneck starving the head — eff-rank + row RMS
logged, pre-norm + residual + clip 1.0, fail-fast.
Screen lr standing; proof/16k lr probes as standing.

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq256 -> KILLED, embedding table
  allocation stands; width must be funded elsewhere.
- Gap > 0.2, worst miss > 0.15 -> LOCATED, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
