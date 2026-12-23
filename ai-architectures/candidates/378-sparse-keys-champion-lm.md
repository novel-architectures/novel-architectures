# 378 SPARSE KEYS (each write touches 8 of 32 key dims)
DESIGNED Dec 23, 2026 ~00:42 EST mechanism-first (driver design
worker, queue-shallow depth0; direction check Dec 22 binding: no
KD schedule/source/ensemble/merge variants). Slot: PC after 377,
free only, spend $150.4/$200.

Claim: dense keys (dk32/head) make every delta write interfere
with every stored association sharing those dims; the state is a
superposition and dense writes maximize crosstalk. sparse384
keeps only the top-8 magnitude dims of each head's key per token
(locked k=8 of 32), zeroes the rest, renormalizes to champion key
norm, and applies the SAME mask to the query at read time for
that token, so writes land in sparse, less-overlapping subspaces
and reads address the same subspace. Distinct from 371 WHITENED
KEYS (decorrelates dense keys via covariance) and 374/375
(timescale/state-sharing): this changes write geometry itself.
Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (367/371
precedent). Mask is computed at runtime from the token's own
key; nothing stored. Novelty honest: sparse addressing has
published lineage (sparse attention / top-k memory); ours is
top-k key sparsification inside the exact ternary delta ghost
champion vs in-leg control.

Causal / no-leak: mask depends only on the current token's key
at its own position; no cross-token statistics, no future
information in mask, write, or read. Leak probe <1e-5 mandatory.
State size/shape identity gate (dk32 dv64 H6 unchanged).

Arms: sparse384 exact champion shape/ledger + top-8 key/query
masking, ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared teach512
in-leg discarded (teacher compute disclosed, not equal-compute),
AdamW 3000 steps batch32 seq256 WSD warmup100 wd0.01 tail-avg64;
ghost384 in-leg exact champion, same recipe/teacher/steps,
identical init stream + batches. lr probe sparse384 only
{0.625,1.25,2.5}e-3 x400 (hard masking changes gradient flow —
only kept dims get key gradient; control lr inherited),
fail-fast state-norm guard. Gates: leak0, packed match, coder
round-trip, coded saving >=8%, state-size identity, checkpoints.
Seed1 only on PROMOTE. Diagnostics recorded not gated: mean
pairwise key-mask overlap, state norm per layer, eval-only
dense-key ablation on the trained sparse model (does sparsity
need to stay on at read time).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - sparse384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No k-value,
  query-mask on/off, renormalization, or soft-mask rescue.

Predicted gap +0.014 (range -0.015..+0.035), P(PASS) ~18% vs
recent base rate (1 pass in 330-366): clean zero-byte mechanism,
discounted because dk32 is already narrow — cutting to 8 dims
may starve addressing faster than it cuts interference.
Scaling-potential: interference grows with context length and
state load, so sparsity should matter more at longer seq/wider
dk; seq256 may understate it, flag on kill, bands honored here.
Champion ghost384 3.2801 stands until a PASS replaces it.
