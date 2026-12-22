# Candidate 316 — Sparse-key delta (top-8 address sparsification)

Dec 19, 2026. Queued behind 315. 307/285/288 parked.

## Novelty, honest up front
Sparse distributed memory published (Kanerva); sparse addressing in
product-key/Titans lines. Ours: content-adaptive top-k sparsification
of q/k addresses inside the unchanged delta state, param/state/FLOP
matched. Not 310 SCIM (no separate store/completion/usage-norm — its
instability source absent), not 304 VQ write (values continuous, only
address sparsified), not 286 slots, not 206 top-k MLP. Prior-art
audit required pre-paper.

## Mechanism / hypothesis
Plain 263 shape exactly (params 1,876,641, init bit-identical). After
q/k normalisation keep top-8 magnitude entries of each q and k (mask
detached, independent q/k), zero rest, renormalise, identical FLA
scan. Each token writes 8x64=512 of 2048 state entries/head in a
content-chosen subspace. Hypothesis: binding constraint is
interference — ~256 associations superposed in dk32 address space,
dense keys crosstalk everything. Sparse content-chosen addresses
partition the state; distinguishable patterns C(32,8)~10.5M at zero
extra state floats. Attacks capacity limit, not computation on top.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm, lr probes {1.25,2.5,5}e-3)
- (a) plain d255 6blk FLA vs 3.5083.
- (b) sparse8: top-8 q/k as above.
- (c) randmask8 control: fixed random 8-dim subset per block/head,
  same q/k, renormalised identically; isolates content-adaptive
  partitioning from mere dimension reduction.
- (d) sparse16 diagnostic (dose only).
State floats declared identical (full allocation). No early-kill@1500;
divergence fallback stubs.

## PASS pre-registered
sparse8 val <=3.4583 AND >0.02 over randmask8. KILL otherwise incl.
win over plain tying randmask8. No k sweep. Engagement: mean pairwise
Jaccard of k-masks <0.8 in >=4/6 blocks, else mechanism dead.

## Gates / stability
VERIFY_ONLY: leak 0.0; leaky sparse (mask from k[t+1]) must FAIL;
sparsified-FLA vs naive loop equiv; mask exactly 8 nonzeros, norm 1;
init identical; params asserted; grad probe; RF lag7/100>0; timing
<=14400s/$2.5. Risks: mask churn, dead key dims, q/k subspace
mismatch, renormalisation amplification. No mitigation knobs; lr grid
+ clip 1.0 + fail-fast only; all-lr divergence = KILLED stability.

## Verdict
(pending — queued behind 315)
