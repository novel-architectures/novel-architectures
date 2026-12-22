# Candidate 310 — MEGA-4 SCIM: Sparse Conjunctive Index Memory

Dec 19, 2026. Driver-dispatched after 309 MEGA-1 KILLED (full-H 3.5354,
diag-H 3.5523, plain 263 FLA 3.5083 exact replication; optimization/
preconditioning axis closed at its ceiling, 25th straight kill). 308
MEGA-2 also killed (+0.0204, below bar). Next per mega memo launch order
+ Scrap Q22 rank: MEGA-3 purged on toy, MEGA-4 SCIM conditional
(toy +0.0855), ahead of MEGA-5 calibration. 307/285/288 parked.

## Mechanism

Delete matrix state and delta rule. Interference is prevented by *where*
you write, not by erasing — opposite philosophy to DeltaNet.

Per block/head (trunk identical to plain 263: d255, 6 blocks, H=4,
DK=32, DV=64, seq256, batch32):

- Fixed sparse random granule expansion E (DK x M): each of M=256
  granule units samples 4 of 32 key dims, weights +-0.5. E is a fixed
  buffer (private generator per block, no global RNG draw, trunk init =
  plain 263 d255 exact in every arm).
- Hard top-k competitive code: scores = k @ E (or q @ E for reads),
  keep top-8, weights relu(top scores) L2-normalized, scatter to M rows.
- Store S (M x DV = 256x64) + usage counters n (M):
    S_t = alpha_t S_{t-1} + beta_t c^k_t (x) v_t
    n_t = alpha_t n_{t-1} + beta_t c^k_t
  alpha/beta gates identical to plain 263 (Walpha bias 3, Wbeta bias -1).
- Usage-normalized read (read after write, causal, as plain):
    o1_t = (c^q_t^T S_t) / (0.1 + c^q_t . n_t)
- One attractor completion iteration: q2 = normalize(q + gamma_h
  (o1 @ R)), R fixed random DVxDK buffer, gamma per head learned,
  init 0.1, wd=0. Final read o_t with code c^{q2}_t, same formula.
- Exact chunkwise form (chunk32): intra-chunk code kernel
  K[t,i] = decay(t,i) beta_i (c^q_t . c^k_i) + carried S/n. SCIM-family
  scan matmuls fp16 autocast (T4 has no bf16 tensor cores; plain arm
  FLA bf16 exact as 309). Chunkwise-vs-loop fp32 equiv checked <1e-4.

## State bytes (declared, defensible)

Memo spec was M=1024 rows/head (1024x64 = 65536 floats/head/layer,
32x plain 263's 2048). Shrunk to M=256, top-8 for timing: store
16384 floats/head + 256 counters = 16640 floats/head/layer = 8.125x
plain (2048). Expected code overlap TOPK^2/M = 64/256 = 0.25, same as
memo 16^2/1024. Controls (dense, rand) match SCIM state bytes exactly.
A win is therefore a win at 8x state, weaker claim than state-matched;
the controls catch how much is just bigger state vs sparse conjunctive
addressing. Still trivial for the vessel (~133KB bf16/layer all heads).

## Arms (param-matched exact, 1,876,641 all arms)

- (a) plain d255: scalar sigmoid beta, FLA bf16, decisive replication
  vs 3.5083. Gamma (24) dead.
- (b) scim d255: candidate as above. Gamma live.
- (c) dense d255: dense ReLU code over all M rows, NO top-k, same
  store/counters/completion. Isolates sparsity/competition.
- (d) rand d255: random-code top-8 control — fixed random rows per
  (block, head, position), uniform weights 1/sqrt(8), same store/
  counters. Content addressing destroyed (position addressing only);
  Wq/Wk/gamma receive no gradient by construction, declared.
- (e) nocomp d255: no-completion ablation, only if timing guard easily
  allows a 5th arm; otherwise dropped and recorded in summary spec.

Gamma 24 live in scim/dense, dead in plain/rand/nocomp. E/R/randcode
are fixed buffers, not params (E 32x256, R 64x32, randcode 4x256x256
per block). Delta dead shape-holder (24) all arms, 308/309 precedent.

## Protocol

3000 steps, 2 seeds/arm, per-arm 600-step lr probes on exact 3000-step
cosine schedule, grid 1.25e-3/2.5e-3/5e-3, best val, divergence
fallback to next-ranked lr (both seeds redone). NO early-kill@1500 as
kill (mid eval @1500 recorded only; gate false-kills slow starters).
2 seeds/arm satisfies close-call rule. Grad clip 1.0, non-finite
skip + >2% fail-fast abort, wd 0.01 (gamma wd=0).

## Pass/kill (pre-registered, never moved)

PASS: scim val <= 3.4583 (>0.05 over plain 263 FLA 3.5083) AND
>0.02 over BOTH dense and rand controls. KILL otherwise.
Diagnostics every eval: dead granule fraction (cumulative over eval
batches), code overlap (c^q.c^k), code churn (adjacent c^k overlap),
counter mean/max/saturation frac (n>0.5), read denominator mean,
completion effect ||o-o1||/||o||, gamma, alpha/beta, state fro.

## Fair-testing gates (VERIFY_ONLY before headline)

Leak future-swap 0.0 all arms (<1e-5) + leaky bidirectional scim must
FAIL; FLA-bf16 vs old-fp32 equiv out_rel<0.02; SCIM chunkwise vs loop
<1e-4 (scim/dense/rand, completion on/off, T130); completion on-vs-off
diff >1e-4 scim/dense and exactly 0 rand; code nonzero frac = topk/M
scim/rand, >0.3 dense (really no top-k); rand code identical across
different inputs (content addressing destroyed) while scim code
changes; grad flow all trainable params (Wq/Wk/gamma >0 scim/dense,
None/zero rand by construction, gamma dead plain/nocomp, delta dead
all); param counts exact; RF lag7/100 >0. Timing guard: abort/redesign
if projected total (7800 steps/arm) >14400s (~4h) or >$2.5.

## Stability review

Top-k gradient starvation: only selected granules pass gradient to
q/k; relu+L2-normalized weights keep selected-path gradient O(1);
dead granules logged, E fixed so no granule-weight death spiral.
Read normalization washout: denominator prior 0.1 + c^q.n, counters
decay-bounded (alpha<1), n/den logged every eval; self-write term
beta (c^q.c^k) keeps denominator off the prior floor when q~k.
Store blow-up path: alpha~1 + beta~1 sustained grows S and n together,
read is ratio-normalized (self-normalizing, unlike delta S).
Completion feedback: gamma init 0.1 small, q2 renormalized, one
iteration only, no recurrence through completion across time.
lr vs 3000-step cosine horizon: probes on exact schedule incl 5e-3,
divergence fallback. fp16 scan: codes/denominators/state fp32,
matmuls fp16 autocast; leak gate exactness checked on-instance.

## Novelty, honest

Kanerva SDM (Keeler NeurIPS 1987), McClelland et al. 1995 CLS, fly
Kenyon-cell expansion: core is published/old. Ours is the pure
matched-budget LM-mixer test: fixed conjunctive expansion + hard top-k
+ usage-normalized counters + completion as a pure DeltaNet
replacement, interference-vs-state-bytes measured against dense and
random-code controls at identical state bytes. A tie/kill is
informative: addressing philosophy vs erase philosophy at proof scale.
