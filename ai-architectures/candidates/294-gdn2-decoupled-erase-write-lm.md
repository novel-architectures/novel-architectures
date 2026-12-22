# Candidate 294 — GDN2 decoupled erase/write gates (Scrap S-333, assigned by driver Dec 17, 2026)

## Core mechanism (plain words)
Plain 263 DeltaNet uses one scalar beta per head/token to tie how
hard it erases the old association and how hard it writes the new
one, same for every channel. 294 decouples them channel-wise
(Gated DeltaNet-2, arXiv:2605.22791v2): erase gate b_t in [0,1]^dk
scales the key inside the prediction, write gate w_t in [0,1]^dv
scales the value being written:
u_t = w_t⊙v_t - S_bar^T (b_t⊙k_t), S_t = alpha_t S_{t-1} + k_t u_t^T.
b/w come from a rank-4 shared-head bottleneck on the block input
(Scrap S-333 param-match: +9,024 params, +0.48%). S-330 SO(4) was
passed over (no complete launch spec, custom scan, 90-300min);
S-319 Clifford parked (Abelian, superseded by 287 phase close).

## Novelty, honestly
GDN2 core is published (NeurIPS 2026). Ours is only the pure-263
shape transfer test at 1.88M char scale vs plain FLA 3.5083 —
clean result if it wins, not an invention. Different axis from
281-293 kills: erase/write decoupling, not write gain/geometry/
bias/memory layout. Scrap killcheck noted GDN2 Eq17 does not fix
overlapping-key retention in toy; this tests LM loss anyway.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) gdn2: decoupled channel b/w, rank-4 bottleneck, zero-init
  output layer, bias -1 (b=w=0.269 at init). Generalized chunkwise
  WY scan fp32 (exact math, equiv vs loop asserted).
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) identitygate control: identical bottleneck/params, but
  b=w=sigmoid(mean gate logit) scalar broadcast — tied gate,
  isolates decoupling from extra gating capacity.
All arms 1,885,617 params (bottleneck in all arms, unused in plain;
Wbeta unused in gdn2/identitygate — dead-param confounds recorded).
PASS (plain-gdn2) > 0.05 AND (identitygate-gdn2) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing guard abort if >0.29 s/step; leak/equiv/grad gates,
VERIFY_ONLY first. Step-1500 early-kill gate T=0.00 applies.
Tied-reduction gate: b=w=beta broadcast in generalized scan must
equal plain chunkwise delta scan (<1e-5).

## Status
RUNNING Dec 17, 2026 launched 16:24 EST AWS g4dn i-0cec90cad8a2b618f
Elastic IP 13.185.213.195 trainer pid 2524 collector pid 51867
ETA ~17:25 EST. VERIFY_ONLY PASS leak 0.0, equiv 1.79e-07, tied
reduction 1.49e-07, timing 0.1114/0.1142/0.1101 s/step. Pre-leg
logs/proof-294-preleg.md. 288 demoted, 289 novelty-killed: do not
launch. Q-scale-263fix gated behind Kaggle refresh Dec 19.
