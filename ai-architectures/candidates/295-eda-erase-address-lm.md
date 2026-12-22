# Candidate 295 — EDA erase-address delta (Scrap S-334, assigned by driver Dec 17, 2026)

## Core mechanism (plain words)
Plain 263 DeltaNet erases and writes at the same address: the write
key k_t is also the erase/read address in the prediction
u_t = beta_t (v_t - S_bar^T k_t), S_t = alpha_t S_{t-1} + k_t u_t^T.
294 showed decoupling erase/write *channel gates* hurts badly
(gdn2 3.7698@1500, tied-scalar 3.7839, plain 3.5083). 295 decouples
the *address* instead, beta stays scalar (EDA, arXiv:2606.26560v1
inspired): erase address k_e,t = normalize(k_t + B_h A_h k_t), a
per-head rank-4 low-rank transform (A_h 4x32, B_h 32x4 zero-init, so
k_e = k exactly at init), and
u_t = beta_t (v_t - S_bar^T k_e,t), S_t = alpha_t S_{t-1} + k_t u_t^T.
Write key, read query, beta, alpha unchanged. +6,144 params
(+0.327% vs 1,876,593 trunk; S-334 target +0.299%, actual stated).

## Novelty, honestly
EDA erase-address core is published (arXiv:2606.26560v1). Ours is
only the pure-263 shape transfer test at 1.88M char scale vs plain
FLA 3.5083 — clean result if it wins, not an invention. Different
axis from 294: address decoupling with scalar beta intact, not
channel-gate decoupling.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) eraseaddr: k_e via per-head rank-4 transform, exact chunkwise
  WY fp32 scan (chunk16; compiled scan, equiv vs loop asserted).
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083.
- (d) identityaddr control: identical params/compute, transform
  computed but zero-weighted so k_e = k (tied address) — isolates
  decoupled addressing from extra params/compute/scan family.
All arms 1,882,737 params (transform in all arms, unused in plain,
zero-grad in identityaddr — dead-param confounds recorded).
PASS (plain-eraseaddr) > 0.05 AND (identityaddr-eraseaddr) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort if eraseaddr > 0.1728 s/step; leak/equiv/grad gates,
VERIFY_ONLY first. Step-1500 early-kill gate T=0.00 applies.
Tied-reduction gate: k_e = k in erase scan == plain chunkwise
delta (<1e-5); init fwd eraseaddr == identityaddr exact.

## Status
RUNNING Dec 17, 2026 launched 17:58 EST AWS g4dn i-0cec90cad8a2b618f
Elastic IP 13.185.213.195 trainer pid 4261 collector pid 15727
ETA ~19:00 EST. VERIFY_ONLY PASS leak 2.26e-06/0.0/0.0, equiv
1.49e-07, timing 0.1170/0.1081/0.1205 s/step.
Pre-leg logs/proof-295-preleg.md. Next candidate 296.
