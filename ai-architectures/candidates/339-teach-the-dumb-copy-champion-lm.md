# Candidate 339 — TEACH THE DUMB COPY (training-only student)

Source: massive vessel trip Dec 21, 2026 afternoon, top idea #2
(Top 1 was 338 TRAINING ON SILENCE, killed catastrophically).
Odds from trip: ~18% promote / ~7% pass.
Novelty slice: born-again / self-distillation and deep supervision
are published; a rank-64 dumb-copy student forced to predict from
the mid-trunk residual stream of a ternary delta champion, at
identical stored bytes, is the untested slice. Honest class:
training-signal brick, not world-shaking alone; stacks if it wins.

## Mechanism
teach384: EXACT champion trunk — d384 H6 dk32 dv64, 10 blocks,
ternary SwiGLU h528, bf16 tied embedding, arithmetic-coded codes.
Stored model identical ledger to entdeep384 (est coded 3,443,486B,
state 122,880). Inference identical to champion.

Training only: a dumb-copy student reads the residual stream after
block 4 (5th of 10), through a rank-64 bottleneck
384 -> 64 -> 384 + LayerNorm (49,920 params), then the tied
embedding head, and must predict the next token itself.
Loss = CE_main + 0.5 * CE_student. Alpha, rank, block locked.
Student is discarded at inference and excluded from the stored
checkpoint JSON (kept only in latent .pt). Total training params
12,535,920 vs champion 12,486,000. Extra training compute ~4%
(student bottleneck + tied head), disclosed; that is why the
promote band is stricter than the usual -0.0235.

Hypothesis: forcing the mid-trunk representation to already carry
a linearly/bottleneck-decodable copy of the answer makes the
knowledge compressible and explicit, regularizing the ternary
trunk toward representations that survive quantization.

## Fairness
- Control entdeep384 champion retrained in-leg, exact 329 recipe,
  lr 1.25e-3 inherited, seed0 stage1.
- Candidate lr probes {1.25,2.5}e-3 x400 + LEG-STRUCTURE
  extensions. 3000 steps, batch32 seq256, WSD wd0.01, fp16
  stack, tail64 primary, same eval batches.
- Leak gate (future-swap <1e-5, leaky reversed-scan must fail),
  packed decode-from-coded-stream match, coder round-trip exact,
  coded saving >=8% of 2-bit counter (4,065,120B). Actual coded
  vs cap is entropy noise on an identical ledger (champion itself
  measured 3,442,493B in 338, over the 3,442,470B cap), disclosed,
  not gated.
- Verify in-kernel: params/ledger/state exact, student grads
  nonzero, init deterministic, ternary exact.
- Checkpoints both arms: ckpt-339-<arm>-seed<n>.json exact stored
  model + latent bf16 .pt.

## Bands (locked before launch, never moved after a result)
- Stage1 PROMOTE: gap0 = entdeep384 - teach384 tail64 > 0
  (strict, trip band) AND leak/packed/coded-saving gates pass.
- Stage2 PASS: 2-seed mean gap > +0.0235 (one locked noise band)
  AND absolute tail64 <= 3.3504 AND gates pass both seeds.
- KILL: gap < -0.02. Between: killed-by-band.
- No alpha/rank/block rescue sweep.

## Launch
Stage1 seed0 teach384 + entdeep384, Andrew Kaggle
andyrew09/arch-339-teach-stage1 (push details in DRIVER-LOG).
Stage2 (if promote): seed1 both arms, lr inherited, no plain arm.
Direction check last 336, next after 346. Parked 285/288/307
untouched.
