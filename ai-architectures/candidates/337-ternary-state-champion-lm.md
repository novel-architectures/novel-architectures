# 337 TERNARY STATE (morning vessel trip top-3 #3)

## Hypothesis
The champion's recurrent delta state is 122,880 values per sequence.
At bf16 resting that is 245,760B carried per conversation; fp32
491,520B. If the carried state can live as ternary codes
{-1,0,+1} x per-(block,head) scale, resting state drops to
30,840B (2 bits/value + 60 fp16 scales): 7.97x vs bf16, 15.94x vs
fp32. For the vessel, state is the per-user memory footprint and
the bandwidth paid every token; an ~8x cut at no quality cost is a
real resource win, priced on state bytes, not stored model bytes.

## Design
- ternstate384: EXACT champion shape. d384 H6 dk32 dv64, 10 blocks,
  ternary SwiGLU MLP h528, bf16 tied embedding 1153, arithmetic-coded
  weights, params 12,486,000, MACs/tok 12,423,552, est coded
  3,443,486B (identical ledger to champion).
- ONLY change: the FLA scan is split into 16-token chunks and the
  recurrent state carried across chunk boundaries is ternary
  quantized with STE: codes = round(clamp(S/scale,-1,1)),
  scale = per-(batch,head) absmean of S, gradient identity.
- Disclosed limit: within-chunk state stays fp during training;
  the claim is carried/resting state between chunks (the decode-time
  resident state), not per-token integer recurrence. No chunk-size
  or scale-granularity rescue sweep if it fails.
- Claim class: state-win at identical stored bytes and MACs.
  Novelty: ternary weights are published and ours; ternary carried
  recurrent state on this trunk at matched training is untested.

## Fairness
- Control entdeep384 champion retrained in-leg, exact 329 recipe,
  lr 1.25e-3 inherited. Candidate lr probes {1.25,2.5}e-3 x400
  + LEG-STRUCTURE extensions. 3000 steps, batch32 seq256, WSD
  wd0.01, fp16 stack, tail64 primary, same eval batches.
- Leak gate (future-swap <1e-5, leaky reversed-scan must fail),
  packed decode-from-coded-stream match, coder round-trip exact,
  coded saving >=8% of 2-bit counter, actual coded <=3,442,470B.
  Coded-vs-in-leg-champion-actual NOT gated: identical weight
  ledger, coded bytes differ only by entropy noise.
- Verify in-kernel: ternary state quantizer exact levels + STE
  gradient, ledger/params/state arithmetic exact.
- Checkpoints both arms both stages: ckpt-337-<arm>-seed<n>.json
  exact stored model + latent bf16 .pt.

## Bands (locked before launch, never moved after a result)
- Stage1 PROMOTE: gap0 = entdeep384 - ternstate384 tail64 >= -0.0235
  (within one noise band of champion) AND all gates pass.
- Stage2 PASS (state-win): 2-seed mean gap >= -0.0235 AND absolute
  tail64 <= 3.3504 AND carried-state reduction >= 7.9x vs bf16
  (7.97x by construction) AND gates pass both seeds.
  Outright-beat claim only if gap > +0.02.
- KILL: gap < -0.08. Between -0.08 and -0.0235: killed-by-band.
  No chunk/scale rescue sweep.
- Honest odds (trip): ~25% promote, ~5% no-cost outright.

## Launch
Stage1 seed0 ternstate384 + entdeep384, Andrew Kaggle
andyrew09/arch-337-ternstate-stage1, guard 1.0h. Stage2 (if
promote): seed1 both arms, lr inherited, no plain arm. Direction
check after 336 done Dec 21 (memo direction-check-2026-12-21.md,
next after 346). Parked 285/288/307 untouched.
