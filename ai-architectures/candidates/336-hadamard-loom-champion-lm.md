# 336 HADAMARD LOOM — matmul-free MLP mixing on champion trunk

Date: Dec 21, 2026. Source: morning vessel trip Dec 21, top-3 #2.
335 BURN THE TOKENIZER killed-by-band (gap +0.00953 vs >+0.01 band);
no 335 rescue. 336 is a genuinely new hypothesis.

## Mechanism
Champion entdeep384 trunk (d384 H6 dk32 dv64, ternary trunk mats,
arithmetic-coded, bf16 tied embedding 1153) with the SwiGLU MLP
replaced by a Hadamard loom: pad 384->512, two gated branches
H-diag-H (normalized Walsh-Hadamard butterfly, adds/subtracts only,
O(W log W)), silu(A)*B, then H-diag-H-diag, truncate to 384.
6 learned diagonals of 512 per block; no MLP matmuls at all.
Depth reinvested 10->11 blocks (MAC budget binds before byte budget).

## Ledger (pre-registered, actual coded measured in-kernel)
- loom384: 11blk, params 7,033,224, est coded 2,408,797B
  (trunk codes ~1,284,685 + scales 33,792 + nonquant incl. loom
  diagonals 203,280 + emb 885,504 + ln 1,536), UNDER champion cap
  3,442,470B actual coded. 2-bit counter 2,746,128B.
- MACs/tok 6,930,816 + butterfly adds 304,128 = 7,234,944 total
  ops/tok = 58.24% of champion MACs (12,423,552). State 135,168
  floats (1.10x champion 122,880), disclosed.
- Claim class: compute-win at under-cap storage. NOT storage-matched
  (candidate uses ~70% of champion coded bytes, a handicap), NOT
  state-matched. Novelty: transform mixing has published cousins
  (FNet-style); Hadamard-diagonal MLP replacement on this ternary
  delta trunk at matched training is the untested slice.

## Fairness
- Control entdeep384 champion retrained in-leg, exact 329 recipe,
  lr 1.25e-3 inherited. Candidate lr probes {1.25,2.5}e-3 x400
  + LEG-STRUCTURE extensions. 3000 steps, batch32 seq256, WSD
  wd0.01, fp16 stack, tail64 primary, same eval batches.
- Leak gate (future-swap <1e-5, leaky reversed-scan must fail),
  packed decode-from-coded-stream match, coder round-trip exact,
  coded saving >=8% of 2-bit counter, actual coded <=3,442,470B
  and <= in-leg champion actual. Shuffled-scale recorded either way.
- Checkpoints both arms both stages: ckpt-336-<arm>-seed<n>.json
  exact stored model + latent bf16 .pt.

## Bands (locked before launch, never moved after a result)
- Stage1 PROMOTE: gap0 = entdeep384 - loom384 tail64 >= -0.0235
  (within one noise band of champion) AND all gates pass.
- Stage2 PASS (compute-win): 2-seed mean gap >= -0.0235 AND
  absolute tail64 <= 3.3504 AND total ops <= 60% champion MACs
  (58.24% by construction) AND gates pass both seeds.
  Outright-beat claim only if gap > +0.02.
- KILL: gap < -0.08. Between -0.08 and -0.0235: killed-by-band.
  No width/depth/diagonal rescue sweep.
- Honest odds (trip): ~15% promote, ~5% outright beat.

## Launch
Stage1 seed0 loom384 + entdeep384, Andrew Kaggle
andyrew09/arch-336-loom-stage1, guard 1.0h. Stage2 (if promote):
seed1 both arms, lr inherited, no plain arm. Direction check
after 336 closes. Parked 285/288/307 untouched.
