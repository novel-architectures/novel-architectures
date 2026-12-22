# 340 DREAM REPLAY WITH MUTATIONS (massive vessel trip Dec 21 top idea #3)
Stage1 launched Dec 21 2026 ~21:17 EST, Kaggle Andrew andyrew09/arch-340-dream-stage1, free.
dream384: exact champion entdeep384 trunk d384 H6 dk32 dv64 10blk ternary SwiGLU h528, bf16 tied emb, arithmetic-coded, est coded 3,443,486B cap 3,442,470B actual gated, params 12,486,000, state 122,880.
Protocol only: every 10th training step is a dream step, 10% of input tokens replaced random-vocab (deterministic per seed/step), target original. 2700 clean + 300 dream = 3000 steps, equal compute/tokens/steps vs champion plain 3000 (plain extra steps control). Same batches stream, schedule WSD wd0.01, fp16.
Control entdeep384 retrained in-leg lr1.25e-3 inherited seed0. Candidate lr probes {1.25,2.5}e-3 x400 + extensions, same dream protocol in probes.
Bands locked: PROMOTE gap0 >= -0.01 AND leak/packed(decoded-from-stream)/coded-saving>=8% gates; stage2 PASS 2-seed gap > +0.0235 AND abs <=3.3504 AND gates both seeds; KILL gap < -0.03; between killed-by-band; no mutation-rate/every rescue sweep.
Checkpoints both arms ckpt-340-<arm>-seed0.json + latent .pt. Champion entdeep384 3.3269 stands storage-matched only.
