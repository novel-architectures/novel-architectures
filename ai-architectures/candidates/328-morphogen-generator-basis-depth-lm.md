# Candidate 328 — MORPHOGEN GENERATOR (basis-grown block weights, depth reinvestment)

Designed Dec 20, 2026 ~21:50 EST by the driver after 327 PASS.
Source: vessel Trip 3 handoff (MORPHOGEN GENERATOR, Dec 20
~21:17 EST). First-choice ENTROPY RAID (Trip 2) was blocked at
its $0 audit step this tick: no champion/326 packed codes or
checkpoint are on hand locally — kernels only hash packed
codes (sha256 in summaries) and never save them, newest local
checkpoint is Dec 11. Proven, not assumed. Per the driver
branch rule, morphogen takes 328; entropy raid stays queued
behind a future code-saving leg (328 kernel saves morphogen +
champion packed-code symbol histograms in its summary so the
entropy audit can run on real distributions next).

## Failure mode named up front (239)

239 factorized embedding died on rank collapse: squeezing a
matrix through a low-rank bottleneck destroyed the capacity
the bytes were supposed to buy. Morphogen is the same family
of bet at block level and can die the same way: if 12 blocks'
weights cannot live in a 7-basis span per matrix type, depth
reinvestment buys nothing and the leg kills on the gap. That
is the test. Distinction from 239: no single matrix is
factorized (every generated matrix is full shape/rank as a
matrix); the constraint is across blocks (weight-space span),
and the saved bytes are reinvested in +4 blocks, not banked.

## Mechanism

morph384: d384 H6 dk32 dv64, 12 blocks, ternary SwiGLU h544
(champion terndeep384 shape at 8 blocks). Block quant matrices
(Wq/Wk/Wv/Wgate/Wo/Wmup/Wmgate/Wmdown) are NOT stored per
block. Stored instead: R=7 shared basis sets (one full set of
the 8 matrix shapes per basis index, ternary-packed) plus a
per-block per-matrix code vector code[block, mat, r] (fp16).
Generated latent weight W[block,mat] = sum_r code * Q_basis,
where Q_basis is the ternary STE quantization of the basis
latent (per (r,row) absmean scale, levels {-1,0,1}). Forward
matrix = ternary STE quantize(W) per row (same quantizer as
314/325 champion). Double STE (basis + generated), straight-
through both. Codes init one-hot r = block mod 7 + 0.01 noise;
basis init kaiming-uniform per matrix shape (nn.Linear class).
Generation cost at load: 12 blocks x 8 mats generated once
(~102M MAC one-time, negligible); per-token MACs are the
12-block dense cost, declared below. Packed eval materializes
honestly from the packed representation: int8 basis codes +
fp16 basis scales + fp16 codes -> reconstructed basis ->
generated W -> ternary levels+scales, quantizer bypassed
(321 lesson). Delta vs eager therefore also prices fp16
storage rounding of scales/codes; same 0.005 threshold.

Novelty honest: hypernetworks / weight generation and ternary
STE are published. Ours is the matched-stored-bytes slice:
basis-grown depth vs untied stored depth at equal bytes on
this stack. DeltaNet core published; never oversell.

## Byte / state / compute accounting (exact, asserted in-kernel)

- morph384 stored 3,207,424B = basis packed
  7 x (1,216,512//4 + 3,008x2) = 2,171,008 + codes
  12x8x7 fp16 = 1,344 + non-quant per block 6,168 fp16 x12
  = 148,032 + bf16 tied embedding 885,504 + final LN 1,536.
  259,456B (7.5%) UNDER champion 3,466,880B — under-budget
  declared, not spent on a second variable.
- Latent trainable params 9,033,792 (basis 8,515,584 + codes
  672 + embedding 442,752 + non-quant 74,016 + LN 768).
- State 147,456 floats (1.50x champion 98,304). MACs/tok
  15,262,272 (1.50x champion 10,174,848). Storage-matched
  claim only; compute/state declared, latent fp training.
- Champion control terndeep384: stored 3,466,880B, params
  10,224,960, state 98,304, MACs/tok 10,174,848, exact 325
  recipe at 3000 steps.

## Leg structure (staged, LEG-STRUCTURE)

Stage1 (this launch): morph384 probes {1.25, 2.5}e-3 x400
trimmed, schedule_steps=3000, LEG-STRUCTURE extensions
(margin <0.015 extend both to 600; edge win >=0.05 add
outside lr); morph384 seed0 3000 WSD (warmup100, stable to
2700, linear cooldown to 0 at 3000) at probe-best lr;
terndeep384 champion seed0 3000 WSD lr1.25e-3 inherited
(325/326 identical horizon/recipe, not re-probed). Tail64
primary, tail snaps 2400..3000 q100 (7 snaps, 325/326 precedent),
fp16 stack, batch32 seq256, wd0.01 (basis+trunk+head; codes
+ gamma nodecay — wd on codes would shrink mixing toward the
one-hot init, declared), leak + packed gates
record-and-continue, shuffled-scale recorded either way.
Promote iff stage1 gap0 = terndeep384 - morph384 tail64
> -0.02 AND morph384 leak+packed pass. No PASS before stage2.
Summary proof-328-stage1-summary.json, verdict_spec candidate
morph384, plain_arm plain (stage2), control terndeep384 band
0.02, absolute 3.3385, stage 1, promote_gap0_gt -0.02
(326 precedent shape so arch-tick reads it exactly).
Kernel also records packed-code symbol histograms
({-1,0,1} counts) for morph384 basis + generated mats and
champion mats — entropy-raid audit data, record only.

Stage2 (only if promoted): morph384 + terndeep384 seed1 lr
inherited + plain both seeds lr2.5e-3 (3000 cosine, 325/326
recipe). Bands below unchanged.

Stability review: 12 blocks vs champion 8 at same d/lr class;
pre-LN residuals bound stream growth; delta state per block
fresh/bounded as champion; generated-weight scale: codes
init one-hot so init generated mats are single basis mats at
Linear-init scale (no sum blow-up at init); code growth is
the watch item — grad clip 1.0, scaler-skip abort >2%,
non-finite logged q50, no early-kill. Double-STE gradient
path is new: local CPU fwd/grad smoke must show basis + code
grads >0 and finite before push; lr probes price the rest.

## Bands (pre-registered here before push, never moved)

Final PASS (stage2, 2-seed tail64 means) iff ALL:
- gap vs terndeep384 champion > 0.02, AND
- absolute morph384 <= 3.3385 (325 champion mean 3.3585
  minus 0.02, same bar as 326), AND
- gap vs plain > 0.05, AND
- leak + packed-match pass both seeds.
Separation: gap vs champion > 0.0235 (locked control band) =
separated; (0.02, 0.0235] = PASS-by-band, not separated,
third seed owed before any separation claim. Near-tie gap in
[-0.02, 0.02] is signal (generated depth ~ties stored depth
at fewer bytes), NOT a pass; bands never moved, no
generator-size (R) rescue sweep, no depth sweep. Else KILLED.
Close-call second seed satisfied by staged design.

## Result

Pending stage1 launch Dec 20, 2026 (see STATE.md head + QUEUE
Q-proof-328 row for slug/push/RUNNING/ETA; spec locked before
push, bands unchanged).
