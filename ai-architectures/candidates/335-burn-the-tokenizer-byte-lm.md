# Candidate 335 — BURN THE TOKENIZER: byte-level delta vessel

Designed Dec 21, 2026 ~13:55 EST by design+launch subagent after 334
BREEDING AUDIT STILLBORN. Queued from vessel trip Dec 21 morning
(Q-proof-335, bands pre-registered there — unchanged here). Four straight
sub-band kills on the champion trunk (330 +0.0108, 331 +0.0074, 332
-0.0049, 333 -0.0178) plus breeding stillborn: allocation chassis easy
money is running out, so 335 changes the input representation itself.

## Mechanism

byte384: d384 H6 dk32 dv64 10blk ternary SwiGLU h823, bf16 tied
embedding/head over **256 raw UTF-8 bytes**, arithmetic-coded ternary
codes. Trunk identical to champion entdeep384 (d384 H6 dk32 dv64 10blk
ternary SwiGLU, delta scan, WSD wd0.01, fp16 stack, tail-average) except:

- vocab 1153 chars -> 256 bytes: embedding/head 1153*384*2 = 885,504B
  -> 256*384*2 = 196,608B, saving 688,896 stored bytes.
- saving reinvested in MLP width h528 -> h823 (the only shape change).
  Est coded total 3,439,234B vs champion actual coded cap 3,442,470B
  (headroom 3,236B for code-entropy variance; actual measured in-kernel
  from the coded stream, estimate never counts). Ledger est: coded
  codes ~3,047,150B (15,379,200 ternary params at H~1.584 bits +
  80 stream headers) + fp16 scales 71,320 + fp16 nonquant 123,360 +
  bf16 emb 196,608 + final LN 1,536. 2-bit counter total 4,237,624B,
  est coded saving ~18.8% (>= 8% gate).
- params 15,539,952 (champion 12,486,000). MACs/position 15,477,504
  vs champion 12,423,552/char (~12.40M/byte of text): **+24.8% compute
  per byte, disclosed — storage-matched claim only**, same claim class
  as the champion's own. State floats 122,880, identical to champion.

## Why it could beat the champion (falsifiable)

The champion spends 26% of its stored bytes on a 1153-symbol char
embedding/head. A byte vessel spends 6% and puts the rest into trunk
compute that runs on every position. WikiText-2 raw is almost pure
ASCII (train bytes/char = 1.00200, valid 1.00183, test 1.00158), so
byte positions and char positions are nearly 1:1 — this is NOT the
usual byte-model handicap of 4-5x more positions per byte of text;
here the byte model gets ~29% more ternary trunk params at matched
stored bytes for ~0.2% more positions. The cost it pays: it must spend
capacity learning UTF-8 structure and gets no char-identity shortcut
for the ~0.2% multibyte chars. Prediction: stage2 2-seed tail bits/byte
gap vs champion +0.005 (range -0.03..+0.04) — genuinely uncertain,
which is the point. Falsified per bands below; no seq-length rescue,
no width/depth rescue sweep either way.

Novelty stated up front: byte-level / tokenizer-free LMs are published
(ByT5, MegaByte, BLT line). Ours is only the matched-stored-bytes
ternary delta-vessel comparison slice: does the embedding byte budget
pay more as trunk width at vessel scale. Never oversell beyond that.

## Fairness protocol (the whole game)

Champion arm is **entdeep384 retrained in-leg** (seed0 stage1, seed1
stage2, exact 329 recipe, lr1.25e-3 inherited), not the recorded
champion converted after the fact — in-leg gives identical eval text,
identical accounting code path, and a same-session coded-byte actual.

Bits-per-byte, identical held-out text both arms:

- Eval windows are the standard ones: 64 batches x 32 x seq256 chars,
  seeds 90000+i, val and test. Champion scores next-char NLL over all
  256 target chars per row (524,288 target chars per split).
- Byte arm scores the **same windows**: byte sequence = UTF-8 of the
  257 chars (256 inputs + final target char); scored target bytes are
  exactly the UTF-8 bytes encoding the 256 target chars (continuation
  bytes of the first context char are context, never scored).
- Denominator both arms = total UTF-8 bytes of the target chars,
  computed exactly in-kernel (`eval_target_bytes`, asserted equal to
  the byte mask sum). Champion bpb = mean char NLL x target chars /
  (target bytes x ln2). Byte bpb = summed byte NLL / (target bytes x
  ln2). Same text, same denominator, stated in every result JSON.
- Primary metric: tail-averaged val bpb (tail64 windows). Raw bpb,
  test bpb, char ppl (champion) and byte ppl (byte arm) recorded too.

Matched total text seen in training (bytes, not steps):

- Champion headline: 3000 steps x batch32 x seq256 chars (standard).
  Kernel computes the exact UTF-8 byte count of all champion training
  target chars from the pre-generated batches (seeds 1000+step).
- Byte headline steps = round(champion target bytes / (32x256)),
  expected ~3006 (bytes/char 1.002), computed in-kernel before
  training and recorded (`byte_steps`, `training_target_bytes` both
  arms; mismatch < half a batch = <4,096 bytes, <0.02%). Byte batches
  are raw byte-stream windows (seeds 1000+step into the UTF-8 train
  bytes; arbitrary byte offsets, may start mid-char — that is the
  honest raw-byte vessel condition).
- Seq len locked at 256 bytes up front: champion context 256 chars
  = ~256.5 bytes, so byte seq256 is context-matched in bytes (0.2%
  shorter, against the candidate). No seq-length rescue.
- Schedule shape matched: WSD warmup100, stable to 90% of own horizon,
  linear cooldown; tail-average 7 snaps over the last 600 steps of
  each arm's horizon. Probes are extra compute for the candidate only
  (standard leg protocol, champion lr inherited) — disclosed, not
  counted in the matched headline budget.

Gates, every arm: leak future-swap = 0.0 (<1e-5) incl. leaky-control
must-fail on byte384 in verify; packed eval decoded from the actual
arithmetic-coded stream, round-trip exact, packed-match delta <0.005
(byte-ppl units for byte384, char-ppl for champion — same scale);
shuffled-scale recorded either way (333 precedent, not gated);
coded saving >= 8% of 2-bit counter; candidate actual coded
<= 3,442,470B cap AND <= in-leg champion actual. Stability: grad clip
1.0, GradScaler skip abort >2%, non-finite check every 50 steps,
fail-fast; byte seq is the same length as champion so no new state
blow-up axis (state floats identical), lr probe covers the new arm.

## Protocol (LEG-STRUCTURE staged, bands pre-registered, do not move)

Stage1 (this launch, Kaggle Andrew andyrew09): probes {1.25, 2.5}e-3
x400 + LEG-STRUCTURE extensions for byte384 (probe metric byte-ppl,
same scale as char ppl); byte384 seed0 full matched-bytes horizon +
entdeep384 champion seed0 3000 steps lr1.25e-3 inherited.
PROMOTE if tail val bpb gap0 (champion - byte384) >= -0.02 (within
0.02 bits/byte) AND leak + packed + coded gates pass. No PASS before
stage2. Stage1 kill form: gap0 < -0.02 full-horizon seed0, or gate
fail; claims nothing about the PASS band.

Stage2 (promoted only): byte384 + entdeep384 seed1, lrs inherited
(probe winner / champion recipe, no re-probe). No plain arm — the
queued bands are champion-relative bpb only.
PASS: 2-seed mean tail val bpb gap vs champion > +0.01 bits/byte AND
gates pass both seeds. KILL: gap < -0.05 bits/byte (worse by >0.05).
Between -0.05 and +0.01: killed by band (not a pass), recorded plainly;
separation reference: control band 0.0235 in char-ppl units does not
transfer to bpb — a PASS in (+0.01, +0.02] is PASS-by-band, separation
unproven, third seed owed before any separation claim.

Checkpoints: exact stored model JSON + latent bf16 .pt saved both arms
(ckpt-335-<arm>-seed<n>), 333 precedent, for audit/repro.

Summary JSON is self-describing for bpb: `gap0_bpb_champion_minus_byte384`,
`promote_band_bpb`, `pass_band_bpb_stage2`, `kill_band_bpb`,
per-arm `tail_bpb` in means, `verdict_spec.metric_field="tail_bpb"`,
`band_control=0.01` (the PASS band), plain/absolute fields null (no
plain arm, no absolute bar in the queued spec). arch-tick verdict
arithmetic was built for char-ppl gaps vs plain/control; driver must
hand-check the bpb verdict against these fields rather than trusting
gate arithmetic blindly (322 lesson).
