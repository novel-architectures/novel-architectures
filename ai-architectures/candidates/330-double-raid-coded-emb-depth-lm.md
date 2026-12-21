# Candidate 330 — DOUBLE RAID (ternary+coded embedding bytes reinvested in untied depth, coded-vs-coded budget)

Spec locked Dec 21, 2026 ~01:50 EST, BEFORE stage1 push, after 329
ENTROPY RAID stage2 PASS (entdeep384 champion 3.3269, gap +0.0336
vs terndeep384, separated).

## Fairness wrinkle this leg answers

329's PASS stands on its pre-registered bands, but its budget was
asymmetric: entdeep384's actual coded total (3,442,470B) was
compared against terndeep384's 2-bit-counter stored bytes
(3,466,880B), while terndeep384's own actual coded total was only
2,961,231B. Coded-vs-coded, 329 spent ~481KB more actual bytes
than the old champion needed. 330 removes that ambiguity: the
budget is the champion's ACTUAL coded bytes, and both arms are
charged actual coded bytes measured in-kernel, seed by seed.
Candidate must come in at or under entdeep384's actual coded
total (fixed cap 3,442,470B = min seed from 329, AND at or under
the in-leg entdeep384 actual coded total each seed). What this
leg does NOT claim: that depth allocation wins at terndeep384's
smaller 2.96MB coded budget — that is a different frontier point,
not tested here.

## Hypothesis

After 329, the largest uncoded component left in the champion is
the bf16 tied embedding: 885,504B = 25.7% of entdeep384's actual
coded total, the only big matrix still stored at 16 bits/symbol.
326 priced ternary embedding at champion shape: cost alone
~+0.0085 (diag arm), and its reinvestment (+2blk, h584) netted
+0.0177 sub-band. 330 combines both raids at once: ternary STE
embedding whose codes are ALSO arithmetic-coded (like every other
matrix since 329), recovering ~795KB of actual coded bytes at an
expected precision cost of ~0.0085, and reinvests into the proven
axis — untied depth (325 depth beat width; 329 +2blk bought
+0.0336). Candidate entraid384 = d384 H6 dk32 dv64, 13 untied
blocks (+3 vs champion), ternary SwiGLU h528 (unchanged), ternary
tied embedding/head, all ternary codes arithmetic-coded.

Predicted gap, honestly: 10->13 blocks gross, extrapolating
diminishing depth returns (8->10blk +0.0336 at h528 in 329;
326's +2blk+h584 gross ~+0.026 before emb cost), plausibly
+0.030..+0.045 gross, minus ~0.0085 embedding cost, net
+0.022..+0.037. That straddles the 0.02 pass band and the 0.0235
separation band — a real test. If the double raid cannot clear
0.02, the remaining byte raids at this budget are exhausted as a
quality frontier (scales/non-quant/LN together are only ~242KB
and mostly irreducible), and allocation must move to another axis.
No shape rescue sweep either way.

Novelty honest: arithmetic coding, ternary STE (incl. embedding),
DeltaNet are all published. Ours is only the matched-actual-coded-
bytes allocation test on this trunk. DeltaNet core published;
never oversell.

## Failure modes named up front

- Embedding code entropy unknown: ternary embedding codes may sit
  nearer uniform than trunk codes. Bounded: max ternary entropy
  is log2(3)=1.5850 bits/symbol, barely above the 1.58406 ledger
  rate, so worst case adds <2KB. Ledger margin 27,561B absorbs
  trunk H up to ~1.598. If actual coded total exceeds the cap,
  byte-match fails and stage1 does not promote, whatever the gap.
- Embedding precision cost may grow at 13 blocks (326 measured
  +0.0085 at 8blk h544). Stage2 diag arm (ternary+coded emb at
  exact entdeep384 shape, seed0, diagnostic only) prices it at
  champion shape; it is not a gate.
- Depth diminishing returns / optimization: 13 blocks at lr class
  1.25-2.5e-3, pre-LN residuals; 326 ran 10blk clean, 13 is new.
  Probes {1.25,2.5}e-3 cover the shift; stability review below.
- Decode cost: 16.02M symbols, pure-Python reference coder
  ~29s decode / ~18s encode estimated from 329 rates; declared,
  one-time at load. Per-token cost after decode is the dense
  13-block cost below. Storage claim only.
- Coder bug risk: packed eval decodes ALL ternary codes including
  embedding from the actual coded stream, asserts decoded == eager
  codes exactly, rebuilds weights as decoded_code x fp16-rounded
  row scale, bypasses quantizer. Mismatch = gate failure, recorded.

## Byte / state / compute accounting (exact ledger, asserted in-kernel)

Candidate entraid384, d384 H6 dk32 dv64, 13blk, SwiGLU h528,
ternary tied embedding 1153x384.
Ternary symbols: 13 x 1,198,080 (blocks) + 442,752 (embedding)
= 16,017,792. Streams: 13x8 + 1 = 105.
Estimated coded ledger at H=1.58406 (estimate only; recorded
stored bytes = ACTUAL measured coded total):
- arithmetic-coded ternary codes: ceil(16,017,792 x 1.58406/8)
  = 3,171,643B estimated (actual measured in-kernel)
- stream overhead allowance: 105 streams x 16B = 1,680B
- fp16 per-row scales: (2,976x13 + 1,153) rows x 2B = 79,682B
- non-quant per block (norms/Wbeta/Walpha/holders, fp16):
  6,168 x 2B x 13blk = 160,368B
- final LN 2x384x2 = 1,536B
- ESTIMATED CODED TOTAL = 3,414,909B, i.e. 27,561B (0.80%)
  UNDER champion actual coded 3,442,470B. Same shape at the old
  2-bit counter (ternary emb at 2 bits) would be 4,246,034B;
  estimated coded saving 831,125B = 19.6% of the 2-bit total.

Champion control entdeep384: exact 329 recipe (d384 H6 10blk
h528, bf16 tied embedding, arithmetic-coded codes), actual coded
3,442,470/3,442,516B in 329, re-measured in-leg; lr1.25e-3
inherited, not re-probed. Its stored bytes in this leg are its
ACTUAL coded total, not any nominal counter — coded-vs-coded.

Candidate: params 16,098,744, state 159,744 floats (1.300x
champion 122,880), MACs/tok 16,017,792 (1.289x champion
12,423,552). Storage-matched claim only; compute/state/decode
declared, latent fp training.

Coder format: identical to 329 (per-matrix static freqs scaled to
16384, 6B header, 32-bit arithmetic coder), extended to the
embedding matrix as one more stream. Scales/non-quant/LN fp16 as
champion, NOT entropy-coded, declared.

## Leg structure (staged, LEG-STRUCTURE)

Stage1 (this launch): entraid384 probes {1.25, 2.5}e-3 x400
trimmed, schedule_steps=3000, LEG-STRUCTURE extensions (margin
<0.015 extend both to 600; edge win >=0.05 add outside lr);
entraid384 seed0 3000 WSD (warmup100, stable to 2700, linear
cooldown to 0 at 3000) at probe-best lr; entdeep384 champion
seed0 3000 WSD lr1.25e-3 inherited (329 identical recipe).
Tail64 primary, tail snaps 2400..3000 q100, fp16 stack, batch32
seq256, wd0.01 trunk+head, nodecay holders 0, leak + packed
gates record-and-continue, shuffled-scale recorded either way
(not a gate; block scales only, declared). Packed eval for BOTH
arms decodes from the actual coded stream (candidate incl.
embedding), round-trip exact asserted, per-arm actual coded
total / 2-bit total / saving fraction recorded.
Promote iff ALL: stage1 gap0 = entdeep384 - entraid384 tail64
> -0.02 AND entraid384 leak+packed pass AND measured coded
saving >= 8% of 2-bit total AND actual coded total <= 3,442,470B
AND <= in-leg entdeep384 actual coded total. No PASS before
stage2. Summary proof-330-stage1-summary.json, verdict_spec
candidate entraid384, plain_arm plain (stage2), control
entdeep384 band 0.02, absolute 3.3069, stage 1,
promote_gap0_gt -0.02, plus coded-gate fields in summary extra.

Stage2 (only if promoted): entraid384 + entdeep384 seed1 lr
inherited + plain both seeds lr2.5e-3 (3000 cosine, 325-329
recipe) + diag ternary+coded-emb at exact entdeep384 shape seed0
(diagnostic only, prices embedding cost, not a gate). Bands below
unchanged; coded gates re-measured seed1, must hold there too.

Stability review: 13 blocks vs champion 10 at same d; pre-LN
residuals bound stream growth; delta state per block
fresh/bounded as champion; ternary embedding STE same quantizer
as trunk (326 ran it clean at 10blk); grad clip 1.0, scaler-skip
abort >2%, non-finite logged q50, no early-kill. Coder is
post-training only. Local checks before push: py_compile, CPU
fwd/grad candidate+champion, params/bytes exact vs ledger, coder
round-trip exact incl. embedding-shaped matrix, packed-vs-eager
equality locally, leak check shape.

## Bands (pre-registered here before push, never moved)

Final PASS (stage2, 2-seed tail64 means) iff ALL:
- gap vs entdeep384 champion > 0.02, AND
- absolute entraid384 <= 3.3069 (champion 3.3269 - 0.02, same
  construction as 329's bar), AND
- gap vs plain > 0.05, AND
- leak + packed-match (decoded-from-coded-stream, incl.
  embedding) pass both seeds, AND measured coded saving >=8%
  and actual coded total <= 3,442,470B and <= in-leg entdeep384
  actual coded total, both seeds.
Separation: gap vs champion > 0.0235 (locked control band) =
separated; (0.02, 0.0235] = PASS-by-band, not separated, third
seed owed before any separation claim. Else KILLED. No
reinvestment-shape rescue sweep (no h/block-count/emb variants).
Close-call second seed satisfied by staged design (stage2).

## Result

(pending stage1)
