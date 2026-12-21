# Candidate 329 — ENTROPY RAID (range-coded ternary bytes reinvested in untied depth)

Spec locked Dec 20, 2026 ~23:50 EST, BEFORE stage1 push, after 328
MORPHOGEN stage2 KILLED (near-tie -0.0027 vs champion, no sweep).
Entropy audit unblocked by 328 code histograms: champion ternary
codes hist [3324893, 3082272, 3324931] (9,732,096 symbols),
p = [0.3416, 0.3167, 0.3416], H = 1.58406 bits/symbol vs the 2-bit
packing the byte counter has charged every ternary leg since 314.
Theoretical saving 505,998B = 14.6% of champion stored bytes,
clearing the pre-registered >=12% Trip-2 threshold at histogram
level. This leg measures the ACTUAL coded bytes in-kernel and
reinvests them. Histogram estimate alone does not count.

## Hypothesis

The 2-bit counter overcharges ternary weights by ~0.416
bits/symbol. A real lossless coder (per-matrix static-model
arithmetic/range coding, exact round-trip, packed eval decodes
from the coded stream) recovers that overcharge with NO precision
loss anywhere — unlike 326's ternary-embedding raid, nothing in
the model gets coarser. Reinvest the recovered bytes in the
proven allocation axis: untied depth (325: 8blk d384 beat 6blk
d448 at fixed bytes, +0.0241; depth beat width). Candidate
entdeep384 = d384 H6 dk32 dv64, 10 untied blocks, ternary SwiGLU
h528, bf16 tied embedding held exact. Vs champion: +2 blocks,
MLP h544->h528 (the only shrink, forced by the coded budget:
10blk h544 coded-estimates 14.4kB OVER champion, h528 fits with
margin; 9blk shapes spend the same bytes on MLP width instead,
the axis 325 showed weaker per byte; 11blk forces h<=416, a
bigger MLP confound).

Predicted gap, honestly: reinvestment returns are diminishing
(323 MLP split +0.0473, 325 depth +0.0241, 326 emb-raid
+2blk/h584 +0.0177 with ternary-emb cost measured ~0 by its diag
arm, so +2 untied blocks alone bought ~+0.018 there). 329 buys
+2 blocks at h528 with zero precision cost anywhere and full
bf16 embedding (326 paid ternary embedding for h584; diag says
that cost was ~0 at champion shape, so 329 should land near
326's gain, plausibly +0.015..+0.030). That straddles the 0.02
pass band and the 0.0235 separation band — this is a real test,
not a formality: if coded-byte reinvestment cannot clear 0.02,
the entropy axis is a storage trick, not a quality frontier, at
this budget, and it closes as a pass route (no shape sweep).

Novelty honest: arithmetic coding, ternary STE, DeltaNet are all
published. Ours is only the matched-actual-coded-bytes allocation
test on this trunk. DeltaNet core published; never oversell.

## Failure modes named up front

- Per-matrix distribution shift: candidate codes (10blk, h528)
  may have higher entropy than champion H=1.58406. Mitigant:
  H was 1.5840-1.5841 across morph basis, champion seed0/seed1,
  and 1.5824-1.5825 for plain codes in 328 — the quantizer
  threshold pins the distribution. Ledger margin 23,394B absorbs
  H up to ~1.600. If actual coded total exceeds champion bytes,
  the byte-match claim fails and stage1 does not promote
  (declared gate below), whatever the gap.
- Coding overhead: per-stream freq header + flush. Counted
  exactly in-kernel (6B freq header per matrix stream + actual
  coded stream bytes); estimate allows 16B/stream, measured
  overhead replaces it in the recorded ledger.
- Decode cost: one-time at load, pure-Python reference coder
  ~1.8s per million symbols locally (candidate 11.98M symbols
  ~22s decode, ~14s encode, measured on synthetic
  histogram-matched codes); a production decoder is a table
  rANS/range loop, declared not optimized here. Per-token cost
  after decode is the dense 10-block cost below. Storage claim
  only; decode latency declared, not hidden.
- Reinvestment diminishing returns: see predicted gap above.
  +2 blocks may buy only ~+0.018 (326 evidence) and kill on the
  0.02 band. That outcome still prices the entropy axis exactly.
- Coder bug risk: packed eval must decode weights from the
  actual coded stream (not from eager codes) and match eager
  within the standing 0.005 threshold; round-trip exactness
  (decoded codes == eager codes, every matrix) is asserted
  in-kernel and recorded. A mismatch is a gate failure, recorded,
  never silently patched after seeing results.

## Byte / state / compute accounting (exact ledger, asserted in-kernel)

Candidate entdeep384, d384 H6 dk32 dv64, 10blk, SwiGLU h528.
Per block quant mats (Wq/Wk 192x384, Wv/Wgate/Wo 384x384,
Wmup/Wmgate 528x384, Wmdown 384x528): 1,198,080 symbols/block,
2,976 rows/block. Totals: 11,980,800 ternary symbols, 80 matrix
streams.

Estimated coded ledger at champion H=1.58406 (estimate only;
recorded stored bytes = ACTUAL measured coded total):
- arithmetic-coded ternary codes: ceil(11,980,800 x 1.58406/8)
  = 2,372,286B estimated (actual measured in-kernel)
- stream overhead allowance: 80 streams x 16B = 1,280B
  (6B freq header + flush/rounding; actual counted exactly)
- fp16 per-row scales: 2,976 rows x 2B x 10blk = 59,520B
- non-quant per block (norms/Wbeta/Walpha/holders, fp16):
  6,168 x 2B x 10blk = 123,360B
- bf16 tied embedding 1153x384x2 = 885,504B
- final LN 2x384x2 = 1,536B
- ESTIMATED CODED TOTAL = 3,443,486B, i.e. 23,394B (0.68%)
  UNDER champion 3,466,880B. Same shape at the old 2-bit counter
  would be 4,065,120B; estimated coded saving 621,634B = 15.3%
  of the 2-bit total (17.9% of champion stored bytes).

Champion control terndeep384: stored 3,466,880B (2-bit counter,
325/326/328 identical recipe; its codes are ALSO entropy-coded
in-kernel and the actual coded bytes recorded for the audit, but
its stored_bytes stays the 2-bit counter value — the candidate
must beat the champion as historically charged, not a re-priced
champion), params 10,224,960, state 98,304, MACs/tok 10,174,848.

Candidate: params 12,486,000, state 122,880 floats (1.250x
champion), MACs/tok 12,423,552 (1.221x champion), s/step
estimate ~0.21 (champion ~0.172 x MACs ratio 1.221, declared
estimate; timing guard measures). Storage-matched claim only;
compute/state/decode declared, latent fp training.

Coder format (exact, in-kernel): per matrix, symbols
code+1 in {0,1,2} row-major; static freqs from that matrix's
counts scaled to total 16384 (min freq 1), stored as 3x uint16
= 6B header; 32-bit arithmetic coder (E1/E2/E3 scaling) encodes
the stream; decoder knows symbol count from the architecture
shape. Stored code bytes per matrix = 6 + len(coded stream).
Scales/non-quant/embedding/LN stored exactly as champion
(fp16/bf16), NOT entropy-coded — ternary codes are the only
raided component, declared.

## Leg structure (staged, LEG-STRUCTURE)

Stage1 (this launch): entdeep384 probes {1.25, 2.5}e-3 x400
trimmed, schedule_steps=3000, LEG-STRUCTURE extensions (margin
<0.015 extend both to 600; edge win >=0.05 add outside lr);
entdeep384 seed0 3000 WSD (warmup100, stable to 2700, linear
cooldown to 0 at 3000) at probe-best lr; terndeep384 champion
seed0 3000 WSD lr1.25e-3 inherited (325/326/328 identical
horizon/recipe, not re-probed). Tail64 primary, tail snaps
2400..3000 q100 (7 snaps, 325-328 precedent), fp16 stack,
batch32 seq256, wd0.01 trunk+head, nodecay holders 0, leak +
packed gates record-and-continue, shuffled-scale recorded
either way (not a gate). Packed eval for BOTH arms decodes
ternary codes from the actual arithmetic-coded stream, asserts
decoded == eager codes exactly, rebuilds weights as
decoded_code x fp16-rounded row scale, bypasses the quantizer
(321 lesson), and records per-arm: code histogram, per-matrix
coded byte counts, actual coded total, 2-bit-counter total,
measured saving fraction.
Promote iff ALL: stage1 gap0 = terndeep384 - entdeep384 tail64
> -0.02 AND entdeep384 leak+packed pass AND measured coded
saving (2-bit total - actual coded total) / 2-bit total >= 8%
AND actual coded total <= champion 3,466,880B (byte-match gate;
saving <8% or over-budget = kill free, report, no stage2).
No PASS before stage2. Summary proof-329-stage1-summary.json,
verdict_spec candidate entdeep384, plain_arm plain (stage2),
control terndeep384 band 0.02, absolute 3.3385, stage 1,
promote_gap0_gt -0.02 (328 precedent shape so arch-tick reads
it exactly), plus coded-saving fields in the summary extra.

Stage2 (only if promoted): entdeep384 + terndeep384 seed1 lr
inherited + plain both seeds lr2.5e-3 (3000 cosine, 325-328
recipe). Bands below unchanged; coded-byte gates re-measured
on seed1 and must hold there too for a PASS claim.

Stability review: 10 blocks vs champion 8 at same d/lr class
(326 ran 10blk h584 clean at lr1.25e-3); pre-LN residuals bound
stream growth; delta state per block fresh/bounded as champion;
grad clip 1.0, scaler-skip abort >2%, non-finite logged q50, no
early-kill. Coder is post-training only, zero training-path
risk. Local checks before push: py_compile, CPU fwd/grad
candidate+champion, params/bytes exact vs ledger, coder
round-trip exact on synthetic + histogram-matched codes,
packed-vs-eager equality locally, leak check shape.

## Bands (pre-registered here before push, never moved)

Final PASS (stage2, 2-seed tail64 means) iff ALL:
- gap vs terndeep384 champion > 0.02, AND
- absolute entdeep384 <= 3.3385 (same bar as 326/328), AND
- gap vs plain > 0.05, AND
- leak + packed-match (decoded-from-coded-stream) pass both
  seeds, AND measured coded saving >=8% and actual coded total
  <= 3,466,880B both seeds.
Separation: gap vs champion > 0.0235 (locked control band) =
separated; (0.02, 0.0235] = PASS-by-band, not separated, third
seed owed before any separation claim. Else KILLED. No
reinvestment-shape rescue sweep (no h/block-count variants).
Close-call second seed satisfied by staged design.

## Result

(pending stage1)
