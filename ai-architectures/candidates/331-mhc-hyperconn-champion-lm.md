# Candidate 331 — MHC (Sinkhorn-constrained hyper-connections on the entdeep384 champion trunk)

Spec locked Dec 21, 2026 ~04:25 EST, BEFORE stage1 push, after 330
DOUBLE RAID stage2 KILLED (gap +0.0108 under the >0.02 band,
absolute miss; byte-raid frontier exhausted at this budget per
330's own falsification branch; champion stays entdeep384 3.3269).

## Why this, why now (engine hunt, not another slice)

Direction check at 326: allocation is the chassis, not the engine,
easy money running out; further allocation needs a ~26%-of-budget
byte source and predicted gap >0.0235 or parked. 329/330 spent the
last two byte sources (entropy coding, ternary embedding); 330's
diag priced ternary embedding at +0.0187 at champion shape, so
there is no third raid. 331 changes the wiring instead of the
budget: the residual stream.

146 (static hyper-connections, n=4, comp101 screen) was killed with
a precisely located failure: streams DID differentiate (cosine
0.65-0.85) but extra-stream read shares stayed tied
(0.089-0.127, within 0.001) while stream 0 took ~1.07-1.16 — the
model used ~2 streams, not 4. 152 (mHC) was designed as the
published fix for exactly that failure (DeepSeek mHC:
Sinkhorn doubly-stochastic residual mixing bounds composite gain,
27B gains large) but never ran. 331 runs that fix on the current
champion trunk at proof scale, where depth (10 blocks, and depth
kept paying 325/329) makes stream mixing plausibly binding in a
way it was not at d64/200 steps. This is not re-proposing plain
hyper-connections (146 lesson forbids that); the constraint is
the candidate.

Novelty honest: hyper-connections and mHC are published (146/152
specs in this repo). Ours is only the byte-matched test of
Sinkhorn-constrained stream mixing on this ternary DeltaNet trunk
vs its own champion. DeltaNet core published; never oversell.

## Mechanism (exact)

Candidate mhc384 = entdeep384 shape with ONE change of wiring and
a 1-wide MLP trim to pay for it: d384 H6 dk32 dv64, 10 untied
blocks, ternary SwiGLU h527 (champion h528), bf16 tied embedding,
ternary codes arithmetic-coded as champion. Residual stream
widened to n=4 parallel streams H [B,T,4,384], all four
initialized to the embedding output. Per block:
- read u = sum_i sigmoid(hc_pre_i) * H_i  (hc_pre init
  [2,-2,-2,-2] + 0.01 noise, per block)
- delta = Block(u) - u  (existing block incl. its internal
  residuals, unchanged)
- H <- Hres @ H + sigmoid(hc_post_i) * delta_i
  (hc_post init [2,-2,-2,-2] + 0.01 noise)
- Hres = Sinkhorn(exp(hc_res_logits), 20 iterations), logits init
  4*I + 0.01 noise (near-identity, doubly stochastic by
  construction, composite gain bounded)
Final: h = sum_i sigmoid(hc_final_i) * H_i (init [2,-2,-2,-2]),
then ln_f and tied head as champion. hc params (24/block + 4
final = 244) train at wd 0 (nodecay group, declared). No
token-dependent mixing: pre/post/res are per-block constants, so
causality is structural; leak gate still runs.
Declared variant vs paper: sigmoid-bounded pre/post (paper uses
2*sigmoid post); static (not dynamic) mappings, as 146/152.

Diagnostics recorded: mean hc_pre/hc_post sigmoid shares and mean
Hres diagonal at eval (engagement check: if extra-stream shares
stay tied/at init, mechanism never engaged — located kill, same
read as 146).

## Byte / state / compute accounting

- Params 12,474,724 (champion 12,486,000; -11,520 MLP h527 trim
  +244 hc).
- Estimated coded total 3,441,656B (coded codes at H=1.58406
  2,370,008 + stream overhead 1,280 + scales 59,480 + nonquant
  123,360 + bf16 emb 885,504 + final LN 1,536 + hc fp16 488),
  814B under champion actual coded cap 3,442,470B. Recorded
  stored bytes = ACTUAL measured coded total; gate actual
  <= 3,442,470B AND <= in-leg champion actual, both seeds.
- Delta state identical to champion: 122,880 floats. Residual
  activation memory 4x stream (declared, not state).
- MACs/tok ~12,504,192 (champion 12,423,552; -11,520 MLP trim
  +92,160 stream mixing = 1.0065x). Storage-matched claim only.

## Failure modes named up front

- 146 repeat: shares stay tied, streams decorative, gap ~0.
  Diagnostics locate it; kill is clean, no n/rescue sweep.
- Scale transfer: mHC gains are 3B-27B pretraining results; at
  12M params / 3000 steps the stream may not be binding. Honest
  odds ~15% to clear >0.02, against add-on base rate ~1/30 and
  allocation-era passes; ranked on upside (near-zero byte cost
  mechanism that compounds with depth if real).
- Optimization: Sinkhorn 20 iters per block per forward, small
  (4x4); grads through it are smooth. Pre/post sigmoid saturation
  at init [2,-2] is mild (0.88/0.12). Stability review: same
  trunk/lr class as champion, pre-LN inside block, Hres doubly
  stochastic bounds stream growth (that is the point), grad clip
  1.0, scaler-skip abort >2%, no early-kill.

## Leg structure (staged, LEG-STRUCTURE)

Stage1 (this launch, Kaggle Andrew andyrew09 to preserve Thomas
quota for deciders): mhc384 probes {1.25,2.5}e-3 x400 trimmed +
extensions per LEG-STRUCTURE; mhc384 seed0 3000 WSD at probe-best
lr; entdeep384 champion seed0 3000 WSD lr1.25e-3 inherited exact
329 recipe. Tail64 primary, tail snaps 2400..3000 q100, fp16
stack, batch32 seq256, wd0.01 trunk+head, hc nodecay, leak +
packed (decoded from coded stream) gates record-and-continue,
shuffled-scale recorded either way (not a gate).
Promote iff ALL: gap0 = entdeep384 - mhc384 tail64 > -0.02 AND
mhc384 leak+packed pass AND coded saving >=8% AND actual coded
<= 3,442,470B AND <= in-leg champion actual. No PASS before
stage2. Summary proof-331-stage1-summary.json.
Stage2 (only if promoted): mhc384 + entdeep384 seed1 lr inherited
+ plain both seeds lr2.5e-3 cosine. No diag arm (mechanism
ablation is the diagnostics + 146 history; declared).

## Bands (pre-registered here before push, never moved)

Final PASS (stage2, 2-seed tail64 means) iff ALL:
- gap vs entdeep384 champion > 0.02, AND
- absolute mhc384 <= 3.3069 (champion 3.3269 - 0.02, same
  construction as 330), AND
- gap vs plain > 0.05, AND
- leak + packed-match (decoded from coded stream) pass both
  seeds, AND coded saving >=8% and actual coded <= 3,442,470B
  and <= in-leg champion actual, both seeds.
Separation: gap > 0.0235 = separated; (0.02, 0.0235] =
PASS-by-band, not separated, third seed owed. Else KILLED.
No n-stream / init / h rescue sweep. Close-call second seed
satisfied by staged design.

Local checks before push: py_compile, CPU fwd/grad mhc384 +
champion (scan stubbed to chunkwise ref), params/bytes exact vs
ledger, Sinkhorn doubly-stochastic assert, stream-share init
check, leak shape (future-token perturbation).
