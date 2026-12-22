# Candidate 332 — PHASE (learned phase-rotated q/k on the entdeep384 champion trunk)

Spec locked Dec 21, 2026 ~06:50 EST, BEFORE stage1 push, after 331
MHC stage2 KILLED (2-seed gap +0.0074 under the >0.02 band,
absolute miss; stream mixing engaged but bought almost nothing;
champion stays entdeep384 3.3269).

## Why this, why now (absorb 287, apply it where the bar fits)

Standing rule (Thomas, Dec 17): absorb knowledge from one test and
use it to create the next. The strongest measured-but-uncomposed
mechanism in the ledger is 287 phase-rotated delta: at plain 263
shape it beat plain by +0.0317 (3.4835 vs 3.5152) and beat its
frozen-random-theta control by +0.0324 — learned rotation structure
is real, not noise. It was KILLED only because the plain-shape bar
was >0.05, and its axis was closed at that shape ("no sweep/
rescue" — this is not a theta sweep or a re-run of 287; it is the
composition question 287 never asked, same shape of move as 331
running the mHC fix for 146's located failure).

The champion trunk makes the mechanism more plausible, not less:
in-leg champion diagnostics (331 seed0) show alpha_mean per block
0.55-0.85, i.e. each layer's memory horizon is only ~2-7 tokens of
amplitude decay, and key_cos_abs 0.25-0.51 — associations written a
few tokens apart collide in the same state directions at similar
strength. Decay cannot separate them; phase can: an association
written at time s is read at time t rotated by theta*(t-s), so age
is encoded as angle, not just amplitude. 331 just showed the
residual stream is NOT the binding constraint (+0.0074 for a whole
second wiring); the state itself is the remaining engine surface.

Novelty honest: rotary/phase position encoding is published
(RoPE), oscillatory state transitions are published, and 287 is
our own prior test. Ours is only the byte-matched composition test
on this ternary DeltaNet champion trunk vs its own champion, with
the rotation folded into q/k so the stored state stays real
(122,880 floats, no complex-state doubling as 287 carried).
DeltaNet core published; never oversell.

Predicted gap: 287 measured +0.0317 at plain shape. Transfer
discount for a stronger trunk (depth/MLP already absorb some of
what phase bought at 6 blocks): predict +0.015 to +0.035 vs
entdeep384, central ~+0.025 — over the >0.02 band, around the
0.0235 separation line. Honest odds ~25% to clear >0.02, against
the add-on base rate; ranked on measured mechanism evidence, not
hope. Failure reading pre-registered: theta collapsing toward 0
(frac |theta|<0.005 high) = mechanism refused on this trunk;
theta engaged but gap ~0 = phase gain was plain-shape-specific.
Either kill is located; no theta-init/range rescue sweep.

## Mechanism (exact)

Candidate phase384 = entdeep384 shape with ONE change and a 2-wide
MLP trim to pay for it: d384 H6 dk32 dv64, 10 untied blocks,
ternary SwiGLU h526 (champion h528), bf16 tied embedding, ternary
codes arithmetic-coded as champion. Per block, learned theta
[H=6, dk/2=16] (960 params total, wd0 nodecay), init geometric
0.5 -> 0.02 rad/step across the 16 pairs (periods ~13 to ~314
tokens, spanning the 256 context) + 0.005 jitter. After q/k
L2-normalization, q_t and k_t are pair-rotated (half-split) by
angle theta*t per head/pair before the FLA gated-delta scan:
q'_t = R(theta t) q_t, k'_t = R(theta t) k_t. Read/write inner
products then carry relative phase R(theta (s-t)); rotation is
norm-preserving and position-only (no token mixing), so causality
is structural; leak gate still runs. v, beta, alpha, gate, MLP,
embedding unchanged. Rotation computed in fp32, scan input fp16
as champion.

Diagnostics recorded: theta_abs_mean, theta_max_abs,
theta_frac_lt_0p005 (engagement check, see failure reading).

## Byte / state / compute accounting

- Params 12,463,920 (champion 12,486,000; -23,040 MLP h526 trim
  +960 theta).
- Estimated coded total 3,440,767B (coded codes at H=1.58406
  2,367,727 + stream overhead 1,280 + scales 59,440 + nonquant
  123,360 + bf16 emb 885,504 + final LN 1,536 + theta fp16
  1,920), 1,703B under champion actual coded cap 3,442,470B.
  Recorded stored bytes = ACTUAL measured coded total; gate
  actual <= 3,442,470B AND <= in-leg champion actual, both seeds.
- Delta state identical to champion: 122,880 floats (real state;
  phase lives in q/k, no doubling).
- MACs/tok ~12,401,280 (champion 12,423,552; -23,040 MLP trim
  +768 q/k rotation = 0.998x). Storage-matched claim only.

## Stability review (before launch)

Same trunk/lr class as champion; rotation is orthogonal
(norm-preserving, cannot blow up state; alpha/beta paths
untouched); theta grads flow through cos/sin, smooth, no
saturation at init (max angle at t=255, theta=0.5 is large but
periodic, grad magnitude bounded by |t|*|q| — largest-theta pairs
get the biggest theta grads, watched via theta_max_abs diag and
grad clip 1.0); lr probes {1.25,2.5}e-3 x400 trimmed with
LEG-STRUCTURE extensions; scaler-skip abort >2%; no early-kill.
Summary/verdict prints use precomputed dicts (330 f-string bug
avoided; dummy-data verdict print tested locally).

## Leg structure (staged, LEG-STRUCTURE)

Stage1 (this launch, Kaggle Andrew andyrew09 to preserve Thomas
quota for deciders): phase384 probes {1.25,2.5}e-3 x400 trimmed +
extensions per LEG-STRUCTURE; phase384 seed0 3000 WSD at probe-best
lr; entdeep384 champion seed0 3000 WSD lr1.25e-3 inherited exact
329 recipe. Tail64 primary, tail snaps 2400..3000 q100, fp16
stack, batch32 seq256, wd0.01 trunk+head, theta nodecay, leak +
packed (decoded from coded stream) gates record-and-continue,
shuffled-scale recorded either way (not a gate).
Promote iff ALL: gap0 = entdeep384 - phase384 tail64 > -0.02 AND
phase384 leak+packed pass AND coded saving >=8% AND actual coded
<= 3,442,470B AND <= in-leg champion actual. No PASS before
stage2. Summary proof-332-stage1-summary.json.
Stage2 (only if promoted): phase384 + entdeep384 seed1 lr
inherited + plain both seeds lr2.5e-3 cosine. No diag arm
(287's frozen-theta control already priced learned-vs-frozen;
declared).

## Bands (pre-registered here before push, never moved)

Final PASS (stage2, 2-seed tail64 means) iff ALL:
- gap vs entdeep384 champion > 0.02, AND
- absolute phase384 <= 3.3069 (champion 3.3269 - 0.02, same
  construction as 330/331), AND
- gap vs plain > 0.05, AND
- leak + packed-match (decoded from coded stream) pass both
  seeds, AND coded saving >=8% and actual coded <= 3,442,470B
  and <= in-leg champion actual, both seeds.
Separation: gap > 0.0235 = separated; (0.02, 0.0235] =
PASS-by-band, not separated, third seed owed. Else KILLED.
No theta init/range/h rescue sweep. Close-call second seed
satisfied by staged design.

Local checks before push: py_compile, CPU fwd/grad phase384 +
champion (scan stubbed to chunkwise ref), params/bytes exact vs
ledger, rotation relative-phase equiv assert, theta grad nonzero,
leak shape (future-token perturbation), dummy-data verdict print.
