# 389 CODEBOOK GHOST (codebook weights + ternary embedding, reinvest ~2x params)
DESIGNED Dec 24, 2026 ~11:00 EST, queue refill behind 388 BINARY-WIDE
GHOST (building/launching now). Spec only: NOT launched, runner NOT
built, slots.json untouched. Runner build is owed while 388 trains
(see Driver action owed). Source: DESIGN-size-hunt-2026-12-24.md
Candidate A (external + vessel lanes converged on codebook).
Champion xxlongghost384 3.0272 (385 PASS, mean gap +0.05683,
24000 steps, compute-unmatched, identical bytes, cap 3,442,470B,
~0.027 from under 3.0). 387 Fast-Weight KILL -0.03629, 383 Grid
KILL -6.95459. Kaggle parked, refresh Dec 26. AWS $150.4/$200 reserve.

## Plain verdict / prediction
This is the highest-ceiling size test in the queue. If native codebook
weights at 1.0 bpw hold quality while carrying ~2x the parameters in
the same bytes, the size frontier moves and a 24000-step version
chases under 3.0. If small-model codebook training collapses or the
quantization tax eats the width gain, it kills clean and prices the
axis. Predicted gap vs xlongghost384 12000 control: median +0.005,
range -0.06..+0.05, P(PASS) 16-20%, P(PROMOTE) ~35%, P(KILL) ~40%.
Mechanism add-ons went 0-for-8 on Dec 23; this is a storage-axis
change, not an add-on, but the base rate still applies. Novelty
honest: vector-quantized/codebook weights are published (BTC-LLM,
AQLM, QuIP#); ours is native STE codebook training inside the pure
DeltaNet ghost shape at char scale, stacked with the ternary-coded
embedding raid, at matched stored bytes. Not an invention claim.

## Mechanism
Groups of 8 contiguous weights along the input dim of each row map to
one learned 8-dim codeword. 256-entry codebook per matrix type
(8 types: Wq/Wk/Wv/Wgate/Wo/Wmup/Wmgate/Wmdown), shared across all
12 blocks. Indices are 8 bits per 8 weights = 1.0 bpw. Training is
native: latent fp weights, nearest-codeword assignment in forward,
straight-through gradient to the latent, codeword loss
||sg[z]-e||^2 coefficient 1.0 plus commitment 0.25*||z-sg[e]||^2
(locked, no coefficient rescue). Per-row fp16 scales kept on top of
codewords. Tied embedding is ternary-coded (~1.5841 bits/symbol,
fp16 row scales), not bf16. Distinct from 304/267, which quantized
state/activations, never stored weights.

## Arms (per seed, identical batches across student arms)
- teach512 teacher: exact 345/373/379/385 recipe, 3000 steps in-leg
  per seed, shared by both students, discarded at export.
- Control: xlongghost384, 12000 steps, exact 379 champion recipe
  in-leg (WSD warmup400, lr1.25e-3), abs reference 3.0840.
- Treatment: codeghost512, 12000 steps, same WSD/lr peak/KD
  (0.5CE + 0.5*T^2*KL, T=2, shared teach512 discarded), same batch
  stream. Candidate-only lr probe {0.625, 1.25, 2.5}e-3 x400 before
  headline (new shape/quantizer); control lr inherited, no re-probe.
- No diagnostic arm. 388 already prices the binary point on the
  levels-per-byte curve; a ternary-wide diagnostic would not change
  any band or recipe decision here.

## Shape / byte ledger (audited, asserted in runner)
codeghost512: d512 H8 dk32 dv64, 12blk, SwiGLU h608, vocab1153.
Per block symbols: Wq/Wk 2x256x512=262,144; Wv 512x512=262,144;
Wgate/Wo 2x512x512=524,288; MLP 3x608x512=933,888; total
1,982,464/block, rows/block 256+256+512+512+512+608+608+512=3,776.
Trunk symbols 1,982,464x12 = 23,789,568 (1.99x champion trunk
11,980,800; ~24.5M total params vs champion 12,486,000).
- Codebook indices: 23,789,568/8 = 2,973,696B (exact, 1.0 bpw)
- Codebooks: 8 types x256 entries x8 dims x2B fp16 = 32,768B
- Per-row fp16 scales: 3,776x2x12 = 90,624B
- Non-quant per block (norms/Wbeta/Walpha/holders, fp16): champion
  6,168 params at d384 scaled by d (6,168x512/384=8,224 params)
  x2B x12 = 197,376B (estimate; runner asserts exact count)
- Ternary-coded tied embedding: ceil(1153x512x1.5841/8) = 116,894B
  estimated at champion entropy (actual coded bytes measured/gated)
- Embedding fp16 row scales: 1153x2 = 2,306B
- Final LN: 2x512x2 = 2,048B
- ESTIMATED TOTAL = 3,415,712B <= cap 3,442,470B, headroom 26,758B
  (0.78%) for entropy/non-quant variance. If VERIFY_ONLY exact ledger
  exceeds cap, h trims by 8 (pre-registered build fix before any
  training, ~18,816B per step of h) until it fits; that is a build
  correction, not a rescue, and is recorded in the summary.

## Bands (pre-registered, do not move)
- PROMOTE seed0 gap0 (xlongghost384 - codeghost512, tail64) >+0.01
  + all gates -> seed1 immediately same leg.
- PASS two-seed mean gap >+0.0235 AND abs <=3.1075 (xlongghost384
  3.0840 + 0.0235, anti-drift guard) AND gates both seeds.
- KILL seed0 gap0 <-0.01. Mean +0.01..+0.0235 = killed-by-band.
- PASS here is a mechanism pass at 12000 steps; it does NOT crown
  unless abs <3.0272 (xxlongghost384). A PASS earns a new candidate
  number for the 24000-step codebook horizon run, nothing automatic.
- No rescue: no bpw/group-size/book-size/commitment/lr-grid/shape
  variants under this number.

## Gates
Leak 0 both arms; packed/materialized match (eval weights decoded
from stored indices+codebooks+scales, match eager within standing
0.005); coded/stored total <=3,442,470B actual measured; coder
roundtrip exact on embedding; batch/init identity across arms per
seed; VERIFY_ONLY pass before training; heartbeat wired.
Mechanism-engagement gate: codebook perplexity (exp of assignment
entropy) >=32/256 mean across the 8 books at export, dead-code
fraction recorded per book. Perplexity <32 = collapsed book = VOID
BUILD, not a kill: the mechanism never engaged, verdict is no
verdict, fix is a new build under driver call, bands unchanged.
Shuffled-scale recorded-not-gated per 373/379/385 precedent.

## Compute disclosure
Student steps/tokens matched vs control (12000, ~98.3M tokens).
Per-step compute is NOT matched: treatment carries ~1.99x trunk
symbols plus codebook gather/assignment overhead, so wall-clock and
MACs/token are roughly 2x control. Stored bytes matched is the
claim; never quote as equal-compute. Teacher compute disclosed
separate, teacher discarded.

## Cost / ETA
PC slot only, $0 (Kaggle parked to Dec 26, AWS reserve untouched).
Scaled from 379 measured 6107.6s / 59,400 step-units (~0.103s/unit):
seed0 units ~ teach3000 + 12000x1.99x1.15 (KD) + 12000x1.15
~ 43,300 units ~74min before gather overhead; seed0 ETA ~75-95min,
full two-seed ~2.5-3.2h. Driver notes longer ETA in slots.json after
launch; heartbeat freshness governs running state.

## Runner-build notes (owed, not built)
Clone kaggle/kernel-385-pc pattern (run_385.py structure, shell
scripts, register script, verify-then-train chain, heartbeat,
summary JSON shape) into kaggle/kernel-389-pc/. New code: codebook
quantizer module (group-8 assignment, STE, codeword+commitment
losses, perplexity/dead-code logging), ternary-coded embedding
export/decode, d512 12blk h608 shape, ledger assert with h-trim
rule, engagement gate in summary verdict logic (VOID-BUILD state).
VERIFY_ONLY must assert exact ledger, index roundtrip, and a short
smoke showing perplexity rising off init before any training launch.

## Driver action owed
Build runner while 388 trains, verify locally (py_compile, ledger
arithmetic, stale-reference scan), queue order 388 > 389 > 390 > 391.
Nothing launched by this spec; slots.json is the driver's alone.
