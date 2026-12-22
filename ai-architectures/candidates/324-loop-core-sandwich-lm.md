# Candidate 324 — LOOP-CORE SANDWICH: tied core loop buys depth at plain storage

Spec locked Dec 20, 2026 ~09:25 EST, BEFORE stage1 push, after 323
TERNMLP-6 stage2 PASS (collected, acked 84). Source: QUEUE
Q-proof-324 row (pre-registered bands, not moved) + mega-2 design run
logs/mega2-design-run-2026-12-19.md §4. Guard before build:
arch-tick spend --est 0 --kaggle-hours 0.9 --kaggle-account thomas
exit 0 (quota Thomas 17.44h left, refresh 2026-12-26, AWS cumulative
$150.4/$200 committed $0; Kaggle free, no AWS).

## Hypothesis

314/322/323 bought quality with stored bytes spent wider (ternary
width, then MLP allocation). The other axis is depth bought by
re-use: 2 prelude blocks + 2 tied core blocks looped R times + 2 coda
blocks gives 8 block-passes at R=2 (10 at R=3) from 6 unique blocks,
i.e. plain storage, ~1.33x block-pass compute/state at R=2. Random
R in {2,3} during training, per-iteration FiLM conditioning + input
(prelude-output) injection so each pass can do different work, aux
exit loss 0.1 after the first core iteration, and a FRESH delta state
per loop iteration (each pass is its own recurrent layer for decode;
state is not shared/carried across iterations — shared-state looping
and fixed-point refinement were killed in design, 309 class).
If loopcore clears the absolute band and beats the dumb loop
(nocond) while staying within 0.03 of the untied 8-block model
(unrolled8), trained recursion is a real depth axis for the vessel at
fixed storage. If nocond ties it, conditioning adds nothing and plain
looping is just cheap depth; if unrolled8 beats it by >0.03, tying
costs more than the storage saving is worth at this scale.
Novelty honest: DeltaNet core is published; looped/recurrent-depth
transformers and input injection/FiLM conditioning are published
ideas. Ours is only the slice: looped pure DeltaNet trunk with
per-iteration fresh delta state, byte/state/compute-declared against
plain/nocond/unrolled8 controls. No mechanism claimed as invented.

## Exact architecture (all arms plain recipe unless stated)

Block = frozen plain 263 delta block (ARM-NAMES plain): pre-LN,
Wq/Wk (H*dk), Wv/Wgate (H*dv), Wbeta/Walpha (d->H, biases init
-1/+3), Wo (H*dv->d), sigmoid gate on scan output, residual; delta/
gamma dead shape-holders kept for recipe identity. No attention, no
short conv, no MLP, no quantization (identity forward) in any 324
arm. wd0.01 trunk + tied-embedding head, nodecay holders 0, cosine
schedule warmup100 decaying to 10% peak (plain recipe, verified
ARM-NAMES.md + 323 plain arm), batch32 seq256, 3000 steps, tail-avg
snaps 2400..3000 step100, primary metric tail_val_ppl (tail-avg
val64, eval seeds 90000..90063), raw val64/val10 + test secondary.
All arms autocast-fp16+compile stack (TRAINER-DEFAULTS.md), FLA fp16
scan, beta raw sigmoid-in-kernel, disable_recompute.

- loopcore (candidate): d255 H4 dk32 dv64, 6 unique blocks =
  prelude blocks[0:2], tied core blocks[2:4], coda blocks[4:6].
  Forward: h = prelude(emb(x)); s = h (injection source);
  for r in 0..R-1: h = h + alpha[r]*s; for j in 0..1:
  h = core[j]( h*(1+film_gamma[r,j]) + film_beta[r,j] );
  after r=0, aux exit logits = ln_f(h) @ emb.weight.t().
  Then h = coda(h); logits = ln_f(h) @ emb.weight.t().
  film_gamma/film_beta: parameters shape (3,2,d), zero-init
  (near-identity FiLM at init); alpha: shape (3,), zero-init
  (injection off at init, learned). FiLM/alpha in nodecay group.
  Training R: sampled per training step (whole batch one R),
  uniform {2,3}, deterministic generator seeded by (seed, step) so
  loopcore/nocond/loophalf at the same seed see the same R sequence.
  Loss = CE(final) + 0.1 * CE(aux exit after first core iteration).
  Eval protocol declared pre-launch: PRIMARY eval R=2 (matches
  unrolled8 depth and the 1.33x compute/state claim); SECONDARY
  eval R=3 reported for tail and raw val64, never banded. Aux loss
  is training-only; eval MACs exclude it, train MACs include it.
- plain (decisive baseline, stage1+2): frozen plain, d255 H4 dk32
  dv64 6blk, lr 2.5e-3 inherited, no probe. Identical block/emb init
  to loopcore at same seed (FiLM/alpha zero-init consume no RNG and
  are created after blocks), so stage1 gap0 is paired-init.
- nocond (dumb-loop control, stage2 only): identical to loopcore
  (same sandwich, R sampling, aux loss 0.1, fresh state/iteration)
  minus FiLM and minus input injection (no film/alpha params).
  Isolates conditioning vs looping alone.
- unrolled8 (tying-cost control, stage2 only): d255 H4 dk32 dv64,
  8 unique blocks, no loop/FiLM/injection/aux. Same eval depth,
  eval MACs and state as loopcore R=2; 1.281x plain stored bytes.
  lr declared: inherited 2.5e-3 (plain shape/recipe, deeper; no
  probe — plain-family lr has chosen 2.5e-3 every leg, LEG-STRUCTURE
  inheritance; divergence fallback declared in stage2 spec if it
  diverges, ranked fallback 1.25e-3).
- loophalf (loop-half, distinct-hypothesis diag, stage1 seed0 +
  stage2 seed1): same sandwich/FiLM/injection/aux/R sampling as
  loopcore at d160 H3 dk32 dv64, 6 unique blocks. Half-storage
  allocation variant: 0.497x plain stored bytes, state at R=2
  exactly plain (49,152), eval MACs R=2 0.628x plain. Tests whether
  looping at half storage already reaches plain-class quality
  (vessel-relevant even if loopcore itself kills). lr declared:
  inherits loopcore probe-winner lr in stage1 (same mechanism,
  diag not banded; saves a probe round per LEG-STRUCTURE diag
  inheritance), same lr seed1 stage2.

## Bytes / params / MACs / state audit (computed by code Dec 20)

Counter: stored bytes = params*2 (bf16, plain convention; no
quantized arm in 324). MACs/tok = block-pass mat elements
(Wq+Wk+Wv+Wgate+Wo per pass) + tied head 1153*d, the 314/323
convention (Wbeta/Walpha excluded, as in prior legs; FiLM elementwise
excluded, declared). State floats = passes * H*dk*dv (fresh state
per pass, retained per pass for streaming decode). Plain reproduces
1,876,641 params / 3,753,282B / 1,860,735 MACs / 49,152 state
exactly, so the counter is the same instrument. Loopcore storage is
plain + FiLM/alpha 3,063 params (+0.16%, 6,126B) — declared, not
hidden; the absolute band absorbs it.

| arm | shape | params | stored B | vs plain | MACs eval R2 | MACs train avg R{2,3}+aux | state R2 | state vs plain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain | d255 H4 6blk | 1,876,641 | 3,753,282 | 1.000 | 1,860,735 | 1,860,735 | 49,152 | 1.000 |
| loopcore | d255 H4 2+2loop+2 | 1,879,704 | 3,759,408 | 1.002 | 2,382,975 (1.281x) | 2,938,110 (1.579x) | 65,536 | 1.333 |
| nocond | d255 H4 2+2loop+2 no cond | 1,876,641 | 3,753,282 | 1.000 | 2,382,975 (1.281x) | 2,938,110 (1.579x) | 65,536 | 1.333 |
| unrolled8 | d255 H4 8blk | 2,404,013 | 4,808,026 | 1.281 | 2,382,975 (1.281x) | 2,382,975 (1.281x) | 65,536 | 1.333 |
| loophalf | d160 H3 2+2loop+2 | 931,755 | 1,863,510 | 0.497 | 1,167,520 (0.628x) | 1,474,880 (0.793x) | 49,152 | 1.000 |

Block-pass compute at R=2 is 8/6 = 1.333x plain; eval MACs ratio is
1.281x because the tied head is paid once. Train MACs are higher
(random R avg 9 passes + aux head every step) and declared above —
storage-matched claim only, compute/state declared not matched,
same honesty class as 314. R=3 secondary: loopcore eval MACs
2,905,215, state 81,920 (1.667x plain); loophalf eval MACs
1,413,280, state 61,440. State bytes fp32 = floats*4 (loopcore R2
262,144B, plain/loophalf 196,608B); int8 resting = floats*1.

## Staging (LEG-STRUCTURE, stage1 launched alone)

Decisive baseline = plain (binding promote gap is vs plain; final
bands are absolute + nocond/unrolled8-relative, both stage2 arms).
Deviation from LEG-STRUCTURE in-session continuation, declared
(321/322/323 precedent): stage1 kernel runs loopcore probes +
loopcore seed0 + plain seed0 + loophalf seed0 (distinct-hypothesis
diag), full 3000 horizon each, and stops; promote decision recorded
in summary; stage2 is a separate push by a later driver tick.
- Stage1 promote: gap0 = plain seed0 tail64 - loopcore seed0
  tail64 (R=2 primary) > -0.02, AND loopcore post-train leak gate
  passes. Gap0 <= -0.02 = KILLED-STAGE1 (full-horizon seed0;
  seed1/nocond/unrolled8 not run; claims nothing about the
  nocond/unrolled8 bands). Loophalf diag never affects promote.
- Stage2 (promoted only, declared here, not launched now):
  loopcore seed1 + plain seed1 (lrs inherited: loopcore probe
  winner, plain 2.5e-3, no re-probe) + nocond seed0+seed1 (probes
  {1.25,2.5}e-3 x400 + extensions in stage2 kernel before its
  headline) + unrolled8 seed0+seed1 (lr 2.5e-3 inherited declared
  above) + loophalf seed1 (loopcore-winner lr inherited).
  Summary proof-324-stage2-summary.json with 2-seed means (stage1
  seed0 carried for loopcore/plain/loophalf), top-level
  pass_band_loopcore_val_max 3.4583 so arch-tick derives the
  absolute gate, control_arms nocond band 0.02 / unrolled8 band
  -0.03 in verdict_spec.
- No PASS verdict before stage2 completes. Summary files:
  proof-324-summary.json (stage1), proof-324-stage2-summary.json.

## LR probes (trimmed, candidate only stage1)

Loopcore 2 lrs {1.25, 2.5}e-3 x 400 steps, schedule_steps=3000,
seed0, probe metric raw val64 at R=2. Extensions pre-registered
(LEG-STRUCTURE): margin <0.015 -> extend both probes to 600 steps;
edge win by >=0.05 -> add outside lr (5e-3 if 2.5e-3 wins, 6.25e-4
if 1.25e-3 wins) x400. Headline lr = probe-best; divergence fallback
to next ranked lr, stubs written. Plain lr inherited 2.5e-3 (no
probe). Loophalf inherits loopcore winner (declared above). Nocond
probes in stage2 kernel, same protocol. Unrolled8 lr inherited
2.5e-3 (declared above).

## Bands (pre-registered QUEUE row, never moved)

PASS (after stage2, 2-seed tail64 means at R=2 primary, all must
hold):
- (a) loopcore tail64 <= 3.4583, AND
- (b) nocond tail64 - loopcore tail64 > 0.02, AND
- (c) loopcore tail64 - unrolled8 tail64 <= 0.03 (within 0.03 of
  unrolled8), AND
- (d) candidate seed1 leak gate passes.
Any band failing = KILLED. Note declared at lock: 3.4583 on tail64
is stricter than +0.05 vs current plain tail64 ~3.544 (323 stage2
plain 3.5444; +0.05 would be ~3.494) — kept as written, not
softened. Control band locked 0.0235 (Q-noise-floor, SE_diff_2v2
0.01177) applies to separation claims: band (b) at 0.02 sits inside
it, so a (b) gap in (0.02, 0.0235] is PASS-by-band, not separated —
verdict wording must say so, separation claim would owe a third
seed. Same reading for (c) margin within 0.0235 of its edge.
Loophalf: diagnostic only, gaps vs plain/loopcore reported against
0.0235, no band. R=3 eval: reported only, no band.
verdict_spec carries candidate/plain/control arms + absolute max so
arch-tick parses stage2; stage1 summary arch-tick arithmetic will
read KILLED (nocond/unrolled8 not yet run) while the run writes
STAGE1-PROMOTE/KILLED-STAGE1 — stage1 verdict is the promote rule,
not the final bands (323 mismatch precedent, opposite sign).

## Verify gates + stability review (in-kernel, record-and-continue)

Pre-training asserts (fail before spend): params/bytes/state exact
per audit table all 5 arms (nocond/unrolled8 constructed for audit
even though stage2-only); loopcore bytes <= 1.002x plain; loophalf
bytes < 0.51x plain and state R2 == plain; cosine schedule
multipliers (1.0@100, ~0.55@1550, 0.1@3000); wd groups (trunk/head
0.01, holders+FiLM+alpha nodecay); batch identity preloaded ==
batch(seed); FLA fp16 equiv vs fp32 chunkwise at dk32/dv64
(out_rel <0.02, T=256/130); init determinism per stage1 arm at
seed0; paired init: loopcore/nocond/plain shared emb+block params
identical at seed0, FiLM/alpha exactly zero; R-sampling sequence
identical across loop arms at same seed and both R values occur;
leak future-swap at init <1e-5 for loopcore (R=2 and R=3), plain,
loophalf, and leaky loopcore (reversed-scan core) must FAIL;
RF lag7/100 >0; grad probe: emb/block/FiLM/alpha grads >0 after one
training step with aux loss (FiLM/alpha must actually train),
dead holders grad None.
Post-training gates RECORD pass/fail fields, never assert-crash a
finished leg (321 attempt1 lesson): tail snaps count, post-train
leak (<1e-5, R=2 primary; R=3 leak also recorded), R=3 secondary
tail/raw val64 recorded either way, FiLM/alpha final norms recorded
(conditioning engagement evidence, no band). No packed/shuffled
gate: no quantization in 324. Leak fail-loud via *_pass=False +
summary verify_gate_failures; driver blocks promotion on genuine
leak failure.
Timing guard measures loopcore/plain/loophalf s/step and projects
worst-case stage1 total (probes worst 1600 loopcore steps + 3
headlines x3000 + compile/verify/eval slack), abort >5400s.
No early-kill@1500.
Stability: loop gradient path is 8-10 block-passes with tied core
weights receiving summed gradients from 2-3 iterations (effective
core lr multiplier ~R, probes cover it; clip 1.0); FiLM near-identity
zero-init and alpha zero-init mean step-0 model = tied-depth plain,
no conditioning shock; aux weight 0.1 small vs final CE, aux head
shared ln_f/emb (no extra head params to destabilize); R sampling
per-step uniform {2,3} (no curriculum, both depths trained from
step 0, eval R=2 is in-distribution); fresh state per iteration
bounds recurrent state blow-up to one pass; scaler-skip abort >2%,
non-finite logged every 50 steps; lr vs 3000 horizon via probes.

Expected JSON stage1: 2-4 probes + 3 headline + 1 summary = 6-8.
Stage2 (if promoted): loopcore/plain/loophalf seed1 + nocond
probes/headlines both seeds + unrolled8 both seeds + 1 summary.

## Result

Stage1 build/launch Dec 20, 2026: see STATE.md head + QUEUE
Q-proof-324 row for push/RUNNING times and ETA (recorded at launch;
this spec locked before push, bands unchanged).
