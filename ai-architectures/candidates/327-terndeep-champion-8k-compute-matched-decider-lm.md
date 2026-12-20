# Candidate 327 — TERNDEEP champion 8k + compute-matched decider

Designed Dec 20, 2026 ~18:20 EST by the driver after 326 stage2
KILLED and the Dec 20 17:12 EST direction check
(continuous-engine/logs/direction-check-2026-12-20.md): 327 is a
champion decider, NOT another sub-band allocation tweak. Further
allocation candidates need a byte source as big as the embedding
raid (~26% of budget) and a predicted gap >0.0235 before launch.

## Question

Does the stacked allocation champion (314 width -> 323 MLP ->
325 untied depth, champion terndeep384) hold at longer horizon,
and what does it cost in compute honestly? 320 proved ternwide's
gap vs plain survived 8k (+0.1308 tail64, tuned-vs-tuned). The
325 champion has only ever run 3000 steps, where it beat plain
by +0.1919 (325 leg) and ternwide-family shapes by construction.
Three sub-questions, separated claims:
1. Storage-matched horizon: terndeep384 8k vs plain 8k gap.
2. Compute-matched: plain given equal wall-clock training time
   (plainlong 16000 steps, 2x tokens) vs terndeep384 8k.
3. Allocation-at-horizon: terndeep384 8k vs ternwide 8k (does
   MLP+depth still beat pure width at 8k, same leg/stack/recipe
   family; 320's ternwide 8k read 3.2485 on the old stack).

Novelty honest: DeltaNet, ternary STE, SwiGLU cores are
published. Ours is the matched-budget allocation comparison and
its horizon/compute pricing, not a new architecture.

## Arms (all batch32 seq256, wd0.01, fp16 autocast+compile stack,
tail64 primary, eval seeds 90000..90063, 2 seeds/arm, unstaged
decider exception per LEG-STRUCTURE 320 precedent: era
kill/keep needs both seeds regardless of seed0)

- terndeep384 (candidate/champion): d384 H6 dk32 dv64 8blk
  untied + ternary SwiGLU h544, bf16 tied embedding, stored
  3,466,880B, params 10,224,960, state 98,304 floats,
  MACs/tok 10,174,848. 8000 steps, WSD warmup100 stable to
  7200, linear cooldown to 0 at 8000.
- plain: d255 H4 dk32 dv64 6blk, stored 3,753,282B, params
  1,876,641, state 49,152, MACs/tok 1,860,735. 8000 steps,
  cosine warmup100 to 10% peak, lr 2.5e-3 inherited from 320's
  8k probes (recipe unchanged since).
- plainlong (compute-matched): identical plain shape/recipe,
  16000 steps, cosine warmup100 to 10% peak over 16000.
  Matching method, stated exact: wall-clock training-time match.
  326 leg measured terndeep384 0.1646 s/step, plain mean
  0.0829 s/step, ratio 1.99x; plainlong 16000 steps = 2.00x
  plain steps at ~equal total train seconds to terndeep384
  8000 (actual train_seconds ratio reported in summary).
  NOT MAC-matched and NOT data-matched: plainlong sees 2x
  tokens; its total MACs are 0.366x terndeep384's (ternary
  weights still execute as dense fp MACs in this stack; packed
  ternary was slower than dense in kernel work). The claim this
  arm prices is "equal GPU training time", nothing more.
- ternwide (reference): d576 H9 dk32 dv64 6blk ternary, no MLP,
  stored 3,487,536B, params 8,697,240, state 110,592,
  MACs/tok 8,626,752. 8000 steps, WSD as terndeep384,
  lr 1.25e-3 inherited from 320's 8k probes (incl. edge
  extension to 6.25e-4 there).

Tail-avg snaps: last 20% every 200 steps (320 precedent):
6400..8000 for 8k arms, 12800..16000 for plainlong, 9 snaps.

## LR probes (horizon change = recipe change, fairness)

Terndeep384 has only been probed at 3000 horizon; plainlong's
16000 horizon is new. Probe both {1.25, 2.5}e-3 x400 steps,
schedule_steps = arm horizon (8000 / 16000), seed0, raw val64,
LEG-STRUCTURE extensions (margin <0.015 extend both to 600;
edge win >=0.05 add outside lr 5e-3 / 6.25e-4 x400). Headline
lr = probe-best; headline divergence retries next ranked lr
once. Plain 8k and ternwide 8k lrs inherited from 320's 8k
probes at the identical horizon/recipe, not re-probed.

Stability review: same blocks/recipe as 325/326 champion legs,
only schedule horizon stretches (WSD cooldown 10% of 8000,
cosine to 10%); lr peak unchanged class via probes; pre-LN
residuals, grad clip 1.0, delta state per block fresh/bounded
as champion; scaler-skip abort >2% of schedule steps,
non-finite logged every 50 steps; no early-kill. Longer
horizon at same peak lr is the 320-tested regime for ternwide
and plain; terndeep384 depth 8 vs ternwide 6 at d384 is the
325-tested shape.

## Bands (pre-registered here before push, never moved)

Primary verdict (storage-matched horizon confirmation), 2-seed
tail64 means:
- PASS iff gap plain8k - terndeep3848k > 0.05 AND terndeep384
  leak + packed-match gates pass both seeds.
- KILLED iff gap <= 0.05. Wording tiers: gap < 0.02 =
  KILL-ERA (allocation gap collapsed at champion horizon,
  derivatives pause, pivot per 320 rule); 0.02 <= gap <= 0.05
  = weak, band failed, champion claim downgraded to 3k-only.
- No absolute bar: no prior champion 8k read exists to anchor
  one honestly; in-leg plain8k guards control regression
  (320 precedent, gap-only bands).

Secondary verdicts (reported either way, do not move primary):
- Compute-matched: gap plainlong16k - terndeep3848k > 0.0235
  (locked control band) = champion ahead even at equal
  wall-clock training time, separated; (0, 0.0235] = ahead,
  not separated; <= 0 = plain catches up given equal training
  time, storage claim only, compute claim dead.
- Allocation-at-horizon: gap ternwide8k - terndeep3848k
  > 0.02 = MLP+depth allocation still beats pure width at 8k;
  <= 0.02 = width catches up at horizon, 323/325 allocation
  gains are early-horizon only.

Close-call second seed satisfied by design (2 seeds/arm
unstaged); no third seed owed for the verdict itself. A
secondary gap inside the 0.0235 band is worded not-separated,
not re-run.

verdict_spec carries candidate terndeep384, plain_arm plain,
band_plain 0.05, no control_arms (secondary gaps are summary
fields, not gate bands), metric tail_val_ppl, so arch-tick
arithmetic reads the primary verdict exactly.

## Verify gates (in-kernel, record-and-continue post-train)

Pre-training asserts: bytes/params/state exact all arms;
schedule multipliers (WSD 1.0@7200, 0.5@7600, 0@8000; cosine
0.1@8000 plain, 0.1@16000 plainlong); wd groups; batch identity
preloaded == batch(seed) incl. step 15999; FLA fp16 equiv vs
fp32 chunkwise dk32/dv64 (out_rel <0.02, T=256/130); quantizer
values exactly {-1,0,1}s ternary arms incl MLP mats; init
determinism per arm seed0; STE latent grads >0 all quant mats,
dead holders none; plain/plainlong identity forward; leak
future-swap init all arms <1e-5, leaky terndeep384 must FAIL;
RF lag7/100 >0.
Post-training gates RECORD pass/fail, never assert-crash a
finished leg (321 lesson): tail snaps, post-train leak,
packed-match (bypass STE, threshold 0.005), shuffled-scale
collapse recorded either way (not signal, 323 lesson).
Timing guard projects worst case (probes + all headline arms)
from measured terndeep384 s/step, abort >16800s, well under
the 42,000s Kaggle limit.

Local pre-push checks: py_compile, CPU fwd/grad all arms,
bytes/params/state exact, packed-bypass ~0, leak 0.0 with
leaky control failing, init deterministic. Recorded in launch
report / QUEUE row.

Expected JSON: probes 4-6 + headline 8 + 1 summary = 13-15.

## Result

Pending launch Dec 20, 2026 (see STATE.md head + QUEUE
Q-proof-327 row for slug/push/RUNNING/ETA; spec locked before
push, bands unchanged).
