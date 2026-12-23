# 377 MIXTURE OF DEPTHS (spend depth where the token is hard)
DESIGNED Dec 23, 2026 ~00:42 EST mechanism-first (driver design
worker, queue-shallow depth0; direction check Dec 22 binding: no
KD schedule/source/ensemble/merge variants). Slot: PC after 376,
free only, spend $150.4/$200.

Claim: every token gets identical depth through all 10 blocks,
so easy tokens (predictable continuations) burn the same compute
as hard ones and the trunk cannot specialize depth on difficulty.
mod384 puts a per-token router at block 4 output: tokens scoring
sigmoid(router.h) > 0.5 (locked threshold) take blocks 5-8 TWICE
(second pass same weights, residual stream continues), tokens
below bypass blocks 5-8 entirely (residual identity); blocks
1-4 and 9-10 always run. At the locked 50% target rate, average
block-applications per token = champion's (0.5x2 + 0.5x0 = 1 per
routed block), so this is compute reallocation, not extra
compute. Aux loss locked: 0.01 x (batch routed-rate - 0.5)^2,
added to student loss only. Lineage honest: mixture-of-depths
is published and was probed early at other shapes (104); ours is
threshold-routed double-depth inside the exact byte-charged
ternary ghost champion, never tested at champion scale/recipe.
Training implementation may compute dense and mask (quality
test); realized routed rate recorded every eval, engagement gate
rate in [0.35, 0.65] or verdict records router collapse either
way. Vessel note: routed depth breaks fixed-shape graph decode
for blocks 5-8; disclosed in verdict, bands judge quality.

Byte ledger vs cap 3,442,470B: champion ghost384 params
12,486,000, est-coded 3,443,486B (367 precedent, coded saving
>=8% gated, entropy noise disclosed). Router = 384 weights + 1
bias, fp16 stored = 770B. Paid by MLP h trim of 1 (locked):
saves 3 x 384 x 10 = 11,520 ternary params = ~3,180B est-coded
at 0.276 B/param. Net est-coded <= 3,443,486 - 2,410 =
~3,441,076B <= cap 3,442,470B. Launcher verifies est-coded
<= cap pre-push, locks exact h; unverified arithmetic = no
launch under this number.

Causal / no-leak: router score uses only the token's own block-4
hidden state (itself causal); threshold is per-token independent
— NO top-k ranking across the sequence (that would let future
tokens decide a past token's depth). Aux loss uses batch rate
only as a training scalar, never at eval. Leak probe <1e-5
mandatory incl. router path.

Arms: mod384 as above, ghost recipe 0.5*CE + 0.5*T^2*KL T=2,
shared teach512 in-leg discarded (teacher compute disclosed),
AdamW 3000 steps batch32 seq256 WSD warmup100 wd0.01 tail-avg64;
ghost384 in-leg exact champion same recipe/teacher/steps.
Identical init stream where shapes allow + batches. lr probe
mod384 only {0.625,1.25,2.5}e-3 x400 (routing changes
optimization; control lr inherited), fail-fast on router-rate
collapse (<0.1 or >0.9 sustained in probe = probe fail recorded,
no threshold rescue). Gates: leak0, packed match, coder
round-trip, coded saving >=8%, checkpoints. Seed1 only on
PROMOTE. Diagnostics recorded not gated: routed rate, loss on
routed vs bypassed tokens, eval-only force-all-single-pass
ablation delta.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - mod384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No threshold,
  routed-block, aux-weight, rate-target, or h rescue.

Predicted gap +0.016 (range -0.02..+0.04), P(PASS) ~20% vs
recent base rate (1 pass in 330-366): real compute mechanism,
discounted for router-collapse and 3000-step horizon risk
(router may not specialize in time; 373 tests horizon separately).
Scaling-potential: depth reallocation gains grow with depth and
context; seq256/10 blocks may understate it, flag on kill,
bands honored here. Champion ghost384 3.2801 stands.
