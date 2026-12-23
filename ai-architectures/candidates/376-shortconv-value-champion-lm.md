# 376 SHORT-CONV VALUE PATH (local mixing before the state write)
DESIGNED Dec 23, 2026 ~00:42 EST mechanism-first (driver design
worker, queue-shallow depth0; direction check Dec 22 binding: no
KD schedule/source/ensemble/merge variants). Slot: PC after 375
(370>371>372>373>374>375>376), free only, spend $150.4/$200.

Claim: the champion trunk (263 pure DeltaNet shape) writes each
token's raw value projection into the delta state with no local
context mixing, so the state must spend capacity encoding what a
4-token window would give for free (word pieces, local syntax).
Published Gated DeltaNet keeps a short causal depthwise conv on
q/k/v for exactly this; the pure shape dropped it and it has
never been re-tested byte-charged at exact champion scale inside
the ghost recipe. conv384 adds ONE depthwise causal conv, kernel
4, on the value path only (v dim H6 x dv64 = 384 channels, every
block, left-pad 3, no bias, ternary STE same rule as trunk,
SiLU after as champion v activation order locked in launch note).
Mechanism is the variable; ghost recipe is only the training
method. Novelty honest: short conv is published; ours is the
byte-charged value-only reinsertion into the exact entropy-coded
ternary ghost champion vs in-leg control.

Byte ledger vs cap 3,442,470B: champion ghost384 params
12,486,000, est-coded 3,443,486B (367 ledger precedent; actual
coded ~3,442,7xx, entropy noise disclosed, coded saving >=8%
gated). Conv params 384ch x 4 x 10 blocks = 15,360 ternary,
charged at champion est-coded rate 0.276 B/param = ~4,239B.
Paid by MLP h trim of 2 (locked): saves 2 x 3 x 384 x 10 =
23,040 ternary params = ~6,359B est-coded. Net est-coded
<= 3,443,486 - 2,120 = ~3,441,366B <= cap 3,442,470B. Launcher
verifies est-coded <= cap pre-push and locks exact h; if the
arithmetic does not verify, leg does not launch under this
number (no silent h rescue).

Causal / no-leak: conv taps t-3..t only, left padding, no future
tap; state write at t sees only tokens <= t. Leak probe <1e-5
mandatory incl. conv path (perturb future tokens, past logits
must not move).

Arms (per seed, identical init stream where shapes allow +
batches): conv384 as above, ghost recipe 0.5*CE + 0.5*T^2*KL
T=2, shared teach512 (trained in-leg, discarded, teacher compute
disclosed not equal-compute, 345 precedent), AdamW, 3000 steps,
batch32 seq256 WSD warmup100 wd0.01 tail-avg64. ghost384 in-leg
control: exact champion shape/ledger, same recipe/teacher/steps.
lr probe conv384 only {0.625,1.25,2.5}e-3 x400 before proof
(new path changes optimization; control lr inherited 1.25e-3),
fail-fast state-norm blow-up guard. Gates: leak0, packed match,
coder round-trip, coded saving >=8%, checkpoints both
students/seeds. Seed1 only on PROMOTE. Diagnostic recorded not
gated: eval-only zero-conv ablation tail64 delta (decorative if
<0.005, verdict says so even on PASS).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (ghost384 - conv384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.3036 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No kernel-size,
  q/k placement, h, or activation rescue under this number.

Predicted gap +0.020 (range -0.01..+0.045), P(PASS) ~25%
against the recent base rate (1 pass in 330-366, ghost-tweak
lane 0-for-7; this is a real missing-component mechanism with
published support, discounted for h-trim cost and seq256).
Scaling-potential: local mixing matters more, not less, at
larger width/context; a sub-band positive here flags conv as
trunk furniture for scale-up, bands honored at this scale.
Champion ghost384 3.2801 stands until a PASS replaces it.
