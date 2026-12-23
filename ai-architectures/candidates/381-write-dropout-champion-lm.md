# 381 WRITE-DROPOUT (drop 10% of delta writes in training)
DESIGNED Dec 23, 2026 ~15:55 EST mechanism-first, queue depth
after 380. Slot: PC after 380, free only, spend $150.4/$200.
Champion longghost384 tail64 3.1650 (373 PASS, 6000-step ghost
recipe, compute-unmatched disclosed).

Claim: at 6000 steps the student sees ~49M tokens over a ~2M
char corpus, and every token writes into every head's delta
state at full learned beta. The state can over-specialize to
exact write sequences seen in training. wd384 applies
write-dropout in TRAINING only: each (token, head, block) write
is independently dropped with locked p=0.10 by zeroing that
write's beta before the scan, with surviving betas rescaled by
1/(1-p) and clamped at 1.0 (clamped fraction recorded), so the
expected write rate matches the champion while any single
training trajectory has a randomly thinned write stream. The
model must store associations redundantly enough that missing
writes do not break reads, which is exactly the robustness the
eval state needs. Eval uses full champion writes, stored model
identical shape/ledger. Distinct from killed families:
uncalibrated update-skipping was an inference/compute skip
(this is training regularization, eval untouched), 242
stochastic depth killed at screen scale on a conv shape (whole
blocks dropped; this drops individual state writes inside the
delta rule, a different granularity and mechanism), 374
timescale heads / 375 state highway (decay/state-sharing, not
write stochasticity), 377 mixture-of-depths (compute routing),
378 sparse keys (write geometry). Novelty honest: dropout is
published; ours is per-write beta dropout inside the exact
ternary delta ghost champion at the 6000-step recipe vs in-leg
control.

Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (373
precedent). Drop mask is runtime-only from the training RNG;
nothing stored. Locked p=0.10 all blocks/heads/steps, no
anneal (anneal would be a schedule rescue axis).

Causal / no-leak: mask is independent per (token, head, block),
depends on no token content and no future position; dropping a
write cannot leak future information into earlier reads. Leak
probe <1e-5 mandatory on the deterministic eval path.
State size/shape identity gate (dk32 dv64 H6 unchanged).

Arms: wd384 exact champion shape/ledger + write-dropout
training, ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared
teach512 in-leg discarded (teacher compute disclosed, not
equal-compute), AdamW 6000 steps batch32 seq256 WSD warmup200
wd0.01 tail-avg64 (exact longghost384 champion recipe);
longghost384 in-leg exact champion, same recipe/teacher/steps,
identical init stream + batches. lr probe wd384 only
{0.625,1.25,2.5}e-3 x400 (write noise changes gradient
variance and effective state load; control lr inherited
1.25e-3), fail-fast state-norm guard. Gates: leak0, packed
match, coder round-trip, coded saving >=8%, eval-determinism
gate (two eval forwards bitwise equal, mask off at eval),
checkpoints. Seed1 only on PROMOTE. Diagnostics recorded not
gated: realized drop rate, beta clamp fraction, state norm per
layer vs control, eval-only write-dropout ablation on the
trained wd384 model (robustness readout: tail64 with p=0.10
mask forced on at eval, averaged over 4 mask seeds).

Implementation notes: mask beta in the block forward before
the FLA scan (training mode + wd arm only), shape
[batch, heads, seq]; no scan change, no kernel change. Verify
path asserts realized drop rate within 0.10+-0.01 on a
synthetic batch and eval mask identity. Est. PC seed0 ~30min
(teach3000 + 2x6000 KD students at 373 pace), full two-seed
~55-60min; lr probe adds ~3x400 steps candidate-only (~2min).

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (longghost384 - wd384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.1885 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No p-value,
  rescale on/off, per-layer, or anneal rescue.

Predicted gap +0.007 (range -0.015..+0.028), P(PASS) ~11%.
Honest base rate: ghost-recipe add-ons are running
~0.000+-0.006 (374/375/376 all killed-by-band) and dropout-
family screens have died before at other shapes; the one
thing in its favor is the horizon change — at 6000 steps with
heavy corpus repetition, regularization has more to bite on
than it did at 3000, and write-level noise targets the state
specifically rather than the residual stream. Scaling-
potential: write redundancy matters more at longer context /
higher state load; seq256 may understate it, flag on kill,
bands honored here. Champion longghost384 3.1650 stands until
a PASS replaces it.

## Implementation status (Dec 23, 2026 ~16:05 EST)
Runner built launch-ready: kaggle/kernel-381-pc/ (run_381.py,
run381.sh, run381verify.sh, register381.ps1; out381,
heartbeat-381.json, USE_COMPILE=0). Derived from run_378.py
(probe + exact-ledger layout) grafted with 379 ARM_STEPS:
students wd384/longghost384 6000 WSD warmup200 tail snaps
4800..6000, shared teach512 3000 decoupled, candidate-only lr
probe {0.625,1.25,2.5}e-3 x400, bands as locked above
(abs<=3.1885). Mechanism: write_dropout_beta in Block forward,
training mode + wd384 only, per-(token,head,block) beta mask
p=0.10 pre-scan, survivors /(1-p) clamped 1.0, eval full
writes. Engagement: GPU counters realized drop rate, clamp
fraction, beta mean pre/post, windows every 500 headline steps
in summary mechanism_engagement, engagement_pass gated
(drop rate in [0.08,0.12]). Eval-only write-dropout ablation
p=0.10 x4 mask seeds in finalize. Verify adds synthetic drop
rate/rescale/clamp asserts, eval mask-off (stats unchanged),
eval determinism, seeded train-mode future-swap leak.
Local verify (no GPU/torch on VM): py_compile + bash -n pass;
AST ARM_RECIPES/VERDICT_SPEC/ARM_STEPS/bands/ledger checked
(params 12486000, est-coded 3443486, twobit 4065120, saving
15.29%>=8%, S 122880); stale-reference scan clean (no
373/378/379 arm names/paths, no bare ghost384); extracted
write_dropout_beta unit-tested via numpy shim: drop rate
0.0997, survivor rescale exact, clamp<=1, beta mean preserved
0.3034->0.3037. Remaining PC-side: VERIFY_ONLY at watchdog
launch (FLA scan, leak/packed/coder gates, smoke, timing).
