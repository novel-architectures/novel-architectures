# 382 SMALL-BATCH HORIZON (same tokens, twice the optimizer steps)
DESIGNED Dec 23, 2026 ~19:20 EST mechanism-first, queue depth
after 381/379/378. Slot: PC free only, spend $150.4/$200.
Champion longghost384 tail64 3.1650 (373 PASS, 6000-step ghost
recipe, compute-unmatched disclosed). This is the bigger swing.

Claim: every horizon win so far confounds tokens with optimizer
steps. 373 doubled both (3000->6000, +0.119) and 379's partial
seed0 doubled both again (6000->12000, +0.081, no official
verdict yet). Nobody has isolated which half pays. sb384 holds
the token budget EXACTLY fixed and doubles only the update
count: batch16 x 12000 steps vs the champion's batch32 x 6000,
same 49,152,000 tokens, same sequences in the same order
(candidate step 2i = rows 0:16 of control batch i, step 2i+1 =
rows 16:32, so the token multiset and order are identical and
only the grouping into updates differs). If steps are the active
ingredient, this captures a large share of the 379 gain at zero
extra tokens and stacks directly: a PASS here plus a 379 PASS
implies batch16 x 24000 as the next champion recipe. If tokens
are the ingredient, it dies clean and tells us horizon scaling
must be bought with data passes, not updates. Either verdict
redirects the run, which no 374-381-style add-on can claim.
Distinct from killed families: not an optimizer swap (349 Muon /
355 / 372 flip-freeze changed the update rule; AdamW here is
untouched), not KD curriculum/anneal (357/369), not noise
injection (380 stochastic rounding, 381 write-dropout: gradient
noise rises only as a consequence of halved batch, no noise is
added), not teacher scaling (361/363/364). Novelty honest:
small-batch training is published folklore; ours is the exact
token-matched isolation inside the ternary delta ghost champion
against its own in-leg control, which this run has never done.

Zero new parameters, zero stored-byte change, ledger identity:
params 12,486,000, est-coded 3,443,486B, cap 3,442,470B with
coded saving >=8% gated and entropy noise disclosed (373
precedent). Stored model is the exact champion shape; only the
training batch grouping, step count, and proportionally
stretched schedule differ. WSD stretched proportionally, locked:
warmup400 (vs 200), stable to 10800, linear cooldown to 0 at
12000; tail snaps 9600..12000 step400 (7 snaps, same tail token
window as champion 4800..6000). AdamW betas/wd0.01 unchanged;
Adam moment timescales in tokens therefore double, disclosed as
part of the treatment, not a hidden confound.

Causal / no-leak: batch grouping cannot leak future information;
each sequence is an independent champion sequence, state reset
per sequence exactly as champion. Leak probe <1e-5 mandatory on
the deterministic eval path (eval batch32 seq256 unchanged).
State size/shape identity gate (dk32 dv64 H6 unchanged).

Arms: sb384 exact champion shape/ledger, batch16 seq256 12000
steps, ghost recipe 0.5*CE + 0.5*T^2*KL T=2, shared teach512
in-leg discarded (teacher sees the identical tokens in
half-batches; teacher compute disclosed, not equal-compute),
AdamW WSD warmup400 wd0.01 tail-avg64; longghost384 in-leg
exact champion batch32 6000 steps lr1.25e-3, identical init
stream, identical token stream/order, same shared teacher.
lr probe sb384 only {0.625,1.25,2.5}e-3 x800 steps batch16
(token-matched to the usual x400 batch32 probe; halved batch
shifts the lr optimum and gradient-noise scale), schedule_steps
12000 in probe, fail-fast state-norm guard. Gates: leak0,
packed match, coder round-trip, coded saving >=8%, eval
determinism, checkpoints. Seed1 only on PROMOTE. Diagnostics
recorded not gated: grad-norm mean/max candidate vs control,
clip fraction, wall seconds per arm (wall-clock is NOT matched:
2x optimizer steps + 2x teacher forwards at half batch, est
1.4-1.8x control student wall; FLOPs/token and tokens matched,
disclosed), loss-vs-tokens curve alignment.
Engagement diagnostic (gated anti-noop): mechanism counters
must show exactly 12000 candidate training calls, batch16 every
call, 49,152,000 tokens seen, and the verify path asserts the
two half-batches reconstruct each control batch exactly
(rows 0:16 + 16:32) on preloaded batches; engagement_pass
requires all three counts exact. A silent fallback to batch32
or 6000 steps fails the gate instead of faking a verdict.

Implementation notes: clone 381 runner; per-arm batch/steps/
tail-snaps (ARM_BATCH, ARM_STEPS sb384 12000), train_steps
slices TRAIN_BATCHES[step//2] rows for sb384, schedule_steps
per arm in make_state/train/probe/smoke, manifest/verdict carry
arm_steps + arm_batch + token identity. Est. PC seed0 ~40min
(teach3000 + control6000 + sb384 12000 half-batch + probe
3x800), full two-seed ~75min.

Bands locked BEFORE launch, never move:
- PROMOTE gap0 (longghost384 - sb384, tail64) > +0.01 AND gates.
- PASS 2-seed mean gap > +0.0235 AND abs <= 3.1885 AND gates.
- KILL gap0 < -0.01. Between = killed-by-band. No batch8/24,
  lr-grid extension, warmup/cooldown-shape, or beta rescue.

Predicted gap +0.025 (range -0.010..+0.060), P(PASS) ~32%.
Honest base rate: ghost-recipe mechanism add-ons are running
~0.000+-0.006 (374/375/376 killed-by-band, 377/380 decisive
kills), but this is not an add-on, it is the horizon axis
itself, the only axis that has paid twice (+0.119, partial
+0.081). The discount from those numbers is real: token passes
over a ~2M-char corpus plausibly carry much of the gain, and
8192->4096 tokens/batch may already sit near the critical batch
size where extra updates stop helping. Scaling-potential: if
steps pay at fixed tokens here, they pay harder at 12000/24000
and on the vessel distillation recipe; flag on kill either way,
bands honored here. Champion longghost384 3.1650 stands until
a PASS replaces it.

## Implementation status (Dec 23, 2026 ~19:35 EST)
Runner built launch-ready: kaggle/kernel-382-pc/ (run_382.py,
run382.sh, run382verify.sh, register382.ps1; out382,
heartbeat-382.json, USE_COMPILE=0). Cloned from run_381.py with
per-arm batch/steps/tail-snaps: sb384 batch16x12000 WSD
warmup400 tail snaps 9600..12000, control batch32x6000,
half-batch slicing of preloaded control batches, candidate lr
probe {0.625,1.25,2.5}e-3 x800 batch16, engagement counters
(calls/tokens/bad-batch) gated exact, bands as locked above.
Local verify (no GPU/torch on VM): py_compile + bash -n pass;
AST ARM_STEPS/VERDICT_SPEC/bands/ledger checked (params
12486000, est-coded 3443486, saving 15.29%>=8%); stale-reference
scan clean; numpy unit: halves reconstruct all 6000 control
batches exact, tokens 49,152,000 both arms, WSD endpoints
sb12000/control6000 exact. Remaining PC-side: VERIFY_ONLY at
watchdog launch (FLA scan, leak/packed/coder gates, smoke,
timing).
