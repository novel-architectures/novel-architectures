# Candidate 202 — 163(c) proof at the anchor lr (5e-3): was the Dec 7 proof failure an lr artifact?

> Designed Dec 11, 2026 (~01:00 EST) from the 201 proof landing.
> Local only, no AWS touched, no Kaggle push, no proof launched —
> spec + queue rows only; the driver manages quota and dispatch.
> SMALL batch, deliberately (Thomas, Dec 3): one well thought out
> experiment beats a million random tests. This is a proof-scale
> re-test of the run's best located finding at a different lr, not a
> new architecture and not a new screen-scale idea: the screen-scale
> search is converged (design batch 201b returned EMPTY Dec 10), and
> the one new measurement since then — 201 — says the Dec 7 proof
> may have been run at the wrong lr. The question is whether the
> depth stack fails at proof scale, or whether the probe-picked lr
> failed it.

## The lr decision (read first — the numbers were checked against disk this turn)

The 200-step LR probe picked 1e-2 for both the 163(c) proof and
the 201 proof (both probes monotone: 163(c) 5.8273 / 5.0925 /
4.8290; 201 6.0421 / 5.0989 / 4.8147). The 201 proof then measured,
in the same config at the same scale, what 1e-2 costs against the
anchor lr 5e-3 — verified from the result JSONs on disk:

- 201 arm (b) = flat 169(c) at d=128/1500, lr 1e-2, seed 0:
  val **3.7650** / test 3.9088
  (`results/proof-201-b-flat-d128-s1500-lr1e-2-seed0.json`).
- Same arm at lr 5e-3: seed 0 val **3.5599**, seed 1 val
  **3.5885**, two-seed mean **3.5742** / test 3.6828
  (`results/proof-201-b-flat-d128-s1500-lr5e-3-seed*.json`).
- LR effect on 169(c): **0.1908** (3.7650 − 3.5742). The seed
  spread at 5e-3 is 0.0286, so the effect is ~6.6x seed noise.
  And 1e-2 did worse than that on the same kernel: it diverged
  (c) phase 1 to NaN at step ~500.

The 163(c) proof ran at the probe-picked 1e-2 and failed:

- 163(c) at d=128/1500, lr 1e-2: seed 0 val **3.8242**, seed 1
  val **3.8092**, two-seed mean **3.8167** / test 3.9374
  (`results/proof-163c-d128-s1500-lr1e-2-seed*.json`). Bar 3.713
  — fails by 0.1037; matched 2-stage control 3.6932 — fails by
  0.1235.

If 163(c) gains what 169(c) gained from the same lr change
(~0.19), it lands at ~3.63 and passes the bar. If it gains only
what plain H-Net gains (the 3.713 bar vs the 3.6932 anchor at
5e-3 differ by 0.02), it lands at ~3.80 and still fails. 163(c)
is the closest cousin of the config where the effect was
measured — same 8-block encoder, same deep decoder, differing
only in the encoder's second-pass mixer (HGRN2 both passes in
163(c) vs HGRN2 pass 1 + vector pass 2 in 169(c)) — so the prior
centers on the larger effect, not the smaller one. This proof
measures which it is. It does NOT re-probe: the probe is the
thing being tested, and re-running it would re-pick 1e-2 — the
201 relaunch precedent ("diagnose, do not re-probe endlessly")
applies, and the lr is pinned to 5e-3, the lr the 3.6932 anchor
was measured at.

## Name

163(c) proof at the anchor lr: the Dec 7 proof's config (8-block
HGRN2 encoder + deep decoder) rebuilt at d=128/1500 with lr
pinned to 5e-3 instead of the probe-picked 1e-2, two seeds, same
bar. Does the best located finding in the run pass the proof bar
at the right lr?

## Core mechanism (in plain words)

163(c) is the run's best located finding: decoder depth closes
part of the seq-64 gap at screen scale (0.128 vs the 8-block
encoder, 0.101 vs the param-matched widened decoder, both at
tokens-matched scale) without giving back the seq-256 win
(6.3043, still the best measured seq-256 number). Its proof
failed at d=128/1500 by 0.104 — and the proof ran at lr 1e-2,
picked by a 200-step probe. 201 has now shown, in a direct
same-config comparison at the same scale, that the 200-step probe
picks a too-hot lr it cannot see: 1e-2 costs ~0.19 against 5e-3
and diverges a leg the probe never ran long enough to see
diverge. The Dec 7 failure may therefore be an lr artifact, not
an architecture failure. The only way to know is to run the
identical config at the anchor lr and measure the gap.

## Why this, why now

- This is the single strongest hypothesis left standing in the
  run, and it comes from the run's own newest measurement, not
  from a paper: the lr effect (0.1908, ~6.6x seed noise) was
  measured Dec 10–11 in 201, and the 163(c) proof it bears on
  failed by 0.1037 — less than the measured effect. If the
  effect transfers to the cousin config, the Dec 7 verdict
  flips.
- The counter-evidence is named first, because it is real:
  the lr effect was measured on ONE config (169(c)), and the
  only other lr comparison at proof scale is plain H-Net, where
  the 1e-2-vs-5e-3 difference looks like ~0.02 (bar 3.713 vs
  anchor 3.6932 — though the bar's own lr is not recorded, so
  even that 0.02 is not a clean measurement). If the effect is
  config-specific to 169(c), this proof lands at ~3.80 and the
  KILLED branch fires — which is itself the answer: the lr
  story would be closed as a 169(c)-only effect, and the Dec 7
  failure would stand as architecture. All three readings
  (PASS / located lr-artifact / KILLED) are pre-registered
  below, not post-hoc.
- The second counter-consideration: the 201b design record
  (Dec 9) explicitly rejected a 169(c) GPU proof on the prior
  that it would fail like 163(c)'s — and that rejection is now
  overturned by measurement, because 201's (b) arm IS 169(c)
  at proof scale at 5e-3 (3.5742, beats the bar by 0.139).
  The 201b prior was written before the lr effect was measured;
  it does not survive the new number. This spec does not
  re-litigate 201b — it tests the one config the new number
  leaves open.
- Cost is small and the quota fits: one arm, two seeds,
  ~3.4–4h Kaggle GPU total (163(c) seed 0 took 6150.5s),
  $0 AWS. Live quota at design time is 10.24h remaining,
  refresh Dec 12 00:00 UTC — both seeds fit with ~6h to spare.
  Kaggle first, per Thomas Dec 7.

## Mechanism (exact)

Base is 163(c) — the Dec 7 proof's config, exactly as built
then: 8-block unshared HGRN2 encoder (enc-only + block bounds,
`--hnet-hgrn2-enc-only --hnet-hgrn2-bounds --hnet-hgrn2-enc-loop
--hnet-hgrn2-enc-loop-unshared`) + deep decoder (unshared second
pass over the decoder's two S4D LatticeBlocks,
`--hnet-dec-loop-unshared`), at **d=128**. WikiText only — no
code corpus, no union vocab. The flag set is recovered from the
surviving Dec 7 kernel script
(`kaggle/kernel-hnet163c-wt2-d128-causal-seq256-s1500/
run_hnet163c_wt2_d128_seq256_s1500.py`, lines 14–16) — the proof
agent copies that script and changes ONLY the lr (see
Implementation). Param count at d=128 must be **3,773,008**,
the Dec 7 proof's count — the hard build-identity check.

Token budget: **12,288,000 chars** — the flat proof leg (1500
steps x batch 32 x seq 256), same as the Dec 7 proof and the
201 proof.

- Arm (b) 163(c) at lr 5e-3: 1500 steps at seq-256, batch 32,
  warmup 100, one cosine with T_max = 1500, lr **pinned to
  5e-3** — no probe. This is the standard proof leg shape
  (the 163(c) proof's shape, the 201 (b) leg's shape), and the
  ONLY training arm. Its final checkpoint is evaluated at BOTH
  seq-256 and seq-64 (the seq-64 leg is eval-only, 0 steps).
- There is no (c)/(d) arm. The comparator is not run in-proof:
  the 1e-2 two-seed mean **3.8167** already exists (Dec 7,
  same kernel family, same week) and re-running it would burn
  ~3.4h of quota to reproduce a number expected to land within
  ~0.03 of itself. The verdict reads the 5e-3 mean against
  that recorded mean, the bar, and the anchor — all cited
  below, all from disk.

Why no LR probe: the probe is the hypothesis under test. The
200-step probe picked 1e-2 for both 163(c) and 201, and 201
showed the pick is too hot at proof scale in a way 200 steps
cannot see (divergence at step ~500, (b) underperforming its
own 5e-3 anchor by 0.19). Re-running the probe would re-pick
1e-2 and re-create the artifact. The 201 relaunch set the
precedent: lr pinned to 5e-3, probe removed entirely. The
fairness rule is satisfied differently here — 5e-3 IS the
anchor lr (the lr the 3.6932 matched control was measured at),
so the comparison against the anchor is at matched lr.

Why batch 32 / warmup 100 / cosine T_max 1500: the proof
protocol (163(c) proof, 201 proof). Nothing about the schedule
changes except the lr — the lr is the only variable, so any
change in the number is attributable to it.

## Arms

(a) NOT RUN. The bar is FIXED at 3.713 (H-Net's measured
d=128/1500 val) — the 163(c) proof did not re-run (a) either.
The instrument check is (b) against the plain 2-stage control
3.6932 instead (see Falsification). Skipping (a) saves ~1.7h
per seed of quota.

(b) 163(c) at d=128/1500, lr 5e-3: 1500 steps seq-256, batch
32, warmup 100, cosine T_max 1500. The only training arm.
No pre-registered value — 163(c) at 5e-3 at proof scale is
unmeasured; the expectation from the 169(c) lr effect is
~3.63, from the plain-H-Net lr effect ~3.80.

## Bars

- Seq-256 val bar: **3.713** (H-Net at d=128/1500, fixed —
  the standing proof bar per Q-128-proof and Q-proof-163c,
  NOT re-measured in-proof).
- Matched control reference (not a bar): plain 2-stage H-Net
  at d=128/1500 = **3.6932** (lr 5e-3, warmup 100, batch 32,
  `results/torch-hnet2-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json`).
  Same lr as this proof — the comparison against it is at
  matched lr.
- Recorded 1e-2 comparator (not a bar): 163(c) at d=128/1500,
  lr 1e-2, two-seed mean val **3.8167** (seed 0 3.8242 /
  seed 1 3.8092), test 3.9374. The decisive gap reads against
  this number.
- Seq-64: **no absolute bar** — no proof-scale seq-64
  reference value exists for 163(c) (the Dec 7 proof
  evaluated seq-256 only). The seq-64 eval-only leg is
  reported for comparability with 201's (b) seq-64 (3.8372),
  not verdict-bearing.

## Verdict

Decisive quantity (two-seed means, val ppl): the **LR GAIN**
= 3.8167 − (202 two-seed mean val at seq-256), positive =
5e-3 beats 1e-2. Per-seed gains reported alongside (seed 0:
3.8242 − seed-0 5e-3 val; seed 1: 3.8092 − seed-1 5e-3 val).
All gaps in val ppl, two-seed means, run's standard 0.05/0.10
bands.

- PASS: two-seed mean val ≤ 3.713 AND LR gain ≥ 0.10. The
  first proof-scale pass of a located finding since H-Net,
  and the paper candidate alongside 169(c) (whose
  proof-scale number, 3.5742 as 201's (b) arm, already sits
  below the bar — see the design report, not this verdict).
  The Dec 7 failure is adjudicated as an lr artifact.
- LOCATED FINDING (lr artifact, transfer restored): LR gain
  ≥ 0.10 but the mean is still > 3.713. The Dec 7 failure
  was the lr — the depth stack transfers at proof scale at
  the right lr — but it does not clear H-Net. Record the
  mean and the gain exactly; the depth line stays open at
  proof scale without a pass.
- LOCATED FINDING (partial lr effect): LR gain in 0.05–0.10
  — recorded as INCONCLUSIVE per the run's band rule (see
  below), not as a located finding, because a gain in this
  band is neither a stack nor a tie. The lr matters but does
  not explain the Dec 7 failure alone.
- INCONCLUSIVE: LR gain lands in the 0.05–0.10 band after
  two seeds; no third seed (156/158 precedent). Also
  INCONCLUSIVE if the two seeds' gains disagree in sign
  (one seed gains, the other loses) whatever the mean says —
  the gain is not replicable. Pre-registered tie-break
  (163d lesson): if the gain lands within 0.02 of the 0.10
  threshold, the verdict reads INCONCLUSIVE rather than
  firing a branch on a threshold-margin smaller than seed
  noise.
- KILLED (as an lr-artifact claim): LR gain < 0.05. The lr
  does not matter for this config; the Dec 7 failure was
  architecture, not lr. The lr effect is config-specific to
  169(c), the 163(c)-at-proof-scale line closes, and the
  128 re-proof question stays closed with it. The proof-scale
  story becomes: 169(c) passes at proof scale, 163(c) does
  not — the mixed-pass encoder is the difference, not the lr.
- Secondary (buckets, reported only, no branch): the 172
  bucket reporting on the seq-256 eval of the final
  checkpoint. 201's profile was uniform (twelfth in a row);
  if this proof's profile shows late-bucket concentration
  (buckets 3–4 CE improves relative to bucket 2 by ≥ 0.03
  nats, the 176 signature), record it — it would be the
  first non-uniform profile in the run. If uniform, record
  it as the thirteenth.

Falsification list (proof stops, verdict deferred, not killed):
param count at d=128 is not 3,773,008 (the build is not the
Dec 7 build — STOP, do not push); the flag set differs from
the Dec 7 kernel script in anything but the lr (the lr is the
only variable — any other diff is recorded as a deviation and
the proof does not run until it is explained); a leg diverges
at 5e-3 (5e-3 is cooler than the diverged 1e-2 — divergence
here is a build defect, diagnose, do not verdict); the leak
gate fails at d=128 or the leaky control passes (blind gate);
any cross-length eval leg executes steps (the 198 lesson —
eval-only means 0 steps, asserted in the summary); the two
seeds disagree in sign on the gain (INCONCLUSIVE guard above);
seed-0 runtime differs from the Dec 7 seed-0 runtime (6150.5s)
by more than ±20% (a wild runtime deviation means the build
changed, diagnose before seed 1).

## What 201 measured (why this is not a repeat)

- 201 measured the length order at proof scale and closed
  that line (INCONCLUSIVE verdict, flat wins). Its (b) arm is
  the measurement this proof is built on: 169(c) at d=128/1500
  at two lrs, 1e-2 vs 5e-3, gap 0.1908. No arm in 201 tested
  163(c) at any lr.
- The Dec 7 163(c) proof measured 163(c) at 1e-2 only
  (3.8167). The 1e-2-vs-5e-3 comparison for 163(c) has never
  been run at any scale.
- The 201 lesson (Dec 10 ~11:12 EST) is the mechanism under
  test: the 200-step probe can pick a too-hot lr it cannot
  see, and a leg that goes NaN mid-run burns the rest of its
  steps before the end-of-leg assert fires. This proof reuses
  the 201 relaunch's fixes (lr pinned, fail-fast guard) and
  tests whether the probe's pick was the Dec 7 failure.

## NOT-included list

- An LR probe (the probe is the hypothesis under test —
  re-running it would re-pick 1e-2; see Mechanism).
- A re-measurement of the 1e-2 arms (the two-seed mean
  3.8167 stands as the recorded comparator; re-running it
  burns ~3.4h of quota for a number expected within ~0.03).
- A re-measurement of 169(c) at 5e-3 (already measured as
  201's (b) arm, two seeds, 3.5742 — see the design report).
- A d=256/16k arm (bar 3.3109): the follow-up IF this proof
  passes, not this proof — ~$10+/arm on AWS, no Kaggle route,
  own budget check. Not owed by this spec.
- A third seed (156/158 precedent), a 128 re-proof at 5e-3
  (gated follow-up — see below, only if the lr gain here is
  ≥ 0.10), a longer proof (173 closed longer training), a
  different warmup/batch (schedule is held fixed so the lr
  is the only variable).

## Implementation

- Reuse everything verified: the Dec 7 proof kernel script
  (`kaggle/kernel-hnet163c-wt2-d128-causal-seq256-s1500/
  run_hnet163c_wt2_d128_seq256_s1500.py`) is copied to the
  new kernel dirs; the ONLY changes are lr pinned to 0.005
  (probe block removed — PROBE_LRS, the probe loop, and the
  pick), the fail-fast non-finite guard from the 201 relaunch
  (abort a leg at the first non-finite logged loss step), and
  the result filenames
  (`proof-202-163c-d128-s1500-lr5e-3-seed{seed}.json`).
  Flags, d=128, batch 32, warmup 100, cosine T_max 1500,
  seq-256, WikiText-only — all identical. NO new trainer
  flags, NO new model code — the lr is a script-level
  argument, not a code change. No impl row is owed: there is
  nothing to implement (the build, the gates, the probe
  machinery, and the guard all exist and are verified); the
  proof agent's local verification is part of the Q-proof
  rows, per the 201 precedent.
- The proof agent verifies LOCALLY first (free, no Kaggle
  touched): params 3,773,008 at d=128 (the hard check — if
  it does not match, STOP, the build is not the Dec 7 build);
  leak gates at d=128 with the actual flags (PASS 0.000e+00
  required; leaky control must FAIL — Dec 7 reference:
  `--hnet-hgrn2-leaky` FAILS 1.221e+01 per the kernel
  docstring); smoke at d=128 (recorded, NOT asserted
  against the Dec 7 smoke — that smoke ran at 1e-2, and the
  lr is the variable). Only then push to Kaggle.
- Kaggle kernels (163(c) / 201 pattern): kernel dir
  `kaggle/kernel-202-proof-seed0` (slug pattern
  `charlesblob/arch-hnet202-163c-wt2-d128-s1500-seed0`), seed 1
  in `kaggle/kernel-202-proof-seed1`; update
  `logs/kaggle-active.txt` on push and clear it on
  completion; 42,000s guard applies (a single arm at ~6150s
  is well inside it); pull `lab/results/*.json` into
  `results/` as
  `proof-202-163c-d128-s1500-lr5e-3-seed{seed}.json` on
  completion. The cross-length seq-64 eval of each final
  checkpoint is an eval-only leg: **0 steps, stated in words,
  and the summary must assert steps_executed == 0** (the 198
  lesson).
- Expected proof cost: each seed ≈ 1500 seq-256-equivalent
  steps ≈ 6150s ≈ 1.7h on a T4 (Dec 7 seed-0 runtime
  6150.5s); two seeds ≈ **3.4–4h Kaggle GPU, $0**. Quota:
  30h/week, refresh Dec 12 00:00 UTC. Live at design time:
  GPU 19.76h used / 10.24h remaining — both seeds fit with
  ~6h to spare. **The driver MUST verify live Kaggle quota
  before pushing** (see Q-proof-202). If live remaining is
  under ~4h, run seed 0 now and seed 1 after the Dec 12
  refresh. AWS fallback ONLY if Kaggle cannot run it:
  g5.xlarge ~$1.01/hr → ~4h ≈ $4.04 plus instance overhead,
  budget check at dispatch (spent ~$84.17 / remaining
  ~$115.83 — affordable, driver verifies, projected total
  must stay under the $200 cap).

## Proof

Q-proof-202 (seed 0: 163(c) at lr 5e-3, Kaggle first) +
Q-proof-202-seed1 (seed 1: same, no re-probe — there is no
probe in this proof), staged — seed 1 dispatches when seed 0
lands, unless seed 0's falsification fails (verdict deferred,
diagnose, do not verdict). No generation step, no AWS unless
Kaggle cannot run it (budget check first). The driver verifies
live Kaggle quota before EITHER push.

Follow-up: if PASS fires, the d=256/16k confirmation (bar
3.3109, AWS GPU, ~$10+/arm, own budget check) is the next
step and 163(c) becomes the paper candidate alongside 169(c);
the 128 re-proof at 5e-3 also becomes a live question (gated
on the lr gain here being ≥ 0.10 — if the gain is that big on
163(c), 128's 0.150 miss is inside it). If a located finding
fires (lr artifact, transfer restored), the depth line stays
open at proof scale and the next design comes from that
reading. If KILLED fires, the lr effect is config-specific to
169(c), the Dec 7 failure stands as architecture, and the
proof-scale story is: 169(c) passes, 163(c) does not — the
mixed-pass encoder is the difference.

## Sources

- 201 proof (Dec 10–11): (b) flat 169(c) at d=128/1500 —
  lr 1e-2 seed 0 val 3.7650 / test 3.9088; lr 5e-3 seed 0
  3.5599 / seed 1 3.5885, mean 3.5742 / test 3.6828; LR
  effect 0.1908; (c) phase 1 diverged to NaN at 1e-2 from
  step ~500 (candidates/201-length-order-proof-scale.md,
  LESSONS.md Dec 10 ~11:12 + Dec 11 ~00:47; JSONs verified
  from disk this turn).
- 163(c) proof (Dec 7): lr probe 2e-3 → 5.8273 / 5e-3 →
  5.0925 / 1e-2 → 4.8290, picked 1e-2; seed 0 val 3.8242 /
  test 3.9406, seed 1 val 3.8092 / test 3.9342, mean 3.8167
  / test 3.9374; bar 3.713, fails by 0.1037; matched control
  3.6932, fails by 0.1235; seed 0 runtime 6150.5s on Tesla
  T4; params 3,773,008
  (candidates/163-decoder-depth-encoder-8block.md, LESSONS.md
  Dec 7 ~22:42; JSONs verified from disk this turn).
- Plain 2-stage H-Net d=128/1500: val 3.6932 / test 3.8113,
  lr 5e-3, warmup 100, batch 32
  (`results/torch-hnet2-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json`,
  verified from disk this turn).
- H-Net best: d=256/16k val 3.3109 / test 3.3992 (AWS,
  ~$10.24, Dec 1).
- 163(c) screen: LOCATED FINDING (decoder depth, 0.128 at
  tokens-matched seq-64, 0.101 vs param-matched (d), no
  seq-256 give-back, 6.3043 best measured seq-256 number)
  (candidates/163-decoder-depth-encoder-8block.md, LESSONS.md
  Dec 5).
- 169(c) screen: LOCATED FINDING (stacking, 6.3479 seq-256 /
  5.9423 seq-64) (LESSONS.md Dec 5).
- 201b design record (Dec 9): the 169(c)-proof rejection
  whose prior this proof overturns with the new lr
  measurement (logs/design-201.md).
- 201 relaunch precedent: lr pinned to 5e-3, probe removed,
  fail-fast NaN guard (LESSONS.md Dec 10 ~11:12).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) —
  the pre-registered tie-break in this spec's Verdict is the
  lesson applied (LESSONS.md Dec 5).
- 198 repair: eval-only legs must assert steps_executed == 0
  (candidates/198-length-split-75-25.md).

## Verdict (filled by the driver after the proof)

## Result
