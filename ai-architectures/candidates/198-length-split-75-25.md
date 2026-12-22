# Candidate 198 — Length split 75/25: dose on the length axis

> Design batch 197, Dec 9, 2026 (~08:20 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (197 stacking, 198 length-dose) — see
> logs/design-197.md for why these two survive scrutiny and what was
> rejected.

## Name

Length split 75/25: the 194 length curriculum with the long phase
cut to a quarter of the tokens — does the seq-256 gain survive a
short long-phase, and does the seq-64 give-back shrink with it?

## Core mechanism (in plain words)

194's length-curriculum branch failed on exactly ONE condition: the
give-back. Short->long beat the control by 0.70 at seq-256 but gave
back 0.27 at seq-64, and the branch needed the give-back under 0.05.
That failure has two possible causes, and this screen separates
them. Cause one is dose displacement: half the tokens were spent at
seq-256, a length the seq-64 eval does not reward, so the seq-64
loss is just the missing short-context training — cut the long phase
to a quarter and the give-back should shrink in proportion. Cause
two is order itself: the model that ends at seq-256 is a different
model at seq-64, and no split fixes that — cut the long phase and
the seq-256 gain shrinks with it, or the give-back stays. The
decisive quantities are the (c)-vs-(b) gain at seq-256 retained
against 194's +0.7020 and the give-back at seq-64 against 194's
-0.2697, both at a 75/25 length split (600 steps seq-64 -> 50 steps
seq-256, matched total tokens). If the gain holds and the give-back
vanishes, the curriculum claim 194 failed now fires — the length
curriculum becomes a real win, not just an order gap.

## Why this, why now

- This is the open question 194 left behind. Its Result section
  says: "The length-curriculum line stays open as a question, not a
  finding" — and the one condition standing between the order gap
  and a curriculum win is the give-back. 197 stacks the code phase
  on top of the order; this screen varies the dose underneath it.
  The two are the two halves of the same question 194 posed (what
  is the length curriculum worth?), answered on orthogonal axes.
- The counter-evidence is named first, because it is strong, and it
  comes from this run's own dose curve. 191 showed the code dose
  curve halving with dose (0.93 -> 0.42 when the code phase went
  50% -> 25%), and 189 showed a 25% code dose buying ~nothing over
  the token-matched control (paired gap +0.0259, tie unresolved).
  Dose curves in this run are sub-linear to threshold-like: small
  doses buy little. The honest prior is that a 25% long phase keeps
  roughly half of 194's gain (~+0.35) and keeps a proportional
  share of the give-back (~-0.13) — enough to measure, not enough
  to fire the curriculum branch. The screen distinguishes "gain
  retained, give-back remains" from "gain retained, give-back gone"
  from "dose kills the gain" — all three are pre-registered
  readings, not post-hoc ones.
- The second counter-consideration: 173 measured the gap-vs-steps
  curve at double length and found it does not extrapolate — the
  gap narrows with training, it does not widen. A shorter phase 2
  is less training at the new length, so the transfer it measures
  is the weakest form of the length effect the run has tried (the
  same warning 196 carried about its low-LR phase 2, here in dose
  form). The screen is designed to fail cleanly if that is what
  happens: the KILLED branch below is a finding about dose, not a
  null.
- The comparison that matters is (c)-vs-(b), not (c)-vs-(d): the
  curriculum claim is about beating the single-phase control, and
  the order gap (c)-(d) is reported as a secondary reading (if it
  collapses at 75/25, order needs the 50/50 split — record it).
  The cross-screen dose comparison against 194's +0.7020 / -0.2697
  is anchor-guarded the same way as 197's (fires only if (a)/(b)
  reproduce within ±0.10).

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params — the 194 probe's measured
count; the impl agent verifies it, does not re-derive it).

Token budget: 409,600 chars per training run (batch 8), matched
across all arms at each eval length. Length split for (c)/(d):
307,200 chars at the first length + 102,400 chars at the second
(75/25) — the ONLY change from 194 is the split.

- Arm (c) short->long, 75/25: phase 1 = 600 steps at seq-64
  (307,200 chars), then phase 2 = 50 steps at seq-256 (102,400
  chars) via `--init-from` the phase-1 checkpoint (same seed at the
  link, weights only, fresh optimizer moments — the 166
  mechanism). Each phase runs its own fresh cosine with T_max = its
  own steps (the 194 schedule shape — the comparator is 194, so
  the schedule must match 194's two-cosine shape; the single-cosine
  variant is 196's and is already measured). ONE training run per
  seed, evaluated at BOTH seq-64 and seq-256.
- Arm (d) long->short, 75/25: the mirror — phase 1 = 50 steps at
  seq-256, then phase 2 = 600 steps at seq-64, same link, same
  schedule shape. ONE training run per seed, evaluated at BOTH
  lengths.
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured in-screen
  as usual.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the bucket profile is the secondary
falsifier (see Verdict), so it is mandatory, not optional. Phase-1
legs are evaluated at their own length as diagnostics (did phase 1
learn at its length? — the 166 router-connected check applies at
the link: superchunks must stay >> 1 in the phase-2 legs).

Why two fresh cosines instead of one: the comparator is 194. If
this screen used the single cosine, a shrunk gain could be the 196
shrinkage (48-67% retained), not the dose effect — the dose
question would be confounded with the schedule question the
decomposition just settled. The schedule is held at 194's shape so
that any change in the gain is attributable to the split.

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) Short->long, 75/25: 600 steps seq-64 -> 50 steps seq-256,
`--init-from` at the link, fresh moments, fresh cosine per phase.
Total 409,600 chars/leg (307,200 + 102,400).

(d) Long->short, 75/25: 50 steps seq-256 -> 600 steps seq-64,
`--init-from` at the link, fresh moments, fresh cosine per phase.
Total 409,600 chars/leg.

## Bars (protocol v2, computed per screen)

- Seq-64 bar: re-measured (a) seq-64 mean - 0.5. Expected 5.7737
  (from (a) 6.2737).
- Seq-256 bar: re-measured (a) seq-256 mean - 0.5. Expected 6.4980
  (from (a) 6.9980).
- The 6.46 figure in older specs is stale (172 lesson: it came from an
  older (a) mean of 6.96); the script computes 6.4980 from the
  re-measured (a). Do not quote 6.46 as the bar.

## Verdict

Decisive quantities (two-seed means, per-seed gaps alongside): (1)
the (c)-vs-(b) GAIN at seq-256 (positive = (c) beats (b)) against
194's +0.7020; (2) the (c)-vs-(b) GIVE-BACK at seq-64 (positive =
(c) beats (b); 194's was -0.2697, i.e. (c) lost by 0.2697). The
(c)-(d) order gap is reported as a secondary reading against 194's
0.3550/0.3745. The cross-screen comparisons read ONLY if (a)/(b)
reproduce within ±0.10 (the anchor guard — a level miss voids the
cross-screen comparison, it does not void the in-screen gaps).

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both bars
  (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: very unlikely
  but no longer ~0% — at 75/25, (c) spends 75% of its tokens at
  seq-64, so a seq-64 win over (b) is conceivable if the 25% long
  phase buys more than the missing 25% costs. (If (d), not (c), is
  the arm that passes both bars, the same branch fires with (d) in
  (c)'s place.)
- LOCATED FINDING (curriculum, dose-adjusted): (c) beats (b) by
  >= 0.10 at seq-256 AND the give-back at seq-64 is <= 0.05 — the
  curriculum claim 194 failed now fires at the 75/25 split. The
  length curriculum is a real win at this split: the give-back was
  dose displacement, not order itself.
- LOCATED FINDING (gain retained, give-back remains): (c) beats (b)
  at seq-256 by >= 0.35 (half of 194's +0.7020, the dose-proportional
  retention) but the give-back at seq-64 is > 0.05 — dose
  displacement is not the whole story; the order effect carries a
  give-back at every split tried. Record both numbers exactly;
  this is the most likely outcome (see "Why this, why now").
- LOCATED FINDING (order needs the 50/50 split, secondary): the
  (c)-(d) order gap collapses to within 0.05 at both screens while
  the (c)-vs-(b) gain at seq-256 holds — the order effect needs its
  full dose even though the gain does not. Record alongside
  whichever (c)-vs-(b) branch applies.
- LOCATED FINDING (long-range, secondary — fires alongside whichever
  gap branch applies): the winning arm's bucket profile at seq-256
  shows late-bucket concentration (buckets 3-4 CE improves relative
  to bucket 2 by >= 0.03 nats, the 176 signature) vs (b). If the
  gain is uniform, that is the seventh or eighth uniform profile in
  a row (188, 190, 191, 194, 195, 196, and 197 if it lands first)
  — record it as such.
- KILLED (dose kills the gain): (c)-vs-(b) at seq-256 is < 0.10 —
  the long phase needs its full 50% dose; the length gain is
  dose-linear or thresholded, and a 25% long phase buys nothing
  over single-phase training. If (c) LOSES to (b) at seq-256 by >
  0.05, the short long-phase actively hurts — record that instead
  of a tie.
- INCONCLUSIVE: a decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if a gap lands
  within 0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE
  rather than firing a located branch on a threshold-margin smaller
  than seed noise.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; phase-1 and
phase-2 param counts differ within (c) or (d) (both phases must be
1,183,952 — the WikiText-vocab build); `--init-from` weight-equality
fails at either link (max abs diff > 0 between the phase-1 checkpoint
and the phase-2 init — 166's check); the fine-tune router
disconnects at either link (superchunks -> ~1 in a phase-2 leg —
166 deviation (c)); the leaky control passes the gate (blind gate);
step cost > 3.0x the (a) smoke (operational bound — the 163/183
lesson: if the instance re-measure contradicts the bound by > 10%,
re-base the bound from the instance measurement, do not kill on the
estimate); phase 2 diverges at the control lr at smoke scale (no lr
re-probe; diagnose, do not re-probe endlessly); the (b)-(a)
yardstick lands wildly outside the v2 screens' measured range
(-0.3314 / -0.6501, ±0.15 band — a measurement the screen cannot
explain, record and defer, do not verdict on a broken yardstick).

## What 166/173/191/194/195/196 just measured (why this is not a repeat)

- 194 measured the length curriculum at a 50/50 split and found the
  order gap (+0.3550/+0.3745) with a 0.2697 give-back. 198 holds
  everything 194 held constant except the split — the ONLY change
  is 75/25. A changed give-back reads as a dose effect, not a new
  mechanism, which is the point: the screen adjudicates 194's
  failed condition, it does not re-measure 194.
- 191 measured dose on the CODE axis (sequential 0.9322 @ 50% /
  0.4192 @ 25% — the curve halved with dose). 198 measures dose on
  the LENGTH axis, which no screen has varied: every length screen
  so far used the 50/50 split (194, 196). The code-dose curve does
  not predict the length-dose curve — 191's numbers are the reason
  the honest prior is sub-linear retention, not the measurement.
- 189 measured a 25% dose in INTERLEAVED form and found ~nothing
  (paired gap +0.0259, tie unresolved). 198's 25% is a sequential
  phase, not an interleave fraction — 190/191 already showed
  sequential beats interleave at matched dose (0.41 edge at 50%),
  so a 25% sequential phase is a different question from 189's
  25% interleave, and 189's near-zero does not predict this screen.
- 173 measured the gap-vs-steps curve at double length and found it
  does not extrapolate. 198 does not read trajectories — it measures
  endpoints only, which is the lesson 173 teaches.
- 176 measured position-weighted loss and killed gradient sparsity as
  the wall's cause; its bucket signature (>= 0.03 nats late-vs-2) is
  reused here only as a secondary diagnostic, not as the mechanism.
- 195/196 completed the schedule/order decomposition: the schedule
  alone is dead, the order gap survives the single cosine at
  ~48-67%. This screen uses 194's two-cosine schedule so the dose
  reading is not confounded with the schedule reading.

## NOT-included list

- A 90/10 or 95/5 length split: 191's lesson is that a 10% phase is
  not worth measuring (the curve halved with dose, 0.93 -> 0.42).
  75/25 is the smallest split worth measuring; if it retains ~half
  the gain, no smaller split is owed.
- A 25/75 split (long phase dominant): the eval that matters for the
  give-back is seq-64, and a 25% short phase would starve it by
  construction — the give-back would grow, not shrink. Not a
  missing arm, a wrong arm.
- A different length pair (e.g. 128->256): the gap's existence does
  not depend on the pair, and a new pair re-measures the same order
  effect at a different dose — the split is the dose question, the
  pair is not (195 design log precedent).
- A three-phase schedule (seq-64 -> seq-128 -> seq-256): confounds
  dose with phase count — only after the two-phase dose curve is
  measured.
- The single-cosine 75/25 variant: confounds dose with schedule —
  196 already owns the single-cosine shape. Only after 198 lands,
  if the gain survives.
- The 25% code stack (191 dose inside the 197 composition):
  premature until 197 adjudicates the composition at 50%.
- LR-shape variations, optimiser changes: CLOSED (140/146
  precedent). One schedule shape (194's), no sweep.
- More steps (173 closed the "longer training" direction).

## Implementation

- Reuse everything verified: the 166/190/194 `--init-from` chain
  (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), probe (`probe_198_grad.py` modeled on
  `probe_194_grad.py` — re-run for the (c)/(d) builds, do not
  re-derive; the builds are the 169(c) build at two lengths),
  leak gates, smokes, `run-194-screen.sh` structure. NO new trainer
  flags — the split is a script-level step count, not a code change.
- The probe must verify: weight-equality 0.0 at the link, loss
  continuity 0.0, fresh moments (len(opt.state)==0), fine-tune loss
  falls in 5 steps, router connected at the phase-2 start
  (superchunks > 1.5 at probe scale — the 166 deviation (c) check,
  read the chunk stats before judging (c)/(d)), phase-1 and phase-2
  param counts both 1,183,952. If the (d) probe superchunks land <
  2.0, a (d) router live watch is owed (a (d) phase-2 leg at
  superchunks 1.00 is stop-and-diagnose, not a verdict — 194
  precedent, where the (d) probe was 1.75).
- Smoke windows (prior instance measurements exist for both —
  verify, do not re-derive): (c)-phase1 is the 169(c) build at
  seq-64 — smoke 12.9701 = (b) exactly (194's (c)-phase1 instance
  value 12.9758, window 12.92–13.02). (d)-phase1 is the 169(c) build
  at seq-256 — window 11.35–11.55 (194's (d)-phase1 instance value
  11.4455). The smokes do not depend on the phase step counts (30
  steps either way); only the screen legs change. If the instance
  re-measure contradicts a window by > 0.10, re-base from the
  instance measurement (190 precedent), do not kill on the
  estimate.
- Screen script modeled on run-194-screen.sh (25 files): control
  smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
  grad probe + weight-equality + router-connected at both links +
  (c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64) + Screen B
  (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1. Leg count: (a) 4,
  (b) 4, (c) 4 (2 training runs x 2 evals) + (c)-phase1 diagnostic 2,
  (d) 4 + (d)-phase1 diagnostic 2 = 20 legs + 5 smokes = 25 files.
  Keep the summary None-guards (190 lesson — the 50-step seq-256
  legs record val_at_100=None, since the step-100 eval never fires
  on a 50-step leg, so never format a diagnostic that can be None
  on a subset of legs), `test_eval_loss` never `test_perplexity`
  (186 lesson), fatal smoke asserts (188 lesson). The (c)/(d)
  phase-1 diagnostic legs are evaluated at their own length only —
  they are not verdict legs. The split assert (307,200 + 102,400
  chars per (c)/(d) leg) is printed in the summary.
- Expected screen cost: ~2 h / ~$1.30-1.80 on the CPU instance
  (same shape as 194: 12 training runs, 20 legs). No Kaggle,
  no GPU.

## Screen

`scripts/cpu-screen/run-198-screen.sh` (modeled on
run-194-screen.sh, CPU-instance fire-and-forget path): control
smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
grad probe + weight-equality + router-connected at both links +
(c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64) + Screen B
(seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 25 result files
(5 smokes + 20 legs). GATED on Q-impl-198 being driver-verified
DONE. No generation step, no Kaggle, no feasibility gate — the only
gates are the standard ones (probe, leak, smokes, anchors) plus the
router-connected check at the link.

Follow-up: if the curriculum dose-adjusted branch fires, the length
curriculum is a real win at 75/25 and the next question is whether
the split can move further (85/15) or whether the code stack (197)
also wins at 75/25; if the gain-retained branch fires, the
give-back is structural and the length-curriculum line closes as a
win while the order gap stands; if the dose-kills-the-gain branch
fires, the length gain needs its full 50% dose and no smaller split
is owed.

## Sources

- 194 screen: LOCATED FINDING (order gap, curriculum branch NOT
  fired) — (c)-(d) +0.3550 / +0.3745, (c)-vs-(b) +0.7020 @ seq-256
  with 0.2697 give-back @ seq-64, buckets uniform (LESSONS.md
  Dec 9).
- 191 screen: LOCATED FINDING, dose scales the curriculum gain,
  0.4192 @ 25% (LESSONS.md Dec 8).
- 189 screen: INCONCLUSIVE (grey zone), 25% code dose buys ~nothing
  (paired gap +0.0259, tie unresolved, no further re-test owed)
  (LESSONS.md Dec 8).
- 195 screen: KILLED, schedule dead outright (LESSONS.md Dec 9).
- 196 screen: LOCATED FINDING (order survives the single cosine),
  partial form — gap 0.2393 / 0.1803 (LESSONS.md Dec 9).
- 173 screen: KILLED, gap shrinks with training; trajectories do not
  extrapolate across lengths (LESSONS.md Dec 5).
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson —
  pre-register the band from the paired-vs-unpaired shift
  distribution (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
