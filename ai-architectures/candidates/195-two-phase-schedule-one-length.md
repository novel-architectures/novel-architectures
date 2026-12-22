# Candidate 195 — Two-phase schedule at one length: schedule alone vs the 194 gain

> Design batch 195, Dec 9, 2026 (~03:55 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (195 schedule-alone, 196 order-alone) — they
> are the two halves of one decomposition of 194's confounded gain, and
> each is falsifiable on its own. See logs/design-195.md for why these
> two survive scrutiny and what was rejected.

## Name

Two-phase schedule at ONE length: train the first half of the token
budget at seq-256, then the second half at seq-256 again (same length
both phases, two fresh cosines, `--init-from` link), vs the same shape
at seq-64 only, vs flat single-phase training — all at matched total
tokens (409,600 chars/leg). Does the two-cosine schedule buy anything
on its own, with no length change at all?

## Core mechanism (in plain words)

194 left a confound with two ingredients baked into every two-phase
arm: a LENGTH CHANGE across phases (short→long or long→short) and a
SCHEDULE change (two fresh cosines instead of one). Both two-phase
arms beat the single-phase control at seq-256 (+0.70 / +0.33) and lost
at seq-64 (−0.27 / −0.62), and short→long beat long→short by ~0.37 at
both screens — but no arm in 194 ever separated which ingredient did
the work. This screen removes the length change and keeps the schedule:
two phases at the SAME length, two fresh cosines, same tokens, same
architecture. If the seq-256 arm reproduces 194's (c) seq-256 number
(5.6459), the length change was never needed for that gain — the
schedule alone buys it. If both arms tie the single-phase control at
their own length, the schedule is inert and 194's gain is order (or
an order×schedule interaction, which 196 tests from the other side).
The (c)-vs-(d) gap is NOT a verdict quantity here: the arms train at
different lengths, so their cross-eval gap is mostly a length effect,
not order. The decisive quantities are each arm vs the single-phase
control at its own length.

## Why this, why now

- This is the first half of the decomposition 194's spec
  pre-registered ("the single-500-step-cosine variant ... separates
  schedule from order" and "a two-phase schedule at ONE length vs a
  single 500-step cosine, matched tokens" — the driver brief for this
  batch). The (c)-vs-(d) order gap fired (0.355 / 0.375), so the
  follow-up is owed, and it is cheap: same screen cost as 194, no new
  data, no new hardware, reuses the verified two-link `--init-from`
  machinery (166/190/194) with NO new trainer flags.
- The counter-evidence is named first, because it is strong. A warm
  restart after full decay is a fine-tune from a converged model: at
  matched tokens it could just as easily tie or lose — phase 1
  converges to a basin, phase 2 re-heats it at max LR and re-decays,
  and there is no reason the second basin is better than the one a
  single 200-step cosine finds. No screen in the run has ever used
  two cosines at one length, so there is no prior measurement in
  either direction. The honest prior is a tie or a small effect
  (0.05–0.20), not a reproduction of 194's +0.70.
- The second arm (d) is what makes the screen interpretable beyond
  a single number. If (c) wins at seq-256 AND (d) wins at seq-64,
  the schedule shifts strength toward the phase length — a
  schedule finding with a clear shape. If (c) wins at seq-256 but
  (d) ties or loses at seq-64, the schedule shifts strength toward
  LONG context specifically, regardless of phase length — a weirder
  finding, and the same shape 194 showed (both arms won long, lost
  short). If both tie, the schedule is inert and the elimination
  points at order.
- The cost side is already measured, so the screen measures only the
  schedule side. The token-law yardstick (b)-(a) is known from every
  v2 screen. (c) and (d) train on 409,600 total chars each — the same
  as each (a)/(b) leg — so the (c)-vs-(b) comparison at seq-256 and
  the (d)-vs-(b) comparison at seq-64 are tokens-matched.
- Honest expectation, stated before the screen: a PASS is essentially
  impossible. The schedule would need to beat the single-phase control
  by >= 0.10 at BOTH lengths AND pass both bars, from a restart alone,
  with the same tokens and the same architecture — no schedule effect
  in the run has ever bought 0.10 at both screens. The screen's
  product is the decomposition, not a pass.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params — the 194 probe's measured
count; the impl agent verifies it, does not re-derive it).

Token budget: 409,600 chars per training run (batch 8), matched across
all arms at each eval length.

- Arm (c) two-phase at seq-256 only: phase 1 = 100 steps at seq-256
  (204,800 chars), then phase 2 = 100 steps at seq-256 (204,800
  chars) via `--init-from` the phase-1 checkpoint (same seed at the
  link, weights only, fresh optimizer moments — the 166 mechanism).
  Each phase has its own fresh cosine LR schedule with T_max = its
  own steps (the 166/190/194 shape: each phase is a fully-decayed
  final model at its own T_max). ONE training run per seed (200 steps
  total), evaluated at BOTH seq-64 and seq-256.
- Arm (d) two-phase at seq-64 only: the mirror — phase 1 = 400 steps
  at seq-64, then phase 2 = 400 steps at seq-64, same link, same
  schedule shape, same tokens. ONE training run per seed, evaluated
  at BOTH lengths.
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured in-screen
  as usual.

Why two fresh cosines instead of one 500-step cosine: reusing the
verified 166/190/194 two-link machinery with NO new trainer flags
(the run's impl-risk history says new flags are the most common launch
failure mode). The single-cosine variant is candidate 196, a separate
screen — the two halves need separate (a)/(b) anchors and separate
verdicts, and merging them would confound the decomposition again.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the bucket profile is the secondary
falsifier (see Verdict), so it is mandatory, not optional. Phase-1
legs are evaluated at their own length as diagnostics (did phase 1
learn at its length? — the 166 router-connected check applies at the
link: superchunks must stay >> 1 in the phase-2 legs).

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) Two-phase at seq-256 only: 100 steps seq-256 -> 100 steps seq-256,
`--init-from` at the link, fresh moments, fresh cosine per phase.
Total 409,600 chars/leg.

(d) Two-phase at seq-64 only: 400 steps seq-64 -> 400 steps seq-64,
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

Decisive quantities (two-seed means, per-seed gaps alongside): the
(c)-vs-(b) gap at seq-256 and the (d)-vs-(b) gap at seq-64 (each arm
vs the single-phase control AT ITS OWN LENGTH). Positive = the first
arm beats the second, in ppl. The (c)-vs-(d) gap is NOT decisive
(length-confounded — report it, do not verdict on it).

- PASS: (c) beats (b) by >= 0.10 at seq-256 AND (d) beats (b) by
  >= 0.10 at seq-64, AND (c) passes the seq-256 bar (<= 6.4980) AND
  (d) passes the seq-64 bar (<= 5.7737). Propose GPU proof of the
  two-phase schedule at proof scale (Kaggle first, Dec 7 rule — AWS
  only if Kaggle cannot run it; d=128, 1500 steps, bar beat H-Net
  3.713). Honest expectation: essentially impossible (see "Why this,
  why now").
- LOCATED FINDING (schedule explains 194's seq-256 gain): (c) beats
  (b) by >= 0.10 at seq-256 AND (c) seq-256 lands within ±0.15 of
  194's (c) 5.6459. The length change was never needed for the seq-256
  gain — two cosines at one length suffice. (If (c) beats (b) by
  >= 0.10 but lands outside ±0.15 of 5.6459, record the partial
  form: the schedule explains that fraction of 194's +0.7020.)
- LOCATED FINDING (schedule shifts toward the phase length): (c)
  beats (b) by >= 0.10 at seq-256 AND (d) beats (b) by >= 0.10 at
  seq-64. Each arm wins at its own length — the schedule shifts
  strength toward the phase length.
- LOCATED FINDING (schedule shifts toward long context
  specifically): (c) beats (b) by >= 0.10 at seq-256 but (d) ties
  (b) (within 0.05) or loses to (b) at seq-64. The two-phase schedule
  favors long-context eval regardless of phase length — the same
  shape 194 showed, now with the length change removed.
- LOCATED FINDING (schedule inert): (c) ties (b) (within 0.05) at
  seq-256 AND (d) ties (b) (within 0.05) at seq-64. The LR reset buys
  nothing at matched tokens; 194's gain is order (or an
  order×schedule interaction, which 196 tests from the other side).
  This is a decided negative that eliminates one of the two
  explanations — record it as such, not as a grey zone.
- LOCATED FINDING (long-range, secondary — fires alongside whichever
  gap branch applies): the winning arm's bucket profile at seq-256
  shows late-bucket concentration (buckets 3-4 CE improves relative
  to bucket 2 by >= 0.03 nats, the 176 signature) vs (b). If the gain
  is uniform (five uniform profiles in a row would then be 188, 190,
  191, 194, 195), the mechanism claim narrows the same way and the
  comparison reduces to the schedule adjudication.
- KILLED (schedule actively hurts): either arm LOSES to (b) by
  > 0.05 at its own length — record per-arm, not as a single verdict
  on the schedule. (If (d) loses at seq-64 the way 194's (d) did
  (−0.6248), that loss is a schedule property, not an order property
  — a located fact in the killed shape. If BOTH arms lose by > 0.05
  at their own lengths, the schedule is dead outright.)
- INCONCLUSIVE: any decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if a decisive gap
  lands within 0.02 of the 0.10 threshold, the verdict reads
  INCONCLUSIVE rather than firing a located branch on a
  threshold-margin smaller than seed noise.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; phase-1 and
phase-2 param counts differ within (c) or (d) (both phases must be
1,183,952 — the WikiText-vocab build); `--init-from` weight-equality
fails at either link (max abs diff > 0 between the phase-1 checkpoint
and the phase-2 init — 166's check); the fine-tune router
disconnects at either link (superchunks -> ~1 in a phase-2 leg — 166
deviation (c)); the leaky control passes the gate (blind gate); step
cost > 3.0x the (a) smoke (operational bound — the 163/183 lesson: if
the instance re-measure contradicts the bound by > 10%, re-base the
bound from the instance measurement, do not kill on the estimate);
phase 2 diverges at the control lr at smoke scale (no lr re-probe;
diagnose, do not re-probe endlessly); the (b)-(a) yardstick lands
wildly outside the v2 screens' measured range (a measurement the
screen cannot explain, record and defer, do not verdict on a broken
yardstick).

## Joint reading with 196 (the other half of the decomposition)

Let S = the schedule-alone effect measured here ((c)-vs-(b) at
seq-256, (d)-vs-(b) at seq-64) and O = the order-alone effect
measured by 196 (the (c)−(d) gap under one cosine). 194's total is
a 0.37 order gap plus a +0.70 (c)-vs-(b) seq-256 gain. The four
joint outcomes, pre-registered before either screen lands:

- S full + O survives: both components real and separable; 194's
  gain decomposes into a schedule part and an order part.
- S full + O collapses: the schedule explains the (c)-vs-(b) gain
  and the order gap needs the reset to appear — the reset amplifies
  (or creates) the order effect.
- S inert + O survives: order is the mechanism, clean — the length
  change does the work, the reset does nothing.
- S inert + O collapses: pure interaction — neither component alone
  reproduces 194's gain; the gain needs the length change AND the LR
  reset together.

Whichever fires, record the decomposition in LESSONS.md with the
numbers from both screens — do not re-adjudicate 194's branches
after the fact.

## What 166/173/176/190/191/194 just measured (why this is not a repeat)

- 166 measured cross-length TRANSFER (one length per arm, plus a
  tokens-matched control) and found it weak (37% efficiency, transfer
  loses to tokens by 1.89). 195 measures the SCHEDULE with length
  held constant — no length change anywhere, so transfer cannot
  explain any gap it finds.
- 173 measured the gap-vs-steps curve at double length and found it
  does not extrapolate. 195 does not read trajectories — it measures
  endpoints only, which is the lesson 173 teaches.
- 176 measured position-weighted loss and killed gradient sparsity as
  the wall's cause; its bucket signature (>= 0.03 nats late-vs-2) is
  reused here only as a secondary diagnostic, not as the mechanism.
- 190/191 measured phasing ACROSS corpora (code -> WikiText beats
  interleave by 0.41 at matched 50/50; dose scales the gain
  sub-linearly). 195 applies no corpus change and no length change —
  the only difference between (c)/(d) and (b) is the number of
  cosines. If the schedule is inert here, 190/191's phasing finding
  is untouched (it was never a schedule claim); if the schedule
  fires here, 190/191's (c)-vs-(b) gaps inherit a schedule
  component and the run must re-read them — record that implication
  in the Result section either way.
- 194 measured ORDER confounded with schedule (both arms two-phase,
  different length orders). 195 is the decomposition 194's spec
  pre-registered: hold length constant, vary only the schedule.
  A tie here does not re-litigate 194 — it eliminates one of its
  two explanations, which is the screen's product.
- 179/181 (sequential-stream training / state carry) do not apply:
  no window order is changed (random windows throughout, the 181
  pool protocol is the verified way to change window order and is
  not used here) and no state is carried across the link — the link
  is `--init-from` weights only, fresh moments, exactly as in 166.

## NOT-included list

- The single 500-step cosine across the length change (candidate
  196, a separate screen — the two halves need separate (a)/(b)
  anchors and separate verdicts; merging them would confound the
  decomposition again).
- A three-phase schedule (seq-64 -> seq-128 -> seq-256): confounds
  order and schedule again (three cosines + two length changes) —
  only after 195/196 decompose the two-phase case.
- Length curriculum ACROSS corpora (code at one length, WikiText at
  another — confounds corpus phasing with length phasing; 190/191
  already own the corpus-phasing axis).
- A third length (seq-512 legs — 173's lesson: a length re-test
  needs a new discriminator, and this screen's discriminator is
  schedule, not length).
- More steps (173 closed the "longer training" direction with a
  measurement worse than a plateau — the gap narrows, it does not
  widen).
- LR schedule sweeps as the candidate (optimiser-scope changes are
  CLOSED; the two-cosine shape here is inherited from the verified
  166/190/194 machinery, not the hypothesis — the hypothesis is
  whether the schedule explains 194's gain, and the verdict's
  schedule-inert branch is what keeps the two apart). No T_max
  variations, no warmup variations.
- Stacking with the 190 code curriculum (a curriculum x curriculum
  combo — only after the 195/196 decomposition lands, per 194's
  follow-up note).

## Implementation

- Reuse everything verified: the 166/190/194 two-link `--init-from`
  chain (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), probe (`probe_194_grad.py` shape — re-run for the
  (c)/(d) builds, do not re-derive; the builds are the 169(c) build
  at one length each), leak gates, smokes, `run-194-screen.sh`
  structure. The ONLY new code is the phase-length wiring in the
  screen script ((c) 100+100 at seq-256, (d) 400+400 at seq-64) — no
  new trainer flags.
- The probe must verify: weight-equality 0.0 at the link, loss
  continuity 0.0, fresh moments (len(opt.state)==0), fine-tune loss
  falls in 5 steps, router connected at the phase-2 start
  (superchunks >> 1 — the 166 deviation (c) check, read the chunk
  stats before judging (c)/(d)), phase-1 and phase-2 param counts
  both 1,183,952.
- Smoke windows (prior instance measurements exist for both — verify,
  do not re-derive): (c)-phase1 is 100 steps seq-256, the same leg
  shape as 194's (d)-phase1 — window 11.35–11.55 (194's instance
  value 11.4455). (d)-phase1 is 400 steps seq-64, the same leg shape
  as 194's (c)-phase1 — window 12.92–13.02 (194's instance value
  12.9758; local value 12.9701). If the instance re-measure
  contradicts a window by > 0.10, re-base from the instance
  measurement (190 precedent), do not kill on the estimate.
- Screen script modeled on run-194-screen.sh (25 files): control
  smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
  grad probe + weight-equality + router-connected at both links +
  (c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64) + Screen B
  (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1. Leg count: (a) 4,
  (b) 4, (c) 4 (2 training runs x 2 evals) + (c)-phase1 diagnostic
  2, (d) 4 + (d)-phase1 diagnostic 2 = 20 legs + 5 smokes = 25
  files. Keep the summary None-guards (190 lesson — the 100-step
  seq-256 phase-1 legs record val_at_100=None),
  `test_eval_loss` never `test_perplexity` (186 lesson), fatal smoke
  asserts (188 lesson). The (c)/(d) phase-1 diagnostic legs are
  evaluated at their own length only — they are not verdict legs.
- Expected screen cost: ~2 h / ~$1.30-1.80 on the CPU instance
  (same shape as 194: 12 training runs, 20 legs). No Kaggle,
  no GPU.

## Screen

`scripts/cpu-screen/run-195-screen.sh` (modeled on
run-194-screen.sh, CPU-instance fire-and-forget path): control
smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
grad probe + weight-equality at both links + router-connected at
both links + (c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64)
+ Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 25 result
files (5 smokes + 20 legs). GATED on Q-impl-195 being
driver-verified DONE. No generation step, no Kaggle, no feasibility
gate — the only gates are the standard ones (probe, leak, smokes,
anchors).

Follow-up: if the schedule-effect branch fires, the next question is
whether 190/191's (c)-vs-(b) gaps inherit a schedule component
(they used the same two-link shape) and whether the winning schedule
stacks with the 190 curriculum; if the schedule-inert branch fires,
196's order-alone result decides between order and interaction, and
the length-curriculum line proceeds on 196's answer.

## Sources

- 166 screen: LOCATED FINDING, tokens half; transfer fails (37%
  transfer efficiency; (d) 6.0416 beats (c) 7.9323 by 1.89)
  (LESSONS.md Dec 4).
- 173 screen: KILLED, gap shrinks with training (-0.09 to -0.16 vs
  +0.10-0.20 predicted); trajectories do not extrapolate across
  lengths (LESSONS.md Dec 5).
- 176 screen: KILLED, late-position gradient amplification does not
  move the bucket profile (LESSONS.md Dec 6).
- 190 screen: LOCATED FINDING, sequential transfer 0.9322, sequential
  beats interleave by 0.4086 at matched 50/50 (LESSONS.md Dec 8).
- 191 screen: LOCATED FINDING, dose scales the curriculum gain,
  0.4192 @ 25% (LESSONS.md Dec 8).
- 194 screen: LOCATED FINDING (order gap, curriculum branch NOT
  fired) — (c)−(d) +0.3550 / +0.3745, both two-phase arms beat (b)
  at seq-256 (+0.70 / +0.33) and lose at seq-64 (−0.27 / −0.62),
  buckets uniform (4th in a row) (LESSONS.md Dec 9).
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson —
  pre-register the band from the paired-vs-unpaired shift
  distribution (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
