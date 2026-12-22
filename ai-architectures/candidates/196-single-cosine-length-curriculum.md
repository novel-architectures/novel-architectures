# Candidate 196 — Single 500-step cosine across the length change: order alone

> Design batch 195, Dec 9, 2026 (~03:55 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (195 schedule-alone, 196 order-alone) — they
> are the two halves of one decomposition of 194's confounded gain, and
> each is falsifiable on its own. See logs/design-195.md for why these
> two survive scrutiny and what was rejected.

## Name

Single 500-step cosine across the length change: train the first half
of the token budget at seq-64 then the second half at seq-256 (short→
long), vs the reverse order (long→short), vs flat training — all at
matched total tokens (409,600 chars/leg) and all under ONE cosine LR
schedule with T_max = 500 steps total, continued across the
`--init-from` link instead of restarting. Does the ORDER gap survive
when the LR reset is taken away?

## Core mechanism (in plain words)

194's two-phase arms changed TWO things at the link: the length AND
the LR schedule (a fresh cosine, restarting at max LR). 195 holds the
length constant and varies the schedule; this screen does the mirror
— it holds the schedule constant (one cosine across both phases) and
keeps the length change. If short→long still beats long→short by
~0.37 at both screens with no LR reset anywhere, order is the
mechanism and the reset was never needed. If the gap collapses to ~0,
order needs the reset to appear — the gain is an interaction between
the length change and the re-heating, not a property of either alone.
The decisive quantity is the (c)−(d) ORDER GAP, not (c)-vs-(b):
under one cosine the phase-2 legs run at low LR by construction
(~9.5% of max at the link, decaying to min), so the arms' levels
will sit below 194's and (c)-vs-(b) is not interpretable. The
(c)−(d) comparison is clean because both arms suffer the low-LR
phase 2 symmetrically — they are exact mirrors of each other.

## Why this, why now

- This is the follow-up 194's spec pre-registered in so many words:
  "if the (c)-vs-(d) gap fires and the schedule confound needs
  separating" — the gap fired (0.355 / 0.375, per-seed agreement,
  spread 0.018), so the follow-up is owed. It is the second half of
  the decomposition this batch exists to run (195 is the first).
- The counter-evidence is named first, because it is strong, and it
  is a genuine threat to this screen's interpretability, not just to
  its outcome. Under a single 500-step cosine, phase 2 starts at
  ~9.5% of max LR and decays — phase 2 barely learns. If phase 2
  learns almost nothing, (c) and (d) are nearly their phase-1 models
  evaluated at two lengths, and any (c)−(d) gap is a length-training
  gap, not an order gap. The screen therefore carries a pre-registered
  phase-2-learning guard (see Verdict): report phase 2's val movement
  at its own length against the 0-step eval of the phase-1 checkpoint
  at that length, and if the movement is < 0.05 at both arms the
  order-gap reading is weakened to INCONCLUSIVE rather than firing a
  located branch. The guard is what makes a collapsed gap a finding
  instead of an artifact.
- The second counter-consideration: 166 measured cross-length transfer
  at only ~37% efficiency — a low-LR phase 2 at a NEW length is the
  weakest form of transfer the run has tried, so the honest prior is
  that the gap shrinks even if order is real. The screen distinguishes
  "gap survives at full size" from "gap survives, smaller" from "gap
  gone" — all three are pre-registered readings, not post-hoc ones.
- The cost side is already measured, so the screen measures only the
  order side. The token-law yardstick (b)-(a) is known from every v2
  screen. (c) and (d) train on 409,600 total chars each — the same as
  each (a)/(b) leg — so the (c)-vs-(d) comparison at each eval length
  is tokens-matched, and the arms are exact mirrors.
- Honest expectation, stated before the screen: a PASS is essentially
  impossible. (c) would need to beat (b) by >= 0.10 at BOTH screens
  AND pass both bars, from ordering alone, with a low-LR second phase
  — no ordering effect in the run has ever bought 0.10 at both
  screens, and 194's (c) itself failed the seq-64 bar by 0.44 with a
  full-LR phase 2. The screen's product is the order adjudication,
  not a pass.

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

- Arm (c) short→long under ONE cosine: phase 1 = 400 steps at seq-64
  (204,800 chars), then phase 2 = 100 steps at seq-256 (204,800
  chars) via `--init-from` the phase-1 checkpoint (same seed at the
  link, weights only, fresh optimizer moments — the 166 mechanism).
  ONE cosine LR schedule across both phases with T_max = 500 steps
  total: phase 1 runs cosine steps 0–400, phase 2 runs cosine steps
  400–500 (new flag `--lr-continue`, see Implementation). ONE
  training run per seed (500 steps total), evaluated at BOTH seq-64
  and seq-256.
- Arm (d) long→short under ONE cosine: the mirror — phase 1 = 100
  steps at seq-256, then phase 2 = 400 steps at seq-64, same link,
  same single cosine (T_max = 500). ONE training run per seed,
  evaluated at BOTH lengths.
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured in-screen
  as usual.

Why one cosine instead of two: this is the point of the screen. The
LR at the link is the continued cosine value at step 400 (~9.5% of
max LR, decaying to min over phase 2), NOT max LR. The impl agent
verifies the LR at the link in the probe (see Implementation) — a
screen whose defining flag silently restarted the cosine would be
194 again, not a test of it. The phase-2-learning guard (see Verdict)
is the check that the low-LR phase 2 still learns enough for the
order gap to be measurable.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the bucket profile is the secondary
falsifier (see Verdict), so it is mandatory, not optional. Phase-1
legs are evaluated at their own length as diagnostics (did phase 1
learn at its length? — the 166 router-connected check applies at the
link: superchunks must stay >> 1 in the phase-2 legs). Phase-2
learning is measured against the 0-step eval of the phase-1
checkpoint at phase 2's length (the 194 cross-length-eval machinery,
reused as a diagnostic).

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) Short→long under one cosine: 400 steps seq-64 -> 100 steps
seq-256, `--init-from` at the link, fresh moments, ONE cosine
T_max = 500 across both phases. Total 409,600 chars/leg.

(d) Long→short under one cosine: 100 steps seq-256 -> 400 steps
seq-64, `--init-from` at the link, fresh moments, ONE cosine
T_max = 500 across both phases. Total 409,600 chars/leg.

## Bars (protocol v2, computed per screen)

- Seq-64 bar: re-measured (a) seq-64 mean - 0.5. Expected 5.7737
  (from (a) 6.2737).
- Seq-256 bar: re-measured (a) seq-256 mean - 0.5. Expected 6.4980
  (from (a) 6.9980).
- The 6.46 figure in older specs is stale (172 lesson: it came from an
  older (a) mean of 6.96); the script computes 6.4980 from the
  re-measured (a). Do not quote 6.46 as the bar.

## Verdict

Decisive quantity (two-seed means, per-seed gaps alongside): the
(c)−(d) ORDER GAP at both screens. Positive = short→long beats
long→short, in ppl. The (c)-vs-(b) and (d)-vs-(b) gaps are NOT
decisive (phase 2 runs at low LR by construction — report them, do
not verdict on them).

Phase-2-learning guard (pre-registered, applies before any branch
below): for each arm, phase-2 val movement at its own length =
(0-step eval of the phase-1 checkpoint at phase 2's length) minus
(phase-2 final val at that length). If the movement is < 0.05 at
BOTH arms, the order-gap reading is weakened to INCONCLUSIVE (the
screen measured phase-1 models, not order) — no located branch
fires, no kill fires. If the movement is >= 0.05 at either arm, the
branches below read as written.

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both bars
  (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: essentially
  impossible (see "Why this, why now"). (If (d), not (c), is the arm
  that passes both bars, the same branch fires with (d) in (c)'s
  place — the branch is about an ordering win, and the order that
  wins is whatever the measurement says.)
- LOCATED FINDING (order survives the single cosine): (c)−(d) >= 0.10
  at BOTH screens, same direction as 194. Strong form: the seq-256
  gap lands within ±0.15 of 194's 0.3745 — order is the mechanism,
  the LR reset was never needed. (Partial form: the gap survives at
  >= 0.10 but smaller than 194's — order is real, the reset
  amplifies it; record the shrinkage.)
- LOCATED FINDING (interaction — order needs the reset): (c)−(d)
  within 0.05 at both screens AND 195's schedule-alone was inert
  (its (c)-vs-(b) at seq-256 and (d)-vs-(b) at seq-64 both within
  0.05). Neither component alone reproduces 194's gain; the gain
  needs the length change AND the LR reset together. (Conditional
  reading: if 195 found a schedule effect instead, then a collapsed
  gap here means the order gap was a reset artifact — the reset
  creates the order effect, and the schedule explains 194. Record
  whichever conditional applies, with 195's numbers cited.)
- LOCATED FINDING (long-range, secondary — fires alongside whichever
  gap branch applies): the winning arm's bucket profile at seq-256
  shows late-bucket concentration (buckets 3-4 CE improves relative
  to bucket 2 by >= 0.03 nats, the 176 signature) vs (b). If the gain
  is uniform (five uniform profiles in a row would then be 188, 190,
  191, 194, 196), the mechanism claim narrows the same way and the
  comparison reduces to the order adjudication.
- KILLED (order reverses without the reset): (d) beats (c) by > 0.05
  at either screen — the order flips when the reset is removed, so
  the 194 order gap was a reset artifact in the strong sense, not
  just an amplified one.
- INCONCLUSIVE: the (c)−(d) gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If the gap is smaller
  than the seed spread, the paired re-screen (171-paired precedent,
  common-init pairing) is the resolution, not a third seed.
  Pre-registered tie-break (163d lesson): if the gap lands within
  0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE rather
  than firing a located branch on a threshold-margin smaller than
  seed noise. The phase-2-learning guard above also reads
  INCONCLUSIVE when it fires.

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
the LR-continuation invariant fails (see Implementation — the LR at
the link is NOT the continued cosine value, i.e. it restarted at
max LR: the screen is 194 again, stop and fix, do not verdict);
phase 2 diverges at the control lr at smoke scale (no lr re-probe;
diagnose, do not re-probe endlessly); the (b)-(a) yardstick lands
wildly outside the v2 screens' measured range (a measurement the
screen cannot explain, record and defer, do not verdict on a broken
yardstick).

## Joint reading with 195 (the other half of the decomposition)

Let S = the schedule-alone effect measured by 195 ((c)-vs-(b) at
seq-256, (d)-vs-(b) at seq-64) and O = the order-alone effect
measured here (the (c)−(d) gap under one cosine). 194's total is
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
  loses to tokens by 1.89). 196 measures ORDER under one cosine —
  both arms see BOTH lengths at the same token counts, so 166's
  transfer shape cannot explain a (c)−(d) gap here; and 166's 37%
  is the reason the phase-2-learning guard exists (a low-LR phase 2
  at a new length is the weakest transfer the run has tried).
- 173 measured the gap-vs-steps curve at double length and found it
  does not extrapolate. 196 does not read trajectories — it measures
  endpoints only, which is the lesson 173 teaches. A length-order
  claim that rested on a trajectory reading would be a repeat of
  173's mistake; this spec rests on endpoint gaps.
- 176 measured position-weighted loss and killed gradient sparsity as
  the wall's cause; its bucket signature (>= 0.03 nats late-vs-2) is
  reused here only as a secondary diagnostic, not as the mechanism.
- 190/191 measured phasing ACROSS corpora (code -> WikiText beats
  interleave by 0.41 at matched 50/50; dose scales the gain
  sub-linearly). 196 applies the same phasing logic INSIDE one
  corpus, by length, with the schedule held constant — the same
  question 194 asked, with the confound removed. If the gap
  survives here, 194's order gap is a length-order effect, not a
  schedule artifact; if it collapses, 190/191's phasing finding
  stays untouched (it was never a length-order claim) but 194's
  order gap is re-read as schedule/interaction.
- 194 measured ORDER confounded with schedule (both arms two fresh
  cosines, different length orders). 196 is the decomposition 194's
  spec pre-registered: hold the schedule constant (one cosine),
  vary only the order. A collapsed gap here does not re-litigate
  194 — it adjudicates its mechanism, which is the screen's product.
- 179/181 (sequential-stream training / state carry) do not apply:
  no window order is changed (random windows throughout, the 181
  pool protocol is the verified way to change window order and is
  not used here) and no state is carried across the link — the link
  is `--init-from` weights only, fresh moments, exactly as in 166.

## NOT-included list

- The two-phase-at-one-length variant (candidate 195, a separate
  screen — the two halves need separate (a)/(b) anchors and separate
  verdicts; merging them would confound the decomposition again).
- LR-shape variations (different T_max, e.g. a 400+100 split with
  T_max = 400, or a warmup on phase 2): the single cosine with
  T_max = 500 IS the hypothesis's control condition — varying it
  re-introduces the schedule as a free parameter instead of holding
  it constant. Optimiser-scope changes are CLOSED; one new flag,
  one value, no sweep.
- A three-phase schedule (seq-64 -> seq-128 -> seq-256): confounds
  order and schedule again — only after 195/196 decompose the
  two-phase case.
- Length curriculum ACROSS corpora (code at one length, WikiText at
  another — confounds corpus phasing with length phasing; 190/191
  already own the corpus-phasing axis).
- A third length (seq-512 legs — 173's lesson: a length re-test
  needs a new discriminator, and this screen's discriminator is
  order, not length).
- More steps (173 closed the "longer training" direction with a
  measurement worse than a plateau — the gap narrows, it does not
  widen).
- Stacking with the 190 code curriculum (a curriculum x curriculum
  combo — only after the 195/196 decomposition lands, per 194's
  follow-up note).

## Implementation

- Reuse everything verified: the 166/190/194 two-link `--init-from`
  chain (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), probe (`probe_194_grad.py` shape — re-run for the
  (c)/(d) builds, do not re-derive; the builds are the 169(c) build
  at two lengths), leak gates, smokes, `run-194-screen.sh`
  structure. The ONLY new code is the LR-continuation flag and the
  screen script's phase wiring — no other trainer changes.
- NEW FLAG `--lr-continue`: when set with `--init-from`, the cosine
  LR schedule continues from the phase-1 step count instead of
  restarting: T_max = total steps across both phases (500), phase-2
  LR starts at the cosine value at step 400 (~9.5% of max LR) and
  decays to min over the remaining 100 steps. The flag must be
  mutually exclusive with any LR restart behaviour and must not
  change anything when NOT set — regression check: without the flag,
  the 194 probe numbers reproduce exactly.
- The probe must verify: weight-equality 0.0 at the link, loss
  continuity 0.0, fresh moments (len(opt.state)==0), fine-tune loss
  falls in 5 steps, router connected at the phase-2 start
  (superchunks >> 1 — the 166 deviation (c) check, read the chunk
  stats before judging (c)/(d)), phase-1 and phase-2 param counts
  both 1,183,952, AND the LR-continuation invariant: the LR at the
  first phase-2 step equals the continued cosine value at step 400
  (assert < 0.20x max LR and > 0 — log the exact value; if it equals
  max LR the flag silently restarted and the probe FAILS).
- Smoke windows (prior instance measurements exist for both — verify,
  do not re-derive): (c)-phase1 is 400 steps seq-64, the same leg
  shape as 194's (c)-phase1 — window 12.92–13.02 (194's instance
  value 12.9758; local value 12.9701). (d)-phase1 is 100 steps
  seq-256, the same leg shape as 194's (d)-phase1 — window 11.35–
  11.55 (194's instance value 11.4455). If the instance re-measure
  contradicts a window by > 0.10, re-base from the instance
  measurement (190 precedent), do not kill on the estimate.
- Screen script modeled on run-194-screen.sh (25 files): control
  smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
  grad probe + weight-equality + LR-continuation invariant + router-
  connected at both links + (c)-phase1 / (d)-phase1 smokes, then
  Screen A (seq-64) + Screen B (seq-256), arms (a)/(b)/(c)/(d),
  seeds 0 + 1. Leg count: (a) 4, (b) 4, (c) 4 (2 training runs x 2
  evals) + (c)-phase1 diagnostic 2, (d) 4 + (d)-phase1 diagnostic 2
  = 20 legs + 5 smokes = 25 files. Keep the summary None-guards
  (190 lesson — the 100-step seq-256 phase-1 legs record
  val_at_100=None), `test_eval_loss` never `test_perplexity` (186
  lesson), fatal smoke asserts (188 lesson). The (c)/(d) phase-1
  diagnostic legs are evaluated at their own length only — they are
  not verdict legs. The phase-2-learning guard numbers (0-step eval
  of the phase-1 checkpoint at phase 2's length vs phase-2 final
  val) are printed in the summary — they are verdict inputs, not
  optional diagnostics.
- Expected screen cost: ~2 h / ~$1.30-1.80 on the CPU instance
  (same shape as 194: 12 training runs, 20 legs). No Kaggle,
  no GPU.

## Screen

`scripts/cpu-screen/run-196-screen.sh` (modeled on
run-194-screen.sh, CPU-instance fire-and-forget path): control
smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
grad probe + weight-equality + LR-continuation invariant at both
links + router-connected at both links + (c)-phase1 / (d)-phase1
smokes, then Screen A (seq-64) + Screen B (seq-256), arms
(a)/(b)/(c)/(d), seeds 0 + 1, 25 result files (5 smokes + 20 legs).
GATED on Q-impl-196 being driver-verified DONE. No generation step,
no Kaggle, no feasibility gate — the only gates are the standard
ones (probe, leak, smokes, anchors) plus the LR-continuation
invariant.

Follow-up: if the order-survives branch fires, the length-curriculum
line is a real mechanism and the next question is whether the winning
order stacks with the 190 curriculum (code phase at the winning
order's first length — a curriculum x curriculum combo); if the
interaction branch fires, the length-curriculum line closes as a
single-mechanism question and the schedule×order interaction itself
is the finding to carry forward; if the gap reverses, 194's order
gap is re-read as a reset artifact and the two-cosine schedule is
the live lead.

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
  buckets uniform (4th in a row); its spec pre-registers this
  single-cosine variant as the follow-up (LESSONS.md Dec 9).
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson —
  pre-register the band from the paired-vs-unpaired shift
  distribution (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
