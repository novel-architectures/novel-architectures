# Candidate 194 — Length curriculum within WikiText: short→long vs long→short vs flat

> Design batch 193, Dec 8, 2026 (~23:50 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (193 edit-based self-rewrite, 194 length
> curriculum) — see candidates/193-design-report.md for why these two
> survive scrutiny and what was rejected. Big-idea round continues
> (Thomas, Dec 7): whole new architectures, not tweaks — and the live
> lead is still the data domain, not another architecture piece (190/191
> closed the code dose x phasing 2x2; this batch asks whether phasing
> matters WITHIN one corpus, by length, after proving it matters
> ACROSS corpora).

## Name

Length curriculum on WikiText only: train the first half of the token
budget at seq-64 then the second half at seq-256 (short→long), vs the
reverse order (long→short), vs flat training at one length — all at
matched total tokens (409,600 chars/leg). Does the ORDER of lengths
matter, or only the lengths themselves?

## Core mechanism (in plain words)

190/191 proved that ORDER matters across corpora: the same code and
WikiText tokens, ordered code-then-WikiText instead of interleaved,
transfer 0.93 ppl instead of 0.52 — phasing buys 0.41 at matched
tokens. But no screen has ever asked whether ordering matters WITHIN
one corpus. The natural next ordering is length: start short (the model
learns local structure first, cheaply) then go long (it already knows
the local patterns and can spend its capacity on long-range use) — the
classic curriculum intuition — vs the reverse (start long, then short).
If short→long beats flat at seq-256, length ordering is a real lever
and the curriculum intuition survives its first test in this run. If
short→long wins ONLY at seq-256 while long→short wins ONLY at seq-64,
that is recency, not curriculum: the last phase dominates the eval,
and ordering is just "what you trained on last." The (d) reverse-order
arm is what separates those two stories — without it, a short→long win
at seq-256 would be uninterpretable. This screen isolates ORDER with
everything else matched: same corpus, same tokens, same architecture,
same schedule shape, only the sequence of lengths differs.

## Why this, why now

- This is 190/191's phasing logic applied to the one ordering axis
  the run has never tested. Dose x phasing is closed for code (the
  2x2 is complete); length x phasing is the same question inside
  WikiText, and it is cheap — same screen cost as a normal screen,
  no new data, no new hardware, reuses the verified two-link
  `--init-from` machinery (166/190).
- The counter-evidence is named first, because it is strong: 166
  measured cross-length transfer directly and found it weak —
  seq-256 pretrain -> seq-64 fine-tune captures only ~37% of the
  tokens gain, and the tokens-matched control (d) beats the transfer
  arm by 1.89. If lengths barely transfer, ordering them should
  barely matter either — the honest prior is a tie, or a recency
  pattern. And 173 showed the gap-vs-steps curve is length-specific
  and does not extrapolate across lengths, which warns that any
  trajectory story (e.g. "short-first builds a better foundation")
  needs an endpoint measurement, not a curve reading — this screen
  measures endpoints only.
- The falsifier differs from 166's in the respect that matters: 166's
  arms saw only ONE length each (except the tokens-matched control),
  so it could not separate "length A transfers poorly to length B"
  from "the ORDER of A and B matters." Here both arms see BOTH
  lengths at the same token counts — the only difference is order.
  If (c) and (d) tie each other while both tie (b), ordering is dead
  as a mechanism inside one corpus, and the phasing finding stays a
  cross-corpus phenomenon (code -> WikiText), not a general
  curriculum principle. That is a decided negative, not a grey zone.
- The cost side is already measured, so the screen measures only the
  ordering side. The token-law yardstick (b)-(a) is known from every
  v2 screen. (c) and (d) train on 409,600 total chars each — the same
  as each (a)/(b) leg — so the (c)-vs-(b) comparison at each eval
  length is tokens-matched. The one confound is the LR schedule (see
  Mechanism): (c)/(d) use two fresh cosines (one per phase, the
  166/190 shape) while (b) uses one. The verdict's curriculum branch
  therefore requires BOTH the practical gap vs (b) AND the order gap
  vs (d) — a schedule artifact cannot fire it alone (if (c) ≈ (d)
  but both beat (b), that is a schedule effect, recorded as such).
- Honest expectation, stated before the screen: a PASS is essentially
  impossible. (c) would need to beat (b) by >= 0.10 at BOTH screens
  AND pass both bars, from ordering alone, with the same tokens and
  the same architecture — no ordering effect in the run has ever
  bought 0.10 at both screens (190's phasing bought 0.41 at seq-256
  but that came with a corpus change). The screen's product is the
  order-vs-recency adjudication, not a pass.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params — the 191 probe's measured
(b) count; the impl agent verifies it, does not re-derive it).

Token budget: 409,600 chars per training run (batch 8), matched across
all arms at each eval length.

- Arm (c) short→long: phase 1 = 400 steps at seq-64 (204,800 chars),
  then phase 2 = 100 steps at seq-256 (204,800 chars) via
  `--init-from` the phase-1 checkpoint (same seed at the link,
  weights only, fresh optimizer moments — the 166 mechanism). Each
  phase has its own fresh cosine LR schedule with T_max = its own
  steps (the 166/190 shape: each phase is a fully-decayed final
  model at its own T_max). ONE training run per seed (500 steps
  total), evaluated at BOTH seq-64 and seq-256.
- Arm (d) long→short: the mirror — phase 1 = 100 steps at seq-256,
  then phase 2 = 400 steps at seq-64, same link, same schedule shape,
  same tokens. ONE training run per seed, evaluated at BOTH lengths.
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured in-screen
  as usual.

Why two fresh cosines instead of one 500-step cosine: reusing the
verified 166/190 two-link machinery with NO new trainer flags (the
run's impl-risk history says new flags are the most common launch
failure mode). The schedule confound vs (b) is real and is handled in
the verdict (the curriculum branch needs the (c)-vs-(d) order gap
too), not hidden. A single 500-step cosine would isolate ordering
more cleanly vs (b) but needs a new `--lr-continue` flag and a new
schedule shape — recorded as the follow-up if the (c)-vs-(d) gap
fires and the schedule confound needs separating.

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

(c) Short→long curriculum: 400 steps seq-64 -> 100 steps seq-256,
`--init-from` at the link, fresh moments, fresh cosine per phase.
Total 409,600 chars/leg.

(d) Long→short curriculum: 100 steps seq-256 -> 400 steps seq-64,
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

Decisive quantities (two-seed means, per-seed gaps alongside):
the (c)-vs-(b) gaps at both screens, the (d)-vs-(b) gaps at both
screens, and the (c)-vs-(d) gaps at both screens (the order gap).
Positive = the first arm beats the second, in ppl.

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both bars
  (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: essentially
  impossible (see "Why this, why now"). (If (d), not (c), is the arm
  that passes both bars, the same branch fires with (d) in (c)'s
  place — the branch is about an ordering win, and the order that
  wins is whatever the measurement says.)
- LOCATED FINDING (length curriculum): (c) beats (b) by >= 0.10 at
  seq-256 AND (c) beats (d) by >= 0.10 at seq-256, with no give-back
  at seq-64 ((c) loses to (b) there by < 0.05). Short-first teaches
  durable long-context use that long-first does not — ordering is a
  real lever inside one corpus, and the curriculum intuition survives.
  (Mirror: the same branch fires for (d) at seq-64 with the (d)-vs-(c)
  order gap — long-first teaching short-context use. Whichever fires
  is the located direction; if both fire, both are recorded.)
- LOCATED FINDING (recency, not curriculum): (c) beats (b) by >= 0.10
  ONLY at seq-256 (its last phase's length) AND (d) beats (b) by
  >= 0.10 ONLY at seq-64 (its last phase's length), each with a tie
  (< 0.05) at the other screen. The last phase dominates the eval;
  ordering is recency, and the curriculum claim is dead as a
  mechanism. This is a located fact, not a pass — record the two
  one-sided gaps exactly. (If only ONE of the two one-sided gaps
  fires, that half is recorded as a recency-shaped lead and the other
  half as a tie — the branch fires in its single-half form, same as
  168's single-half shape.)
- LOCATED FINDING (schedule effect): (c) ≈ (d) (within 0.05 at both
  screens) but BOTH beat (b) by >= 0.10 at either screen. The gain
  comes from the two-phase schedule (two fresh cosines), not from the
  order — a training-schedule finding, not a curriculum finding.
  Record it; the follow-up is the single-500-step-cosine variant
  that separates schedule from order.
- LOCATED FINDING (long-range, secondary — fires alongside whichever
  gap branch applies): the winning arm's bucket profile at seq-256
  shows late-bucket concentration (buckets 3-4 CE improves relative
  to bucket 2 by >= 0.03 nats, the 176 signature) vs (b). If the gain
  is uniform (three uniform profiles in a row: 188, 190, 191), the
  mechanism claim narrows the same way and the comparison reduces to
  the order adjudication.
- KILLED: (c) and (d) both tie (b) (within 0.05) at both screens —
  length ordering adds nothing; the phasing finding stays a
  cross-corpus phenomenon (code -> WikiText), not a general
  curriculum principle. If either arm LOSES to (b) by > 0.05 at
  either screen, record that instead of a tie (the 181 shape, in
  curriculum form — an ordering that actively hurts).
- INCONCLUSIVE: any decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if the (c)-vs-(d)
  order gap lands within 0.02 of the 0.10 threshold, the verdict
  reads INCONCLUSIVE rather than firing a located branch on a
  threshold-margin smaller than seed noise — the 163d margin was
  0.0008 and the run does not repeat that shape.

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

## What 166/173/176/190/191 just measured (why this is not a repeat)

- 166 measured cross-length TRANSFER (one length per arm, plus a
  tokens-matched control) and found it weak (37% efficiency, transfer
  loses to tokens by 1.89). 194 measures ORDER (both lengths in both
  arms, only the sequence differs). 166 could not separate "length A
  transfers poorly to B" from "the order of A and B matters"; 194
  can, because (c) and (d) are order-mirrors.
- 173 measured the gap-vs-steps curve at double length and found it
  does not extrapolate (the gap SHRINKS with training, -0.09 to
  -0.16, against a +0.10-0.20 prediction). 194 does not read
  trajectories — it measures endpoints only, which is the lesson 173
  teaches. A length-curriculum claim that rested on a trajectory
  reading would be a repeat of 173's mistake; this spec rests on
  endpoint gaps.
- 176 measured position-weighted loss and killed gradient sparsity as
  the wall's cause; its bucket signature (>= 0.03 nats late-vs-2) is
  reused here only as a secondary diagnostic, not as the mechanism.
- 190/191 measured phasing ACROSS corpora (code -> WikiText beats
  interleave by 0.41 at matched 50/50; dose scales the gain
  sub-linearly). 194 applies the same phasing logic INSIDE one
  corpus, by length. If ordering matters only across corpora, 194
  kills cleanly and the phasing finding is scoped, not overturned.
- 179/181 (sequential-stream training / state carry) do not apply:
  no window order is changed (random windows throughout, the 181
  pool protocol is the verified way to change window order and is
  not used here) and no state is carried across the link — the link
  is `--init-from` weights only, fresh moments, exactly as in 166.

## NOT-included list

- A single 500-step cosine across the two phases (cleaner vs (b),
  needs a new `--lr-continue` flag — the follow-up if the (c)-vs-(d)
  gap fires and the schedule confound needs separating, not this
  screen's design; reusing verified machinery beats a cleaner
  confound profile when the confound is adjudicated in the verdict).
- Length curriculum ACROSS corpora (code at one length, WikiText at
  another — confounds corpus phasing with length phasing; 190/191
  already own the corpus-phasing axis).
- A third length (seq-512 legs — 173's lesson: a length re-test
  needs a new discriminator, and this screen's discriminator is
  order, not length; seq-512 would double the screen cost for a
  length question, not an order question).
- More steps (173 closed the "longer training" direction with a
  measurement worse than a plateau — the gap narrows, it does not
  widen).
- LR schedule sweeps as the candidate (optimiser-scope changes are
  CLOSED; the two-cosine shape here is inherited from the verified
  166/190 machinery, not the hypothesis — the hypothesis is order,
  and the verdict's schedule-effect branch is what keeps the two
  apart).

## Implementation

- Reuse everything verified: the 166/190 two-link `--init-from`
  chain (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), probe (`probe_190_grad.py` shape — re-run for the
  (c)/(d) builds, do not re-derive; the builds are the 169(c) build
  at two lengths), leak gates, smokes, `run-190-screen.sh`
  structure. The ONLY new code is the curriculum wiring in the
  screen script (phase-1 legs at one length, phase-2 legs at the
  other, per arm) — no new trainer flags.
- The probe must verify: weight-equality 0.0 at the link, loss
  continuity 0.0, fresh moments (len(opt.state)==0), fine-tune loss
  falls in 5 steps, router connected at the phase-2 start
  (superchunks >> 1 — the 166 deviation (c) check, read the chunk
  stats before judging (c)/(d)), phase-1 and phase-2 param counts
  both 1,183,952.
- Screen script modeled on run-191-screen.sh (25 files): control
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
  (same shape as 190/191: 12 training runs, 20 legs). No Kaggle,
  no GPU.

## Screen

`scripts/cpu-screen/run-194-screen.sh` (modeled on
run-191-screen.sh, CPU-instance fire-and-forget path): control
smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
grad probe + weight-equality at both links + router-connected at
both links + (c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64)
+ Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 25 result
files (5 smokes + 20 legs). GATED on Q-impl-194 being
driver-verified DONE. No generation step, no Kaggle, no feasibility
gate — the only gates are the standard ones (probe, leak, smokes,
anchors).

Follow-up: if the curriculum branch fires, the next question is the
single-500-step-cosine variant (separates schedule from order) and
whether the winning order stacks with the 190 curriculum (code phase
at the winning order's first length — a curriculum x curriculum
combo, only after this screen); if the recency branch fires, the
length-curriculum line closes and the phasing finding is scoped to
cross-corpus ordering; if the schedule-effect branch fires, the
single-cosine variant is the owed follow-up.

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
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson —
  pre-register the band from the paired-vs-unpaired shift
  distribution (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
