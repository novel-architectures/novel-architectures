# Candidate 197 — Stacked curricula: code phase at the winning length order's first length

> Design batch 197, Dec 9, 2026 (~08:20 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (197 stacking, 198 length-dose) — see
> logs/design-197.md for why these two survive scrutiny and what was
> rejected.

## Name

Stacked curricula: the 190 code curriculum (code phase -> WikiText
phase) run INSIDE the 194 length order (short->long vs long->short),
so the length change and the corpus change happen at the same link —
does the winning length order stack with the code curriculum, or do
the two curricula interfere?

## Core mechanism (in plain words)

194 found an order gap: short->long beats long->short by ~0.37 at
both screens, WikiText-only. 190 found a curriculum gap: a code
phase followed by a WikiText phase beats the half-token WikiText
control by 0.93 at seq-256. Both are phasing effects — the order in
which the model sees things changes what it keeps. This screen puts
one phasing inside the other: phase 1 is code at one length, phase 2
is WikiText at the other length, so the link changes BOTH the corpus
and the length at once. If the two effects stack, the short->long
code-first arm should beat the long->short code-first arm by about
194's gap AND beat 194's own short->long arm outright (the code
phase adding on top of the length order). If they interfere — if the
code phase swamps the length signal, or the length change destroys
the code transfer — the order gap collapses even though each
curriculum works alone. The decisive quantities are the (c)-(d)
ORDER GAP at both screens (same quantity as 194, same schedule
shape, so directly comparable to 194's 0.3550/0.3745) and the
STACKING LEVEL of (c) against 194's (c) at seq-256 (5.6459).

## Why this, why now

- This is the follow-up the 196 spec pre-registered in so many
  words: "if the order-survives branch fires, the length-curriculum
  line is a real mechanism and the next question is whether the
  winning order stacks with the 190 curriculum (code phase at the
  winning order's first length — a curriculum x curriculum combo)".
  The order-survives branch fired (196: gap 0.2393/0.1803, partial
  form), so the follow-up is owed. The 195 design log recorded
  "190 stacking as premature" — that was before the decomposition
  landed; it is no longer premature.
- The counter-evidence is named first, because it is strong. 166
  measured sequential transfer at 37% efficiency same-domain: phases
  forget most of what the first phase taught. Here the link changes
  TWO things at once (corpus AND length), so the forgetting has two
  chances to bite: the WikiText phase may wash out the code skill
  (190's transfer was already the weaker direction — code helps, but
  (c) still lost to (b) by 0.51 at seq-256), and the length change
  may wash out whatever the code phase kept. The honest prior is
  that the stack is WORSE than either parent alone — the two
  curricula may be two ways of spending the same transfer budget,
  not two additive gains.
- The second counter-consideration: 190's transfer gap was measured
  against a HALF-token control (d), not against (b). The code phase
  bought 0.93 over a weak arm and still lost 0.51 to the full-token
  arm. In this screen the code phase has to add on top of 194's (c),
  which already beats (b) by 0.70 at seq-256 — a strong arm, not a
  weak control. The stacking comparison is therefore the hard one:
  beating 194's (c) by >= 0.10 means the code phase buys something
  the length order did not already buy.
- The cost side is already measured, so the screen measures only the
  composition. Token budget, split, schedule shape, and base are all
  inherited from the parents, so the only new thing is the
  composition itself. The (c)-(d) comparison is tokens-matched and
  exact-mirror (both arms are code-first curricula; only the length
  order differs), and the (c)-vs-194-(c) comparison is
  anchor-guarded (see Verdict): it fires only if (a)/(b) reproduce
  within ±0.10, which is what makes cross-screen levels comparable
  — the 195-vs-194 precedent for reading levels across screens.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).

Token budget: 409,600 chars per training run (batch 8), matched
across all arms at each eval length. Split for (c)/(d): 204,800 code
+ 204,800 WikiText — the 190 split, and the 194 split, at once.

- Arm (c) STACK short->long, code first: phase 1 = code-only at
  seq-64, 400 steps (204,800 chars, union vocab), then phase 2 =
  WikiText-only at seq-256, 100 steps (204,800 chars) via
  `--init-from` the phase-1 checkpoint (same seed at the link,
  weights only, fresh optimizer moments — the 166 mechanism). Each
  phase runs its own fresh cosine with T_max = its own steps (the
  194 schedule shape — the comparator is 194, so the schedule must
  match 194's two-cosine shape; the single-cosine variant is 196's
  and is already measured). ONE training run per seed, evaluated at
  BOTH seq-64 and seq-256.
- Arm (d) REVERSE STACK long->short, code first: the mirror —
  phase 1 = code-only at seq-256, 100 steps, then phase 2 =
  WikiText-only at seq-64, 400 steps, same link, same schedule
  shape. ONE training run per seed, evaluated at BOTH lengths.
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured
  in-screen as usual.

Union vocab REQUIRED for (c)/(d), not optional: phase 2 must init
from phase 1's weights, and a code-vocab-only phase-1 build cannot
transfer its embedding/head rows into a WikiText phase-2 build
(the 190 mechanism — reuse the 190 union-vocab forcing flag, do
not re-derive it). Both phases use the identical build (1,190,918
params, the 190 count); (a)/(b) use the WikiText-vocab build
(1,183,952 params). The vocab confound on the (c)-vs-(b)
comparison is the same as 190's, recorded not hidden — and the
decisive (c)-(d) comparison is within the same union-vocab build,
so it is clean.

Eval is on WikiText valid throughout the verdict legs (the run's
bar), with the 172 bucket reporting (four position buckets, same
eval batches as the screen val) on every phase-2 leg — the bucket
profile is the secondary falsifier (see Verdict), so it is
mandatory, not optional. Phase-1 legs are evaluated on code valid
as diagnostics (did phase 1 learn code? — compare against 190's
5.2584 seq-64 / 6.6348 seq-256, see Falsification). The 0-step
eval of each phase-1 checkpoint on WikiText at phase 2's length is
reported as a diagnostic (it quantifies how much WikiText ability
a code-only model has zero-shot, and it feeds the phase-2-learning
tripwire below).

Why two fresh cosines instead of one: this is the comparator's
shape. 194's gap was measured with two fresh cosines; 196's single
cosine shrank it to ~48-67%. If this screen used the single cosine,
a collapsed gap could be the 196 shrinkage, not the stacking
failure — the composition question would be confounded with the
schedule question the decomposition just settled. The schedule is
held at 194's shape so that any change in the gap is attributable
to the code phase underneath.

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) STACK short->long, code first: code 400 steps seq-64 ->
WikiText 100 steps seq-256, `--init-from` at the link, fresh
moments, fresh cosine per phase. Total 409,600 chars/leg
(204,800 code + 204,800 WikiText).

(d) REVERSE STACK long->short, code first: code 100 steps seq-256
-> WikiText 400 steps seq-64, `--init-from` at the link, fresh
moments, fresh cosine per phase. Total 409,600 chars/leg.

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
(1) the (c)-(d) ORDER GAP at both screens, positive = short->long
beats long->short; (2) the STACKING LEVEL: (c) seq-256 against
194's (c) seq-256 (5.6459), read ONLY if (a)/(b) reproduce within
±0.10 (the anchor guard — a level miss voids the cross-screen
comparison, it does not void the in-screen order gap). The
(c)-vs-(b) and (d)-vs-(b) gaps are reported, not verdict-ed on
except through the PASS branch.

Phase-2-learning tripwire (pre-registered, adapted from 196's
guard): for each arm, phase-2 movement at its own length =
(0-step eval of the phase-1 checkpoint on WikiText at phase 2's
length) minus (phase-2 final val at that length). If the movement
is < 0.05 at BOTH arms, the order-gap reading is weakened to
INCONCLUSIVE (phase 2 learned nothing — near-impossible at full
LR with a fresh cosine, but the tripwire is what makes the reading
honest). If the movement is >= 0.05 at either arm, the branches
below read as written. The 0-step numbers are diagnostics in their
own right (zero-shot code->WikiText transfer); report them either
way.

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both bars
  (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: essentially
  impossible (see "Why this, why now") — both parents lose to (b)
  at seq-64 (194's (c) by 0.27, 190's (c) by 0.41), and the stack
  would need to reverse that. (If (d), not (c), is the arm that
  passes both bars, the same branch fires with (d) in (c)'s place.)
- LOCATED FINDING (stacking — order survives at full size, code
  adds): the order gap is >= 0.10 at BOTH screens AND the seq-256
  gap lands within ±0.15 of 194's 0.3745 AND (c) beats 194's (c) by
  >= 0.10 at seq-256 (anchor-guarded). Both curricula stack: the
  order effect is the same size with a code phase underneath, and
  the code phase adds on top of the length order.
- LOCATED FINDING (order survives, code adds nothing): the order gap
  is >= 0.10 at BOTH screens AND within ±0.15 of 194's at seq-256,
  but (c) ties 194's (c) at seq-256 (within 0.05) — order is the
  mechanism, the code phase is inert on top of it. The stacking
  question is answered no; the order question is answered yes.
- LOCATED FINDING (order survives, partial form): the order gap is
  >= 0.10 at BOTH screens but the seq-256 gap sits > 0.15 below
  194's 0.3745 — order is real, the code phase dilutes it (the 196
  precedent for partial-form language). Record the shrinkage and
  the stacking level alongside, whichever way it reads.
- LOCATED FINDING (interference — order collapses): the order gap is
  within 0.05 at BOTH screens — the code phase swamps the length
  order; the two curricula do not compose. Record the stacking
  level too: if (c) still beats 194's (c), the code phase helped
  while killing the order effect, which is a different finding
  from a plain collapse.
- LOCATED FINDING (long-range, secondary — fires alongside whichever
  gap branch applies): the winning arm's bucket profile at seq-256
  shows late-bucket concentration (buckets 3-4 CE improves relative
  to bucket 2 by >= 0.03 nats, the 176 signature) vs (b). If the
  gain is uniform, that is the seventh uniform profile in a row
  (188, 190, 191, 194, 195, 196) — record it as such; the mechanism
  claim narrows the same way and the comparison reduces to the
  order adjudication.
- KILLED (order reverses with a code phase underneath): (d) beats
  (c) by > 0.05 at either screen — the order flips when the phases
  are also corpus phases, so the 194 order gap does not survive
  composition.
- INCONCLUSIVE: the (c)-(d) gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If the gap is smaller
  than the seed spread, the paired re-screen (171-paired precedent,
  common-init pairing) is the resolution, not a third seed.
  Pre-registered tie-break (163d lesson): if the gap lands within
  0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE rather
  than firing a located branch on a threshold-margin smaller than
  seed noise. The phase-2-learning tripwire above also reads
  INCONCLUSIVE when it fires.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; phase-1 and
phase-2 param counts differ within (c) or (d) (both phases must be
1,190,918 — the union-vocab build; (a)/(b) must be 1,183,952);
`--init-from` weight-equality fails at either link (max abs diff > 0
between the phase-1 checkpoint and the phase-2 init — 166's check);
the fine-tune router disconnects at either link (superchunks -> ~1
in a phase-2 leg — 166 deviation (c)); the leaky control passes the
gate (blind gate); step cost > 3.0x the (a) smoke (operational bound
— the 163/183 lesson: if the instance re-measure contradicts the
bound by > 10%, re-base the bound from the instance measurement, do
not kill on the estimate); phase 2 diverges at the control lr at
smoke scale (no lr re-probe; diagnose, do not re-probe endlessly);
the (b)-(a) yardstick lands wildly outside the v2 screens' measured
range (-0.3314 / -0.6501, ±0.15 band — a measurement the screen
cannot explain, record and defer, do not verdict on a broken
yardstick); the phase-1 code val fails to reproduce 190's (c)-phase1
code val (5.2584 seq-64 / 6.6348 seq-256, ±0.15 band — the phase-1
legs are the same shape as 190's, so a miss is a measurement the
screen cannot explain, record and defer).

## What 166/190/191/194/195/196 just measured (why this is not a repeat)

- 166 measured cross-length TRANSFER same-domain and found it weak
  (37% efficiency). 197 measures ORDER with the corpus changing at
  the link — both arms see BOTH lengths and BOTH corpora at the
  same token counts, so 166's transfer shape cannot explain a
  (c)-(d) gap here; and 166's 37% is the reason the honest prior
  for stacking is low.
- 190/191 measured phasing ACROSS corpora at ONE length per leg
  (phase 1 and phase 2 at the same length within a leg). 197
  changes the length AT the corpus link — the phasing and the
  length order are the same link, not two separate screens. If the
  gap survives here, the order effect is robust to a corpus change
  underneath it; if it collapses, 190/191's phasing finding stays
  untouched (it was never a length-order claim) but the composition
  is closed.
- 194 measured ORDER with the corpus held constant (WikiText both
  phases). 197 is the composition 194's spec pre-registered: hold
  nothing constant at the link except the schedule shape, vary the
  corpus underneath the order. A collapsed gap here does not
  re-litigate 194 — it adjudicates whether the order effect
  composes with the code curriculum, which is the screen's product.
- 195 showed the schedule alone is dead (KILLED); 196 showed the
  order gap survives the single cosine at ~48-67% size. This screen
  uses 194's two-cosine schedule deliberately, so that a changed
  gap reads as a stacking effect, not a schedule effect — the
  decomposition just completed is what makes this screen
  interpretable.
- 188/189 measured code DOSE in interleaved form (0.5236 @ 50%,
  0.0566 @ 25% unpaired). The dose here is fixed at 50% (the 190
  split) so the ONLY change from 190 is the length order
  underneath; the dose question is 191's (sequential 0.4192 @ 25%)
  and is not re-opened here. 198 varies the length split, not the
  code dose.
- 179/181 (sequential-stream training / state carry) do not apply:
  no window order is changed and no state is carried across the
  link — the link is `--init-from` weights only, fresh moments,
  exactly as in 166/190/194.

## NOT-included list

- The reverse curriculum (WikiText phase first, code phase last):
  the eval is on WikiText, so a code phase last would hurt
  WikiText val directly — the only sensible order is code first.
  Not a missing arm, a wrong arm (190 precedent).
- A three-phase stack (code@64 -> WT@64 -> WT@256): confounds the
  composition with a third phase and thins each phase's dose — the
  clean composition is two phases, one link, two changes at once.
  Only after this screen lands.
- A 25% code stack (the 191 dose inside the 197 composition):
  premature — the dose question and the composition question would
  confound each other. Only after 197 adjudicates the composition
  at the 50% dose.
- The single-cosine stack (one 500-step cosine across the stacked
  link): confounds composition with schedule — 196 already owns
  the single-cosine shape, and this screen's comparator is 194.
  Only after 197 lands, if the order survives.
- LR-shape variations, optimiser changes: CLOSED (140/146
  precedent). One schedule shape (194's), no sweep.
- A third length (seq-512 legs — 173's lesson: a length re-test
  needs a new discriminator, and this screen's discriminator is
  composition, not length).
- More steps (173 closed the "longer training" direction).
- Self-rewrite phases (192/193): DEFERRED generation-infeasible
  at both granularities tried; a different generator, not a
  different verifier, would be needed — not this screen.

## Implementation

- Reuse everything verified: the 166/190/194 `--init-from` chain
  (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), the 190 union-vocab forcing flag (verify it exists,
  do not re-derive it), probe (`probe_197_grad.py` modeled on
  `probe_190_grad.py` + `probe_194_grad.py` — re-run for the (c)/(d)
  builds, do not re-derive; the builds are the 169(c) build at two
  lengths on two corpora), leak gates, smokes, `run-196-screen.sh`
  structure (29 files: the phase-2-learning guard needs the 4 extra
  0-step eval-only legs) + `run-190-screen.sh` (code phase-1 legs,
  union vocab). NO new trainer flags — the schedule is 194's shape,
  which needs no new code.
- The probe must verify: weight-equality 0.0 at the link, loss
  continuity 0.0, fresh moments (len(opt.state)==0), fine-tune loss
  falls in 5 steps, router connected at the phase-2 start
  (superchunks > 1.5 at probe scale — the 166 deviation (c) check,
  read the chunk stats before judging (c)/(d)), phase-1 and phase-2
  param counts both 1,190,918, AND the phase-1 code smoke (see
  below). If the (d) probe superchunks land < 2.0, a (d) router
  live watch is owed (a (d) phase-2 leg at superchunks 1.00 is
  stop-and-diagnose, not a verdict — 194 precedent, where the (d)
  probe was 1.75).
- Smoke windows (prior instance measurements exist for one — verify,
  do not re-derive): (c)-phase1 is 400 steps seq-64 code at union
  vocab, the same leg shape as 190's (c)-phase1 — window 14.49–
  14.59 (190's instance value; local value 14.3397). (d)-phase1 is
  100 steps seq-256 code at union vocab — NO prior instance
  measurement on record; the impl agent measures it locally and
  records it as a NEW local measurement, and the instance
  re-measure at launch governs (194 (d)-phase1 precedent: new
  local measurement, re-base from the instance, do not kill on the
  estimate). If the instance re-measure contradicts a window by >
  0.10, re-base from the instance measurement (190 precedent).
- Screen script modeled on run-196-screen.sh (29 files) + the
  run-190-screen.sh code-phase wiring: control smoke30, H-Net
  smoke30, leak gates all arms, leaky controls FAIL, grad probe +
  weight-equality + router-connected at both links + (c)-phase1 /
  (d)-phase1 smokes, then Screen A (seq-64) + Screen B (seq-256),
  arms (a)/(b)/(c)/(d), seeds 0 + 1. Leg count: (a) 4, (b) 4, (c) 4
  (2 training runs x 2 evals) + (c)-phase1 diagnostic 2, (d) 4 +
  (d)-phase1 diagnostic 2 = 20 legs + 4 eval-only guard legs + 5
  smokes = 29 files. Keep the summary None-guards (190 lesson —
  the 100-step seq-256 legs record val_at_100=None, so never format
  a diagnostic that can be None on a subset of legs), `test_eval_loss`
  never `test_perplexity` (186 lesson), fatal smoke asserts (188
  lesson). The (c)/(d) phase-1 diagnostic legs are evaluated on
  code valid at their own length only — they are not verdict legs.
  The phase-2-learning tripwire numbers (0-step eval of the phase-1
  checkpoint on WikiText at phase 2's length vs phase-2 final val)
  are printed in the summary — they are verdict inputs, not
  optional diagnostics.
- Expected screen cost: ~2 h / ~$1.30-1.80 on the CPU instance
  (same shape as 194/196: 12 training runs, 20 legs + 4 guard
  legs). No Kaggle, no GPU.

## Screen

`scripts/cpu-screen/run-197-screen.sh` (modeled on
run-196-screen.sh + run-190-screen.sh, CPU-instance fire-and-forget
path): control smoke30, H-Net smoke30, leak gates all arms, leaky
controls FAIL, grad probe + weight-equality + router-connected at
both links + (c)-phase1 / (d)-phase1 smokes, then Screen A (seq-64)
+ Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 29 result
files (5 smokes + 20 legs + 4 eval-only guard legs). GATED on
Q-impl-197 being driver-verified DONE. No generation step, no
Kaggle, no feasibility gate — the only gates are the standard ones
(probe, leak, smokes, anchors) plus the router-connected check at
the link.

Follow-up: if the order-survives-at-full-size branch fires, the two
curricula stack and the next question is the 25% code stack (dose
inside the composition) or the single-cosine stack (schedule inside
the composition); if the interference branch fires, the composition
closes and the length-curriculum line and the code-curriculum line
stay separate findings that do not combine; if the order reverses,
194's order gap is re-read as composition-fragile and the
two-cosine schedule is the live lead.

## Sources

- 190 screen: LOCATED FINDING, sequential transfer 0.9322, sequential
  beats interleave by 0.4086 at matched 50/50 (LESSONS.md Dec 8).
- 191 screen: LOCATED FINDING, dose scales the curriculum gain,
  0.4192 @ 25% (LESSONS.md Dec 8).
- 194 screen: LOCATED FINDING (order gap, curriculum branch NOT
  fired) — (c)-(d) +0.3550 / +0.3745, both two-phase arms beat (b)
  at seq-256 (+0.70 / +0.33) and lose at seq-64 (-0.27 / -0.62),
  buckets uniform (4th in a row); its spec pre-registers this
  stacking variant as the follow-up (LESSONS.md Dec 9).
- 195 screen: KILLED, schedule dead outright (LESSONS.md Dec 9).
- 196 screen: LOCATED FINDING (order survives the single cosine),
  partial form — gap 0.2393 / 0.1803, reset amplifies rather than
  creates (LESSONS.md Dec 9).
- 166 screen: LOCATED FINDING, tokens half; transfer fails (37%
  transfer efficiency; (d) 6.0416 beats (c) 7.9323 by 1.89)
  (LESSONS.md Dec 4).
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson —
  pre-register the band from the paired-vs-unpaired shift
  distribution (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
