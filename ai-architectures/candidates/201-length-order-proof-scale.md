# Candidate 201 — Length-order proof scale: short→long vs long→short vs flat at d=128/1500

> Designed Dec 10, 2026 (~00:20 EST) per Thomas's direct approval that
> night ("try a big test and we'll see how it goes"). Local only, no AWS
> touched, no Kaggle push, no proof launched — spec + queue rows only;
> the driver manages quota and dispatch. SMALL batch, deliberately
> (Thomas, Dec 3): one well thought out experiment beats a million
> random tests. This is a proof-scale test of the length-order finding,
> not a new architecture and not a new screen-scale idea: the
> screen-scale search is converged (design batch 201b returned EMPTY
> Dec 10 ~00:11 EST — no hypothesis survived scrutiny), and the
> length-order effect is the most replicated real effect in the run
> (194, 196, 198 all agree order is real). The question is whether it
> survives scale, and whether the give-back that blocked the
> curriculum claim at screen scale shrinks or disappears when the
> model is 30x bigger in tokens.

## Scale decision (read first — the brief's numbers were checked against disk)

The design brief said "d=256, 16k steps, bar = H-Net 3.713 proof
bar". Those two halves do not belong together, verified from disk:

- The 163(c) proof — the run's only completed proof of a located
  finding — ran at **d=128, 1500 steps, seq-256, batch 32, lr 1e-2,
  Tesla T4 on Kaggle**, two seeds, bar **3.713** (H-Net at d=128/1500).
  Seed 0 val 3.8242 / test 3.9406 in 6150.5s; seed 1 val 3.8092 /
  test 3.9342; two-seed mean val 3.8167 / test 3.9374; failed the bar
  by 0.1037 and the matched 2-stage control 3.6932 by 0.1235.
- The d=256/16k run is H-Net itself: val **3.3109** / test 3.3992,
  ran on AWS Dec 1 for ~$10.24 for ONE run. Its bar is 3.3109, not
  3.713. No curriculum arm has ever run at d=256/16k, no matched
  control exists at that scale, and a d=256/16k curriculum arm would
  run ~10x the 163(c) runtime (~17h per arm) — past the 42,000s
  guard and past any Kaggle session limit. Three arms x two seeds at
  that scale is ~$60+ on AWS, half the remaining budget, for a
  first proof with no measured control.
- So 201 follows the **verified proof pattern: d=128/1500, bar
  3.713, Kaggle first**. That is the scale at which every proof in
  this run has been judged, with a measured bar, a measured matched
  control, a working Kaggle route, and a known cost. The d=256/16k
  confirmation (bar 3.3109, AWS GPU, ~$10+/arm, own budget check)
  is the named follow-up IF 201 passes — it is not this proof.

## Name

Length-order proof scale: the 194 length curriculum (short→long vs
long→short, 50/50 token split, two fresh cosines, `--init-from`
link) rebuilt at the proof scale — d=128, 1500-step-equivalent token
budget, batch 32 — against the flat 169(c) control at the same scale.
Does the order gap hold when the model trains on 30x the tokens,
and does the give-back shrink or disappear?

## Core mechanism (in plain words)

194 found the most replicated real effect in the run: training
short→long beats long→short by ~0.37 at BOTH screen lengths, with
per-seed agreement. 196 showed the gap survives the single cosine
at roughly half to two-thirds size (0.2393 / 0.1803), so order is
the mechanism and the LR reset only amplifies it. 198 showed the
gain survives a 75/25 split (~95% retained, +0.6661) while the
give-back barely moved (0.2487 vs 0.2697) — the give-back is
structural at screen scale, not dose displacement. But every one of
those measurements is at d=64 on 409,600 characters. 163(c) is the
warning: the best located finding in the run (decoder depth, real
at screen scale by 0.128 over the param-matched control) bought
nothing at d=128/1500 (3.8167 vs bar 3.713). Screen-scale effects
do not automatically transfer. This proof asks the same question of
the length order: at 30x the tokens, does short→long still beat
long→short, and does the model still pay for it at short context?

## Why this, why now

- This is the scale-up Thomas approved Dec 10, 2026 ~00:19 EST,
  after the design batch came back empty and the run needed a
  direction call. The options were scale up the best finding, go
  different, or wait for G211/G219. The recommendation given was:
  scale up the length order (the most replicated real effect) and
  let G211/G219 finish in parallel. Thomas said try the big test.
- The counter-evidence is named first, because it is strong: 163(c)
  failed at exactly this scale, and the give-back survived every
  screen-scale attempt to shrink it (50/50, 75/25, single cosine —
  the give-back was 0.27, 0.25, 0.31 across 194/198/196). A
  structural give-back at screen scale is the honest prior for a
  structural give-back at proof scale. The proof distinguishes
  "order holds, give-back remains" from "order holds, give-back
  shrinks" from "order collapses" — all three are pre-registered
  readings, not post-hoc ones.
- The second counter-consideration: at proof scale the flat control
  (b) itself will be far better than at screen scale (plain 2-stage
  H-Net already measures 3.6932 at d=128/1500; 169(c) should beat
  that). The (c)-vs-(b) gap at proof scale is measured against a
  much stronger control, so a 0.10 gap at proof scale is a bigger
  ask in relative terms than 0.10 at screen scale. The bands stay
  absolute (the run's standard 0.05/0.10) — see Verdict — and the
  relative reading is noted, not ruled.
- The cost side is already measured (163(c) precedent: seed 0 took
  6150.5s for 1500 steps at d=128 on a T4), so the proof measures
  only the order question. The token budget is matched across arms
  (12,288,000 chars each — see Mechanism), the schedule shape is
  194's (two fresh cosines, one per phase), and the only difference
  between (c) and (d) is the order of the two phases — exact
  mirrors, as at screen scale.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (screen scale
seq-64 5.9423 / seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`),
at **d=128**. WikiText only — no code corpus, no union vocab. All
arms use the WikiText-vocab build at d=128 (the proof agent records
the exact d=128 param count — 163(c) at d=128 was 3,773,008; 169(c)
at d=128 will differ and must be verified identical across arms,
not re-derived from the d=64 count of 1,183,952).

Token budget: **12,288,000 chars per arm** — the flat proof leg
(1500 steps x batch 32 x seq 256), matched across all arms. This is
30x the screen budget (409,600 chars/leg).

- Arm (b) flat 169(c): 1500 steps at seq-256, batch 32, warmup 100,
  one cosine with T_max = 1500, lr = the probed best (see LR probe).
  This is the standard proof leg shape (the 163(c) proof's shape),
  and the in-proof matched control.
- Arm (c) short→long: phase 1 = 3000 steps at seq-64 (6,144,000
  chars), then phase 2 = 750 steps at seq-256 (6,144,000 chars) via
  `--init-from` the phase-1 checkpoint (same seed at the link,
  weights only, fresh optimizer moments — the 166 mechanism). Each
  phase runs its own fresh cosine with T_max = its own steps
  (the 194 schedule shape), warmup 100 at the start of each phase
  (the proof protocol's warmup value — ~3.3% of phase 1, ~13% of
  phase 2, close to the screen's fractions of 2.5% / 10%). ONE
  training run per seed (3750 steps total), final checkpoint
  evaluated at BOTH seq-256 and seq-64.
- Arm (d) long→short: the mirror — phase 1 = 750 steps at seq-256,
  then phase 2 = 3000 steps at seq-64, same link, same schedule
  shape, same tokens. ONE training run per seed, final checkpoint
  evaluated at BOTH lengths.

Why two fresh cosines instead of one: the comparator is 194. The
196 single-cosine variant is already measured (gap survives at
~48–67%) — this proof scales the exact shape 194 measured, so any
change in the gap or the give-back is attributable to scale, not to
a schedule change. The single-cosine-at-proof-scale variant is a
follow-up only if this proof shows the gap holds.

Why batch 32 instead of the screens' batch 8: the proof protocol
uses batch 32 (163(c) proof JSON: batch 32, seq 256, 1500 steps).
The token budget is what is matched across arms, not the batch —
the screens match chars per leg, and this proof matches chars per
arm (12,288,000). Step counts differ by length by construction
(3000 steps at seq-64 = 750 steps at seq-256 in chars).

LR probe (fairness rule — every GPU proof gets a short lr probe,
then the full run at that lr): 200-step runs at lr 2e-3 / 5e-3 /
1e-2 on the (b) flat config (d=128, seq-256), pick the best
(163(c) precedent: monotone 5.8273 / 5.0925 / 4.8290, 1e-2 best).
All three arms use the probed lr. No re-probe for seed 1 (163(c)
seed-1 precedent: lr already probed).

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on the seq-256 eval of each arm's final checkpoint —
the bucket profile is the secondary falsifier (see Verdict), so it
is mandatory where the proof harness produces it; if the proof
harness cannot produce buckets, record that as a deviation (not a
falsification failure) and the verdict reads on the gaps alone.
Phase-1 checkpoints are evaluated at their own length as
diagnostics (did phase 1 learn at its length? — the 166
router-connected check applies at the link: superchunks must stay
>> 1 in the phase-2 legs). The cross-length evals of the final
checkpoint are eval-only legs: **0 steps, stated in words, and the
summary must assert steps_executed == 0** (the 198 lesson — the
buggy 4.4163 value was 600 extra training steps and must never be
cited; the same class of bug at proof scale would be a 3000-step
leg masquerading as an eval).

## Arms

(a) NOT RUN. At screen scale (a) is the matched H-Net re-measured
in-screen because the bars are computed from it. At proof scale
the bar is FIXED at 3.713 (H-Net's measured d=128/1500 val) — the
163(c) proof did not re-run (a) either. The instrument check is
(b) against the plain 2-stage control 3.6932 instead (see
Falsification). Skipping (a) saves ~1.7h per seed of quota.

(b) Flat 169(c) at d=128/1500: 1500 steps seq-256, batch 32,
warmup 100, cosine T_max 1500, lr = probed best. The in-proof
matched control. No pre-registered value — 169(c) at proof scale
is unmeasured; the expectation is that it beats the plain 2-stage
control 3.6932 (it beats plain H-Net by 0.65 at seq-256 at screen
scale).

(c) Short→long at proof scale: 3000 steps seq-64 -> 750 steps
seq-256, `--init-from` at the link, fresh moments, fresh cosine
per phase, warmup 100 per phase. Total 12,288,000 chars.

(d) Long→short at proof scale: 750 steps seq-256 -> 3000 steps
seq-64, `--init-from` at the link, fresh moments, fresh cosine
per phase, warmup 100 per phase. Total 12,288,000 chars.

## Bars

- Seq-256 val bar: **3.713** (H-Net at d=128/1500, fixed — the
  standing proof bar per Q-128-proof and Q-proof-163c, NOT
  re-measured in-proof). A proof-scale val at seq-256 must beat it.
- Seq-64: **no absolute bar** — no proof-scale seq-64 reference
  value exists for any config (the 163(c) proof evaluated seq-256
  only). The give-back at proof scale is read purely as the
  (c)-vs-(b) gap at seq-64, in the run's standard bands.
- Matched control reference (not a bar): plain 2-stage H-Net at
  d=128/1500 = **3.6932** (lr 5e-3, warmup 100, batch 32,
  `torch-hnet2-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json`).
  Used only by the falsification guard (see below).

## Verdict

Decisive quantities (two-seed means, per-seed gaps alongside):
(1) the (c)-vs-(b) gap at seq-256 (positive = (c) beats (b));
(2) the (c)-vs-(b) GIVE-BACK at seq-64 (positive = (c) beats (b);
194's was −0.2697, i.e. (c) lost by 0.2697); (3) the (c)−(d)
ORDER GAP at both eval lengths (positive = short→long beats
long→short; 194's was +0.3550 / +0.3745). All gaps in val ppl,
two-seed means.

- PASS: (c) seq-256 val ≤ 3.713 AND (c) beats (b) by ≥ 0.10 at
  seq-256 AND the give-back at seq-64 is ≤ 0.05. The first
  proof-scale pass since H-Net, and the paper candidate. (If (d),
  not (c), is the arm that meets all three conditions, the same
  branch fires with (d) in (c)'s place — the branch is about an
  ordering win at proof scale, and the order that wins is whatever
  the measurement says.)
- LOCATED FINDING (order holds, give-back gone): the order gap is
  ≥ 0.10 at BOTH eval lengths AND the give-back is ≤ 0.05, but
  (c) fails the 3.713 bar. The curriculum mechanism transfers to
  proof scale; the level does not reach H-Net. Record both numbers
  exactly.
- LOCATED FINDING (order holds, give-back shrunk): the order gap
  is ≥ 0.10 at BOTH eval lengths AND the give-back lands in
  0.05–0.15 (shrunk from 194's 0.2697 but not gone). The scale
  effect is real but partial; record the shrinkage exactly.
- LOCATED FINDING (order holds, give-back remains): the order gap
  is ≥ 0.10 at BOTH eval lengths AND the give-back is > 0.15. The
  give-back is structural across scale, not dose and not scale —
  the length-curriculum line closes as a win (the same reading as
  198, now at proof scale).
- LOCATED FINDING (order collapses at scale): the order gap is
  < 0.05 at BOTH eval lengths. Record whether the (c)-vs-(b)
  seq-256 gain survives: if it does (≥ 0.10), that is a schedule
  finding at proof scale (the two-phase shape, not the order);
  if it does not, the length-curriculum effect is a small-scale
  artifact.
- LOCATED FINDING (long-range, secondary — fires alongside
  whichever gap branch applies): the winning arm's bucket profile
  at seq-256 shows late-bucket concentration (buckets 3-4 CE
  improves relative to bucket 2 by ≥ 0.03 nats, the 176 signature)
  vs (b). If the gain is uniform, that is the tenth uniform profile
  in a row (188, 190, 191, 194, 195, 196, 197, 198, 199) — record
  it as such.
- KILLED: (c) and (d) both tie/lose to (b) at seq-256 (< 0.05)
  AND the order gap is < 0.05 at both eval lengths. The
  length-curriculum effect does not survive scale in any form;
  the line closes.
- INCONCLUSIVE: any decisive gap lands in the 0.05–0.10 band
  after two seeds; no third seed (156/158 precedent). A paired
  re-screen is not available at proof scale — record the two-seed
  means and the per-seed spreads, and do not force a branch.
  Pre-registered tie-break (163d lesson): if a gap lands within
  0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE
  rather than firing a located branch on a threshold-margin smaller
  than seed noise — the 163d margin was 0.0008 and the run does
  not repeat that shape.

Falsification list (proof stops, verdict deferred, not killed):
(b) lands WORSE than the plain 2-stage control 3.6932 (169(c)
must beat plain H-Net at the same scale — if it does not, the
169(c)-at-d=128 build is suspect, diagnose, do not verdict);
phase-1 and phase-2 param counts differ within (c) or (d) (all
arms must carry the same d=128 param count — the config is
identical, only the schedule differs); `--init-from`
weight-equality fails at either link (max abs diff > 0 between
the phase-1 checkpoint and the phase-2 init — 166's check); the
fine-tune router disconnects at either link (superchunks -> ~1
in a phase-2 leg — 166 deviation (c)); the leaky control passes
the gate (blind gate); a phase-2 leg diverges at the probed lr
at smoke scale (no lr re-probe; diagnose, do not re-probe
endlessly); any cross-length eval leg executes steps (the 198
lesson — eval-only means 0 steps, asserted in the summary);
the (b) LR probe is non-monotone AND the best lr is the middle
value with the other two within 0.05 of it (the probe cannot
separate the lrs — re-probe at 200 steps with a wider spread
before the headline, do not guess).

## What 194/195/196/197/198 just measured (why this is not a repeat)

- 194 measured the length curriculum at screen scale (50/50,
  two cosines) and found the order gap (+0.3550/+0.3745) with a
  0.2697 give-back — the curriculum branch failed on the give-back
  alone. 201 scales that exact shape 30x in tokens. A changed gap
  or give-back reads as a scale effect, not a new mechanism.
- 195 killed the schedule alone (two-phase schedule at one length
  buys nothing) — so a proof-scale (c)-vs-(b) gain cannot be
  re-read as a schedule artifact without contradicting 195.
- 196 measured order under one cosine (gap survives at 0.2393 /
  0.1803, partial form) — order is the mechanism, the reset
  amplifies it. 201 uses 194's two-cosine shape so the scale
  reading is not confounded with the schedule reading.
- 197 killed stacking the code phase under the length order (order
  reverses with a code phase underneath, (d) beats (c) by 0.1468 /
  0.2170) — so this proof is WikiText-only by design; no code
  phase is stacked under it.
- 198 measured the 75/25 split and found the gain retained (~95%)
  with the give-back barely moved (0.2487) and the order gap
  collapsed (+0.0130/−0.0023) — the give-back is structural at
  screen scale and order needs its full 50/50 dose. 201 uses the
  50/50 split, the only split where the order gap exists.
- 163(c) is the scale precedent in the other direction: the best
  located finding in the run bought nothing at d=128/1500
  (3.8167 vs bar 3.713). 201 is built to be able to fail the same
  way, with the same bar and the same verdict structure.

## NOT-included list

- A d=256/16k run (bar 3.3109): the follow-up IF 201 passes, not
  this proof — see Scale decision. No d=256/16k arm is owed by
  this spec.
- The single-cosine variant at proof scale: 196 already owns the
  single-cosine shape at screen scale. Only after 201 lands, if
  the gap holds.
- A 75/25 split at proof scale: 198 closed the split question —
  the give-back is structural, not dose. Only if 201 shows the
  give-back gone at 50/50 would a split re-test be worth anything.
- Stacking with the 190 code curriculum (197 killed it), a third
  length (173 lesson), more steps (173 closed longer training),
  LR-shape variations beyond the probe (optimiser-scope changes
  are CLOSED), a third seed (156/158 precedent).
- A re-measure of the (a) H-Net arm: the bar is fixed at 3.713
  and the 163(c) proof did not re-run it either.

## Implementation

- Reuse everything verified: the 166/190/194 `--init-from` chain
  (weights only, fresh moments, `--save-final` for phase-1
  checkpoints), probe (`probe_201_grad.py` modeled on
  `probe_194_grad.py` — re-run for the (c)/(d) builds at d=128,
  do not re-derive; the builds are the 169(c) build at two
  lengths, at d=128), leak gates, smokes, the 163(c) proof's
  Kaggle kernel pattern. NO new trainer flags — the curriculum is
  script-level step counts and the verified link machinery, not a
  code change.
- The proof agent verifies LOCALLY first (free, no Kaggle touched):
  probe at d=128 (weight-equality 0.0 at the link, loss continuity
  0.0, fresh moments, fine-tune loss falls in 5 steps, router
  connected at the phase-2 start — superchunks >> 1 — phase-1 and
  phase-2 param counts identical across (b)/(c)/(d)); leak gates
  at d=128 with leaky control that must FAIL (163(c) proof
  precedent: leak gate PASS 0.000e+00 at d=128, leaky FAILS 12.21);
  smokes at d=128 ((b) smoke recorded — no prior instance value
  exists at d=128 for 169(c), so record it, do NOT assert it
  against the d=64 smoke 12.9701). Only then push to Kaggle.
- Kaggle kernels (163(c) pattern): kernel dir
  `kaggle/kernel-201-proof-seed0` (slug pattern
  `charlesblob/arch-hnet201-lenord-wt2-d128-s1500-seed0`), seed 1
  in `kaggle/kernel-201-proof-seed1`; update `logs/kaggle-active.txt`
  on push and clear it on completion; 42,000s guard applies (the
  run guard, 20-min margin — a single arm at ~6150s is well inside
  it; a whole seed's three arms run as separate kernels, not one
  18,000s kernel); pull `lab/results/*.json` into `results/` as
  `proof-201-{arm}-d128-s1500-lr{lr}-seed{seed}.json` on completion
  (arm in {b-flat, c-short-long, d-long-short}).
- The ONLY new code is the proof kernel wiring: two phases in one
  kernel run with the `--init-from` link between them, the LR probe
  (200-step x 3 lrs on (b)), and the cross-length eval of each
  final checkpoint at both seq-256 and seq-64, with the eval-only
  legs invoked at 0 steps and the summary asserting steps_executed
  == 0 (198 lesson).
- Expected proof cost: LR probe ~0.8h (3 x 200-step runs, 163(c)
  precedent: probe + seed 0 ≈ 2.5h total); each arm ≈ 1500
  seq-256-equivalent steps ≈ 6150s ≈ 1.7h on a T4 (163(c) seed-0
  runtime 6150.5s — wall time is roughly proportional to chars at
  fixed d and batch, so a 3750-step curriculum arm costs about the
  same as the 1500-step flat leg). Seed 0 (probe + 3 arms) ≈ 5.9h;
  seed 1 (3 arms) ≈ 5.1h; **total ≈ 11h Kaggle GPU, $0**.
  Quota: 30h/week, refresh Dec 12. Last verified Dec 7: 25.34h
  remaining — but the 192/193 probes used Kaggle GPU Dec 8–9 and
  the Dec 9 "1.05h/30h" driver figure is ambiguous (remaining vs
  used), so **the driver MUST verify live Kaggle quota before
  pushing** (see Q-proof-201). If live remaining is under ~6h, run
  seed 0 now and seed 1 after the Dec 12 refresh; if under ~12h,
  the staging in the queue rows handles it. AWS fallback ONLY if
  Kaggle cannot run it: g5.xlarge ~$1.01/hr → ~11h ≈ $11.10 plus
  instance overhead, budget check at dispatch (spent ~$80.95 /
  remaining ~$119.05 — affordable, driver verifies, projected
  total must stay under the $200 cap).

## Proof

Q-proof-201 (seed 0: LR probe + 3 arms, Kaggle first) + Q-proof-201-seed1
(seed 1: 3 arms at the probed lr, no re-probe), staged — seed 1
dispatches when seed 0 lands, unless seed 0's falsification fails
(verdict deferred, diagnose, do not verdict). No generation step,
no AWS unless Kaggle cannot run it (budget check first). The driver
verifies live Kaggle quota before EITHER push.

Follow-up: if PASS fires, the d=256/16k confirmation (bar 3.3109,
AWS GPU, ~$10+/arm, own budget check) is the next step and 201
becomes the paper candidate; if a located finding fires, the
length-curriculum line is adjudicated at proof scale and the next
design comes from that reading (give-back-gone → the 75/25 split
re-opens; give-back-remains → the line closes as a win);
if KILLED fires, the length-curriculum effect is a small-scale
artifact and the line closes entirely.

## Sources

- 194 screen: LOCATED FINDING (order gap, curriculum branch NOT
  fired) — (c)−(d) +0.3550 / +0.3745, (c)-vs-(b) +0.7020 @ seq-256
  with 0.2697 give-back @ seq-64, buckets uniform (LESSONS.md Dec 9).
- 195 screen: KILLED, schedule dead outright (LESSONS.md Dec 9).
- 196 screen: LOCATED FINDING (order survives the single cosine),
  partial form — gap 0.2393 / 0.1803, seq-256 retains ~48% of
  194's gap (LESSONS.md Dec 9).
- 197 screen: KILLED, order reverses with a code phase underneath
  — (d) beats (c) by 0.1468 / 0.2170 (LESSONS.md Dec 9).
- 198 screen: LOCATED FINDING (gain retained, give-back remains)
  + secondary (order needs the 50/50 split) — (c)-vs-(b) +0.6661
  @ seq-256 (~95% retained), give-back 0.2487, order gap
  +0.0130/−0.0023 (LESSONS.md Dec 9).
- 163(c) GPU proof: FAILED at d=128/1500 — two-seed mean val
  3.8167 / test 3.9374 vs bar 3.713 and matched control 3.6932;
  LR probe 200-step 2e-3 → 5.8273 / 5e-3 → 5.0925 / 1e-2 →
  4.8290; seed 0 6150.5s on Tesla T4; quota 4.66h used / 25.34h
  remaining Dec 7, refresh Dec 12 (candidates/163-decoder-depth-
  encoder-8block.md, LESSONS.md Dec 7).
- Plain 2-stage H-Net d=128/1500: val 3.6932 / test ~3.81, lr
  5e-3, warmup 100, batch 32
  (results/torch-hnet2-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json).
- H-Net best: d=256/16k val 3.3109 / test 3.3992 (AWS, ~$10.24,
  Dec 1).
- 172-paired: INCONCLUSIVE (grey zone); paired anchor-band lesson
  (LESSONS.md Dec 8).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).
- 198 repair: eval-only legs must assert steps_executed == 0 —
  the buggy (d)-phase2-seq256 mean 4.4163 was 600 extra training
  steps and must NEVER be cited (candidates/198-length-split-75-25.md).

## Verdict (filled by the driver after the proof)

## Result
