# Candidate 203 — 163(c) vs 169(c) at d=256: does the HGRN2 second pass scale?

> Designed and dispatched Dec 11, 2026 (~06:05 EST) at Thomas's
> direct go-ahead ("Go for it"), immediately after candidate 202's
> PASS and ahead of the ~06:12 driver tick. Claimed in QUEUE.md and
> STATE.md before dispatch so the driver does not duplicate it.
> SMALL batch, deliberately (Thomas, Dec 3): one well thought out
> experiment beats a million random tests.

## Why this, why now

Candidate 202 passed: 163(c) at d=128/1500, lr 5e-3, two-seed mean
val **3.5817** vs bar 3.713 and anchor 3.6932; LR gain vs the Dec 7
1e-2 proof **+0.2350**. The Dec 7 failure was the learning rate.

But 202 does not prove 163(c) is the better config. The 169(c) flat
arm from 201, same d=128/1500/lr 5e-3 token budget, two-seed mean
val **3.5742** — still 0.0075 better than 163(c). That gap is inside
seed noise, so at d=128 the two configs are effectively tied, with
169(c) nominally ahead and using fewer params (3,346,640 vs
3,773,008).

Terminology, stated plainly so the verdict cannot be misread: both
configs share the 8-block HGRN2 encoder and the deep (unshared
second-pass) decoder. They differ in the encoder's second-pass
mixer — HGRN2 in 163(c), vector mLSTM in 169(c) — and therefore in
parameter count. This is not "depth vs no depth"; it is which
second-pass mixer wins when the model gets wider, extra params
included. If 163(c) cannot beat 169(c) at d=256, its extra ~13%
params buy nothing at scale and 169(c) is the config to carry into
any d=256/16k confirmation. If 163(c) wins clearly at d=256, the
HGRN2 second pass is a scaling advantage and it becomes the
confirmation candidate.

## Design

Head-to-head, matched everything except the second-pass mixer:

- Arm A: 163(c) flags — `--stages 2 --hnet-hgrn2-enc-only
  --hnet-hgrn2-bounds --hnet-hgrn2-enc-loop
  --hnet-hgrn2-enc-loop-unshared --hnet-dec-loop-unshared`
  (enc-loop-stack default "both").
- Arm B: 169(c) flags — arm A plus `--hnet-hgrn2-enc-loop-stack enc1
  --hnet-enc1-vector-mlstm --hnet-enc1-vector-mlstm-scope pass2`.
- Both: d=256, seq-256, batch 32, 1500 steps (12,288,000 chars/arm,
  the proof token budget), WikiText only, warmup 100, one cosine
  T_max 1500, lr pinned 5e-3, TF32 off.
- Each final checkpoint also evaluated at seq-64, eval-only,
  0 steps, init-from link asserted (198 lesson). Seq-64 is
  reported, not verdict-bearing.
- Two seeds, staged. Seed 0 arm A (163c, the slower arm) dispatches
  first on expiring quota; seed 0 arm B and both seed-1 arms follow
  after the Dec 12 00:00 UTC quota refresh. No verdict on seed 0.

Why d=256/1500 and not d=256/16k: 16k is ~17h/arm, past the
42,000s Kaggle guard and any Kaggle session; two arms x two seeds
would be an AWS spend decision, not a Kaggle dispatch. d=256/1500
keeps the verified proof token budget, doubles width (the axis
where H-Net's best number lives), and fits Kaggle staged. It is a
scaling-direction test, not the final confirmation: a clear win
here earns the d=256/16k run; a tie/loss here saves that spend.

Why lr pinned 5e-3, no probe: the 200-step probe picked the too-hot
1e-2 twice and cost 0.19–0.24 val ppl (201/202). 5e-3 is the anchor
lr at d=128 for both configs and the lr of the d=256 H-Net runs.
Matched lr is part of the question; a per-arm probe would confound
mixer with lr and re-introduce the known probe bias. The in-kernel
100-step smoke at 5e-3 is the divergence/router sanity check.

## Quota sizing (verified live at dispatch)

Live quota Dec 11 ~06:05 EST: GPU 23.58h used / **6.42h remaining**,
refresh Dec 12 00:00 UTC (Dec 11 19:00 EST). A d=128 arm took
~6150s headline (~1.94h quota incl. smoke/eval). d=256 step time is
unmeasured on a T4; the kernel therefore measures it in the
100-step smoke and asserts, before the headline, that projected
total (smoke + 1500 headline + eval allowance + 20-min margin)
fits inside 6.42h remaining. If it does not fit, the kernel aborts
before the headline and the arm waits for the refresh — it must not
start a headline it cannot finish inside quota. Arm B and seed 1
are staged after refresh (30h), where the full remaining test
(~3 arms) fits comfortably.

## Verdict (pre-registered, two-seed means, val ppl seq-256)

Decisive gap G = mean(169c) − mean(163c). Positive = 163(c) better.
Standard 0.05/0.10 bands.

- PASS (163c scales): G ≥ +0.10, per-seed gaps same sign. The
  HGRN2 second pass earns its params at d=256; 163(c) becomes the
  d=256/16k confirmation candidate.
- LOCATED FINDING (169c scales better): G ≤ −0.10, per-seed same
  sign. The vector second pass wins at width with fewer params;
  169(c) is the confirmation candidate and the HGRN2-second-pass
  line closes at scale.
- KILLED (no scaling advantage): |G| < 0.05. Tie at d=256 as at
  d=128; carry the cheaper 169(c) forward. No third seed.
- INCONCLUSIVE: 0.05 ≤ |G| < 0.10 after two seeds, or per-seed
  gaps disagree in sign. No third seed (156/158 precedent);
  default carry-forward is 169(c) on params unless a later
  decision says otherwise.
- Tie-break guard (163d lesson): if |G| lands within 0.02 of the
  0.10 threshold, read INCONCLUSIVE rather than firing PASS/LOCATED
  on a margin smaller than seed noise.

Secondary, reported only: seq-64 eval-only gap; bucket profiles;
absolute vals vs H-Net d=256/16k 3.3109 (not a bar — token budget
differs 10x).

## Falsification (stop, defer verdict, diagnose)

- Param counts at d=256 differ from the locally verified build
  counts recorded in the dispatch log (stale dataset / wrong flags).
- Leak gate fails at d=256 for either arm's exact flags, or a leaky
  control passes (blind gate).
- Any eval-only leg executes steps (steps_executed != 0) or its
  init-from step/sha256 link mismatches.
- A leg diverges at 5e-3, router disconnects (mean_super_chunks
  ≤ 1.5), or smoke asserts fail.
- Arm A smoke projection exceeds remaining quota: abort before
  headline, stage after refresh. This is a sizing outcome, not a
  result.

## NOT included

- d=256/16k (follow-up only on a clear win; AWS budget decision).
- LR probe (see above), third seed, param-matched widened 169(c)
  arm (the params difference is part of the config choice being
  tested; a param-matched arm is a follow-up only if G lands in
  the inconclusive band and someone wants attribution).
- Longer training at d=128 (173 closed longer-training; width is
  the open axis).

## Dispatch record

(Filled by dispatch agent: local verification, kernel slugs, quota,
watcher, ETA.)
