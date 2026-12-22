# Candidate 09 — Bounded Surprise Gating

## Name
Bounded Surprise Gating

## Core mechanism (in plain words)
The Titans idea done properly. Phase 1's SurpriseDelta wrote to
its state in proportion to the model's own surprise (prediction
error on the current token), but the surprise signal was a raw
squared error with no bound, so the write gate saturated and the
state blew up (NaN at two learning rates). Here the surprise is
normalised against the batch mean and clamped to [0, 3] before
the sigmoid, so beta can never saturate from one huge error:
beta = sigmoid(w * clip(surprise / mean_surprise, 0, 3) + b),
w init 1.0, b init -2.0 (beta ~0.12 at average surprise).
Surprising tokens still get written harder than filler — but
never hard enough to blow the state up.

## Why it could beat a transformer
- It is the only candidate that allocates memory by content
  importance rather than by position or by a learned gate that
  never sees the prediction error. On filler-heavy sequences
  (long stretches of predictable tokens between the thing to
  remember and the recall cue), it should keep the state clean
  while plain DeltaNet washes it out.
- Titans (Google, Dec 2024) is the public evidence this family
  of ideas can work at scale.

## What it would fail at
- If the predictor that measures surprise is itself bad, the
  surprise signal is noise and the gate is random — then it is
  just DeltaNet with extra parameters.
- If normalising by the batch mean destroys the signal (a batch
  where everything is surprising looks the same as a batch where
  nothing is), the gate cannot distinguish.

## What would falsify it (a test that could kill it)
- If it still diverges (NaN) at lr 5e-4, bounded or not, the
  surprise mechanism itself is unstable. Kill it.
- Copy with a long filler delay: if it does no better than plain
  DeltaNet (47.5%), the surprise gate buys nothing. Kill it.
- MQAR: if it does not beat DeltaNet's 12.0%, it is DeltaNet with
  extra moving parts. Kill it.

## Prototype plan
- prototypes/torch_lab/models.py: BoundedSurpriseDeltaLayer —
  same delta rule, bounded relative-surprise write gate.
- Tasks: MQAR (2000 steps, lr 5e-4), copy (1500, lr 5e-4),
  char-LM (1500, lr 5e-4), switch probe (2000, lr 5e-4).
  Running in matrix5.

## Result (fill in only after running it)

Run Nov 15, 2026 (matrix5 + matrix6, d=64, lr 5e-4):

| Task | Result | Baseline it was judged against |
|------|--------|-------------------------------|
| MQAR 2000 | **11.6%** (loss 3.50, 549s) | DeltaNet 12.0% |
| Copy 1500 | **NaN — DIVERGED** (acc 6.7%, 1012s) | DeltaNet 47.5% |
| Char-LM 1500 | **NaN — DIVERGED** (acc 4.0%, 2017s) | DeltaNet 7.35, transformer 9.96 |
| Switch 2000 | **6.2%** (loss 3.84, 535s) | transformer 48.6% |
| MQAR 6000 (matrix6) | **12.5%** (loss 3.29, 1564s) | transformer 58.2% at 6000 |

**Verdict: KILLED — decisively, by its own first falsifier.**
"If it still diverges (NaN) at lr 5e-4, bounded or not, the
surprise mechanism itself is unstable. Kill it." It diverged on
copy and on char-LM at lr 5e-4, exactly like the unbounded
version in phase 1. The bound did not fix anything: the only
task where it stayed stable, MQAR, it scored 11.6%, *below*
plain DeltaNet's 12.0%, so on its second falsifier it is also
just DeltaNet with extra moving parts. Switch 6.2% is the worst
of all six models probed. The surprise signal, bounded or not,
is not a usable write gate in this implementation — the Titans
idea stays unproven here, and this line of work is done at toy
scale. (Note: MQAR was the one stable task, so the 6000-step
check ran clean at 12.5% — still below DeltaNet's 2000-step
number, so longer training does not save it either.)
