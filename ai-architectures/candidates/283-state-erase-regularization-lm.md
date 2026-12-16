# Candidate 283 — State-erase regularization (novel on 263)

> Design Dec 16, 2026 after 263 rescue PASS. Queued NOT
> launched, behind 281/282. Quota low until Dec 19 refresh.
> Directly targets rung4 failure: val 3.2510@8k -> 3.5970@16k,
> train/val gap 0.484, WD0.1 only damped rise (+0.072).

## Hypothesis
Train-only random state erase: at chunk boundaries, with
p=0.1 per head, S <- 0 (or S <- 0.5S, fixed pre-leg).
Model cannot rely on memorized state contents, forcing
generalizable keys/values. At 8000-step scaled shape it
should match/beat rescue Arm A 3.2489 and, decisive test,
flatten the 8k->12k rise vs plain.

## Why novel / not closed
Not input corruption (261 dead: destroys signal), not noise
(259 dead), not WD (Arm B tie). Erasing internal memory
state during training is the targeted lever for a
memorizing matrix state.

## Arms / gates
- Cheap first form: d255 3000 steps, (b) erase delta,
  (c) DECISIVE plain 263, (d) erase-at-eval-only control
  (must hurt; if it helps, effect is not regularization).
- PASS (c)-(b) >0.05 AND (d) worse than (b) by >0.02.
  Only then scaled 8000/12000 leg vs Arm A curve.
- Chunk16, lr probes, timing guard, leak gates (erase mask
  train-only, eval deterministic asserted).
- Est ~2.3h Kaggle post-refresh for d255 form.
