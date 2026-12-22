# Candidate 282 — Two-timescale delta heads (novel on 263)

> Design Dec 16, 2026 after 263 rescue PASS. Queued NOT
> launched, behind 281. Quota low until Dec 19 refresh.

## Hypothesis
Alpha learned short (0.51-0.81) in every 263 leg — model
refuses long memory, yet gap grows with horizon. Force
diversity: half the heads alpha clamped slow (init 0.98,
learnable in [0.9,0.999]), half fast ([0.3,0.9]). Slow heads
carry document context, fast heads carry local syntax.
Beats plain 263 by >0.05 at matched 3000 steps d255.

## Why novel / not closed
263/280 vary head count/size, not timescale assignment.
Alpha-range partition per head is our addition; 280 geometry
stays queued separately and must not be combined in this leg
(one variable).

## Arms / gates
- (b) two-timescale delta; (c) DECISIVE plain 263;
  (d) shuffled-timescale control: same alpha ranges assigned
  per-channel randomly within heads (partition must matter).
- Same geometry/params as 263 (H4 dk32 dv64 at d255),
  chunk16, lr probes 600 exact schedule, timing guard,
  leak/equiv/grad gates.
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Report alpha per
  head (slow heads collapsing to bound = mechanism failure).
- Est ~2.3h Kaggle post-refresh, seeds split across accounts.
