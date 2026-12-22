# Candidate 313 — Multi-rate hierarchical delta trunk

Dec 19, 2026. Queued behind 312 (delta+MLP allocation). 307/285/288
parked. Scrap Q25 S-358 killed, CCQ conditional reserve — not folded.

## Novelty, honest up front
Hierarchical/downsampled sequence processing is published (H-Net, the
run's own reference at 3.3109 d256/16k; U-Net-style LM trunks). Ours:
the matched-budget test of whether a pure DeltaNet trunk wants its
upper layers running at a lower token rate, after 311 showed exact
local attention (window64) buys nothing and 282 showed per-head
timescale partitioning (alpha) buys nothing. Rate allocation by
architecture (fewer, wider-context upper steps) is a different axis
from decay-rate allocation inside the state.

## Mechanism / hypothesis
Lower 3 delta blocks run per-token at d255. Their output is causally
pooled in groups of 4 (mean of positions 4j..4j+3, available only to
positions >= 4j+3 — strict causality via delayed broadcast), upper 3
delta blocks run on the length-64 pooled sequence, and their output is
broadcast back (position t receives pooled-block output for group
floor((t-3)/4), zero before) through a learned gate, residual-added.
Hypothesis: seq256 char LM has two jobs — local spelling (per-token)
and word/phrase context (slow) — and forcing all 6 layers to run
per-token wastes half the depth re-deriving slow features at full rate
while the state decay (alpha learned 0.5-0.8, short memory) fights
long-range carry. A slow upper trunk gets effective horizon x4 per
state step. If 311's tie means local exactness is saturated, the
missing lever may be slow-path depth, not local recall.

## Arms (seq256 batch32, 3000 steps, 2 seeds/arm; param-matched ±0.2%)
- (a) plain d255 6-block FLA vs 3.5083 decisive.
- (b) hier4: 3 per-token + 3 pooled-rate (stride 4) delta blocks,
  delayed-broadcast gate zero-init (identity at init = 3-block trunk +
  dead upper path; gate must earn its way in — engagement diagnostic:
  gate mean must move >0.05 or mechanism declared dead).
- (c) hier4-shuffled: identical compute/params, pooling groups formed
  from a fixed random permutation of positions within each 32-block
  (causality preserved by same delay rule; locality destroyed).
  Isolates hierarchical locality from extra-path capacity.
- (d) hier2 diagnostic (stride 2) if timing allows; not in PASS band.
State declared: upper state steps at 1/4 rate, same floats/head/layer;
total state floats = plain. FLOPs lower for upper blocks (declared;
win at less compute is stronger, loss is still a kill at this bar).

## PASS pre-registered
hier4 val <= 3.4583 (>0.05 over plain) AND >0.02 over hier4-shuffled.
KILL otherwise, including gate-dead tie. 2 seeds/arm = close-call rule.
No stride sweep/rescue on kill.

## Gates / stability (before any launch)
VERIFY_ONLY: leak future-swap 0.0 all arms + leaky hier (no delay,
group includes future positions) must FAIL — the delay rule is the
make-or-break gate, tested by perturbation at group boundaries;
equiv pooled-scan vs naive loop <1e-5; init identical (b)/(c);
params asserted; grad probe (gate/upper grads >0 after gate opens —
probe with gate forced 0.1 to prove path, then reset); RF lag7/100>0;
timing guard projected <=14400s / $2.5. lr probes {1.25,2.5,5}e-3 on
exact schedule; grad clip 1.0; non-finite skip + >2% fail-fast;
cross-arm divergence fallback, stubs count in expected JSON.

## Verdict
(pending — queued)
