# Candidate G211 — Tapered width allocation across hierarchy stages

> Ported by Cosmo, Dec 9, 2026, from the Gemini agent's design #211
> (Google Drive, "Cosmo-Gemini Comms", candidate-211-tapered-width-hierarchy).
> Local number G211; the agent's number is 211. The driver's own candidate
> 201 is the char-LM attachment for 200, so agent numbers are G-prefixed
> locally to avoid collision. No screen launched, no AWS touched.

## Name

Tapered width allocation across hierarchy stages: wide-early /
narrow-late at matched params — does the fine encoder want the width
the decoder doesn't need?

## Core mechanism (in plain words)

Instead of giving every stage of the hierarchical network the same
hidden width (d = 64), reallocate the fixed parameter budget with a
wide-early, narrow-late taper: the fine byte encoder goes wider
(d_enc = 88), the coarse backbone stays balanced (d_coarse = 64),
and the deep decoder goes narrower (d_dec = 48). Inspired by Tapered
Language Models (arXiv:2606.23670): early layers need higher
representational rank to disentangle raw byte patterns before
chunking, whereas late decoding can operate in a tighter subspace.
Total params stay matched within ±3% of 169(c) — this reallocates
capacity, it does not add any.

## Why this, why now

- No screen has ever varied width *across stages*. 161 tested depth
  vs uniform width at matched params and found depth beats width
  (width alone buys ~0.034 at seq-256); 162 tested state-expansion
  width (32→64) and found expansion is a floor, not a lever. Both
  varied width uniformly. The taper claim is a different axis: the
  *allocation profile* across the hierarchy, not the total width.
- 138 closed the capacity-addition axis (MoE: extra capacity at
  fixed compute buys nothing at screen scale; "do not re-propose
  capacity/width mechanisms (more experts, wider feedforward, more
  heads)"). G211 does not add capacity — params are matched — so it
  is not a re-test of 138. If the taper wins, the lesson is that
  *where* the width sits matters even when *how much* width there is
  does not.
- The counter-evidence is named first, because it is strong. 161's
  "depth beats width" and 162's "expansion is a floor" both say width
  is a weak lever at this scale, and the composition lesson (135/150)
  says combinations of good things tie-or-barely-beat. The honest
  prior is that the taper ties (b) and the width-allocation question
  closes with the width question generally. The screen is designed to
  fail cleanly: the Δ(T) retention check (secondary) separates a real
  structural win from a transient training-speed effect, which is the
  failure shape a taper would most plausibly take.
- External grounding: Tapered Language Models (arXiv:2606.23670),
  cited by the agent and independently verified as a real paper in
  the agent's lit sweep A (screen-worthiness: taper as a structural
  capacity allocation, not yet tested in our run).

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params for (b) — the impl agent
verifies it, does not re-derive it).

Stage widths (arm (c) only; (a)/(b) keep uniform d = 64):

- Fine encoder (pass-1): d_enc = 88.
- Boundary projection (d_enc → d_coarse): learned linear map
  W_up ∈ R^{88×64} + RMSNorm.
- Coarse backbone (pass-2): d_coarse = 64 (the exact coarse state
  capacity is preserved).
- Unpooling / decoder projection (d_coarse → d_dec): learned linear
  map W_down ∈ R^{64×48} + RMSNorm.
- Deep decoder: d_dec = 48, followed by a learned projection
  W_out ∈ R^{48×64} into the tied d = 64 byte embedding/unembedding
  matrix (or directly d_dec = 48 tied embeddings if that matches
  ~1.18M total params — the impl agent picks whichever hits the
  ±3% budget and records it).

Parameter & compute budget: total params matched within ±3% of
169(c). FLOPs shift from decoder to fine encoder; step cost must stay
within ~1.0×–1.15× of 169(c) and inside the 3.0× operational bound
vs (a) (see Falsification).

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg.

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) 169(c) + tapered widths (d_enc = 88, d_coarse = 64, d_dec = 48,
projections as above). Trains at seq-64 (800 steps) and seq-256
(200 steps) as separate legs, evaluated at its own length.

The (b) arm is the ablation for this candidate: the taper is the
whole claim, so uniform-width (b) at matched params is the control
the taper must beat. There is no separate off-ablation leg — the
mechanism has no gate to switch off.

Diagnostic legs (not verdict arms): the Δ(T) retention check — (b)
and (c) each run one extra seq-64 leg at 1600 steps (2× the screen
length), both seeds, to measure whether the (c)-vs-(b) gap persists
when training doubles. These legs are diagnostic only: they inform
the KILLED branch (transient-speed shape) and the LOCATED branch
(structural shape), they do not change the bars.

File count: 5 smokes + 12 training legs + 4 diagnostic extension
legs = 21 result files.

## Bars (protocol v2, computed per screen)

- Seq-64 bar: re-measured (a) seq-64 mean - 0.5. Expected 5.7737
  (from (a) 6.2737).
- Seq-256 bar: re-measured (a) seq-256 mean - 0.5. Expected 6.4980
  (from (a) 6.9980).
- The 6.46 figure in older specs is stale (172 lesson: it came from an
  older (a) mean of 6.96); the script computes 6.4980 from the
  re-measured (a). Do not quote 6.46 as the bar.

## Verdict

Decisive quantities (two-seed means, per-seed gaps alongside): (1)
the (c)-vs-(b) gap at seq-256 (positive = (c) beats (b)); (2) the
(c)-vs-(b) gap at seq-64 (positive = (c) beats (b); a loss is a
give-back); (3) Δ(T) retention: the (c)-vs-(b) gap at 1600 steps
divided by the gap at 800 steps, seq-64. The cross-screen
comparisons read ONLY if (a)/(b) reproduce within ±0.10 (the anchor
guard).

Porting note: the agent's spec states the win as "improves on
uniform 169(c)" with no margin. The run's standard bands apply
(0.05–0.10 = inconclusive, < 0.05 = tie), because a sub-0.05 gap at
screen scale is inside seed noise (189 precedent: seed spread
0.110). Nothing else in the agent's criteria was changed.

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both
  bars (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof
  (Kaggle first, Dec 7 rule — AWS only if Kaggle cannot run it;
  d=128, 1500 steps, bar beat H-Net 3.713). Honest expectation: low
  (161/162 width lessons + composition lesson).
- LOCATED FINDING (width allocation): (c) beats (b) by >= 0.10 at
  seq-256 AND the give-back at seq-64 is <= 0.05 AND Δ(T) retention
  is >= 0.40 at the 1600-step extension (the gap mostly persists —
  a structural win, not a speed effect). The allocation profile is a
  real lever at matched params. Note whether it also passes the
  seq-256 bar.
- KILLED (width allocation is not the lever): (c) is worse than (b)
  on either screen (the agent's Kill Criterion 1 — narrowing the
  decoder bottlenecks final byte prediction more than widening the
  fine encoder helps), OR Δ(T) retention is < 0.40 (the agent's Kill
  Criterion 2, > 60% shrink — a transient training-speed effect,
  not a structural win). Either way the width question closes for
  allocation as well as for uniform width.
- INCONCLUSIVE: a decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if a gap lands
  within 0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE
  rather than firing a located branch on a threshold-margin smaller
  than seed noise.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; (c) param
count outside (b) ±3% (the agent's matched budget — stricter than
the 199 +10% branch cap, and it is the budget this screen is
testing); step cost > 3.0x the (a) smoke (operational bound — the
163/183 lesson: if the instance re-measure contradicts the bound by
> 10%, re-base the bound from the instance measurement, do not kill
on the estimate); the (b)-(a) yardstick lands wildly outside the v2
screens' measured range (-0.3314 / -0.6501, ±0.15 band — a measurement
the screen cannot explain, record and defer, do not verdict on a
broken yardstick); the chunk statistics move wildly (mean chunk length
changes by > 1.0 vs (b) at either screen — the taper never feeds the
router, so a move that big is a wiring bug, not a mechanism); the
leak gate passes but the leaky control passes too (blind gate).

## What 161 / 162 / 138 just measured (why this is not a repeat)

- 161 measured depth vs uniform width at matched params and found
  depth beats width (width alone +0.034 at seq-256). G211 does not
  re-test uniform width: the taper varies width *across stages* at
  fixed total params, which no screen has varied.
- 162 measured state-expansion width (32→64) and found expansion is
  a floor, not a lever. G211 does not widen the state: the coarse
  state stays d = 64 exactly; width moves between stages instead.
- 138 measured capacity addition (MoE, more experts at fixed
  compute) and closed the capacity-addition axis. G211 adds no
  capacity: params are matched within ±3%, so a win cannot be a
  capacity win — it can only be an allocation win.

## Implementation notes for the impl agent

- New flags for per-stage widths (impl agent names them): d_enc,
  d_coarse, d_dec, with the W_up / W_down projections + RMSNorm.
  The (b) arm must reproduce 169(c) bit-identically at smoke scale
  with the flags at uniform 64 (the flags must be a no-op at
  uniform width).
- Grad probe modeled on probe_199_grad.py: projections move in 5
  steps, taper preserved, uniform-width ablation reproduces (b).
- Leak gates incl. a leaky control that must FAIL (160 lesson).
- Smoke: (b) exact per the 199 precedent (ctrl 14.2867 / H-Net
  13.9129 / (b) 12.9701 local); (c) smoke recorded.
- Write run-G211-screen.sh modeled on run-199-screen.sh (21 files:
  5 smokes + 12 training legs + 4 diagnostic extension legs at 1600
  steps seq-64 for (b)/(c), 2 seeds), keep summary None-guards (190
  lesson), test_eval_loss never test_perplexity (186 lesson), fatal
  smoke asserts (188 lesson). Local verification only, no AWS
  touched, no screen launched.

## Verdict (filled by the driver after the screen)

## Result
