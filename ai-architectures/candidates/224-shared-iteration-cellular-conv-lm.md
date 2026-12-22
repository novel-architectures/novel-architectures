# Candidate 224 — Weight-shared iterated local-rule conv LM

> Design batch 224–225, Dec 14, 2026, during 218 screen.
> Design only — nothing launched, 204 seed 1 undisturbed,
> 219/220/221/222/223 queued ahead of this.
> Evidence: 218 tests depth-vs-width in the bounded-gated
> line; every deep stack so far pays full params per layer.
> 224 asks the orthogonal depth question: is iterated
> application of ONE learned local rule (cellular-automaton
> style) enough, with saved params spent on width?

## Hypothesis (one line)

A single bounded-gated k2 conv block iterated 12 times
(weight-shared, per-iteration scalar step size) at wider
d beats an unshared 12-layer stack at matched params by
>0.2 at seq256, because the useful computation is a
repeated local refinement rule, not 12 different rules.

## Why this is different

- Not 144 looped transformer: no attention, no shared
  memory cache; local conv rule only, RF grows by
  iteration (lag 12), params counted once.
- Not 218: sharing is the variable; 218's unshared deep
  shape is the family (c) controls against.
- Not ACT/early-exit (137): iteration count fixed, no
  halting unit.

## Architecture sketch

d~192-224 screen (params near (e) 875,120 counting the
shared block once + wider emb/head, exact asserted at
impl): pre-LN bounded-gated k2 dil1 block (214 block),
iterated 12x with learned per-iteration step alpha_i
(init 1/12-ish recorded at impl) residual update
h += alpha_i * block(h); tied head, no pos emb. Screen
lr 5e-3, warmup 10, batch 8. Proof d=256 seq-256
batch 32 1500 steps (iteration count re-recorded).

## Ablation that proves the mechanism

- (a) plain flat control (490,176; reference only).
- (b) shared-iteration primary, 12 iterations.
- (c) unshared decisive: 12 distinct blocks, width cut
  to matched total params. DECISIVE (c)-(b) > 0.2
  seq-256 — if unshared ties/wins, sharing bought
  nothing and iterated-rule depth is closed.
- (d) 4-iteration shared, width raised to matched
  params (iteration-count control); gap > 0.05 expected
  if iteration depth, not width, is the mechanism.
- (e) standing H-Net control in-screen — bars mean(e)-0.5.
Diagnostics: per-iteration update RMS + alpha_i, gate
mean/saturation per iteration (same block, evolving
input), buckets, clip fraction. Update RMS -> 0 early =
fixed-point collapse, recorded as mechanism failure.

## Screen / proof protocol

Protocol v2, 23 files as standing. PASS = (b) <= both bars
AND (c)-(b) > 0.2 seq-256; near-miss (gap>0.2, worst miss
<=0.15) proof-eligible; gap>0.2 miss>0.15 LOCATED; gap
<=0.2 KILLED. Leak gate: causal padding asserted,
future-swap diff 0.0 b/c/d both seq, future-tap leaky
must FAIL. Grad probe: shared-block grad nonzero (sum
over iterations), alpha grad nonzero, RF lag12 nonzero /
lag13 exactly 0 for (b). Proof only on PASS/near-miss,
lr probe first, no GPU while 204 owns Thomas Kaggle.

## Pre-train stability review (Dec 11 rule)

No state; iterated bounded updates can contract to a
fixed point or saturate gates by iteration 12 — log
update RMS + gate saturation per iteration, first-batch
assert finite; alpha init small, pre-LN + residual +
clip 1.0, fail-fast. Proof/16k lr probes as standing
(probe past 2000 on exact schedule before any 16k;
iteration count at proof width recorded before launch).

## Kill criteria (pre-registered)

- (c)-(b) <= 0.2 seq-256 -> KILLED, weight-shared
  iteration adds nothing over unshared depth.
- Gap > 0.2, worst miss > 0.15 -> LOCATED FINDING, no proof.
- Leak gate failure unfixable -> stop, no numbers.

## Result (fill in only after running it)
