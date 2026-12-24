# UNIT / QUEUE CORRECTION Dec 24, 2026 — 397 FIRST behind 394, PRIMARY RULE CHANGED

All numbers are **perplexity (ppl)**: champion tail64 3.0272 ppl
= 1.1076 nats/char; raw final iterate mean 2.9991 ppl; verified
tail-average tax **+0.0281 ppl at 24k** (+0.0379/+0.0340 at
6k/12k, both seeds, test agrees; `verify-claims.md`). Bands:
PROMOTE gap0 > +0.01 ppl, PASS mean gap > +0.0235 ppl
(=0.0078 nats) AND abs <= 3.0507 ppl, KILL gap0 < -0.01 ppl.

**Primary rule superseded:** the spec below crowns cooldown-only
averaging with raw as diagnostic. That is reversed. **One primary
rule, locked before the leg: ship raw final iterate** (the directly
measured claim). Cooldown-only average (92.5/95/97.5/100% snaps) is
a pre-registered secondary diagnostic, non-crowning; if it beats
raw it becomes a later leg's primary on fresh seeds, never a
retro-win here. No EMA bundled. **Fair test: fresh seeds 2 and 3**
(seed 2 PROMOTE gate, seed 3 on promote), paired same-trajectory
raw-vs-7-snap-tail, identical init/batches/teacher/bytes; crown
only if treatment mean < 3.0272 ppl. Re-running seeds 0/1 proves
nothing. Piggyback falsifier on 392 first if rule lock + runner
edit land hash-verified before 392 starts (gap readout only, no
crown from 392, horizon confound). Predicted gap +0.028 ppl
(0.020..0.035), P(PASS) 60-65%, EV ~0.017 ppl. Queue: 397 first
behind 394, then 396 > 398 > 399, 395 diagnostic only.

---
# 397 ANNEAL-AVG GHOST (cooldown-only checkpoint averaging; the measured ~+0.03 tail tax)
DESIGNED Dec 24, 2026, holy-swarm wave-2 synthesis, queue behind 396.
Spec only: NOT launched, runner NOT built, STATE/QUEUE untouched.
Source: data-recipe.md rank 1; external-scouting.md #7 (EMA/LAWA).
Champion xxlongghost384 tail64 3.0272 (24000 steps, cap
3,442,470B). Bands stay on tail64-style val64 of shipped
weights; this is a recipe candidate, disclosed as such, not
architecture, and NOT a licence to re-metric the champion.

## Plain verdict / prediction
Near-free money already measured in our own summaries. Current
7-snap tail rule (snaps at 80/83/87/90/93/97/100% of schedule,
4 of 7 at peak LR before cooldown) vs raw final iterate:
373 raw 3.1271 vs tail 3.1650 (tax +0.038), 379 raw 3.0501 vs
tail 3.0840 (+0.034), 385 raw 2.9991 vs tail 3.0272 (+0.028;
raw test also better, 3.0758 vs 3.1093, not a val artifact).
Averaging peak-LR iterates with annealed ones is leaving ~0.03
on the table. Predicted gap +0.025 (range +0.015..+0.040),
P(PASS) ~65%, EV 0.0163. Zero bytes, stacks with everything
(392/393/394/396). Novelty honest: LAWA/EMA/SWA averaging is
published; ours is the cooldown-only rule measured against the
house tail rule on identical trajectories.

## Mechanism
Identical champion training; shipped weights = average of
checkpoints taken ONLY inside cooldown (snaps at 92/95/98/100%
of schedule), pre-registered as the single rule. No EMA
variant, no snap shopping, no raw-iterate shipping (raw is a
diagnostic readout only). Control = current 7-snap tail rule
on the SAME trajectory, paired eval. The only change is which
weights ship.

## Cheap falsification FIRST
Piggyback: add cooldown snaps to any queued 24k/48k leg (392
ideal; snaps free, evals minutes) and eval both rules paired.
That piggyback is falsification only, never the crown verdict
(abs reference differs at 48k). Standalone falsifier if no
piggyback window: one 6k trajectory, both rules paired (tax
there was +0.038, largest signal, ~25 min). If cooldown-avg
does not beat tail-avg by >+0.01 paired, kill before 24k.

## Arms (24000 steps, horizon-matched, per seed)
- Teacher teach512 exact recipe, 3000 steps in-leg, shared,
  discarded.
- One student trajectory per seed: xxlongghost384 exact 385
  recipe (WSD warmup800, lr1.25e-3, KD 0.5CE + 0.5*T^2*KL T=2),
  snaps saved at 80/83/87/90/92/93/95/97/98/100%.
- Control readout: 7-snap tail average (80/83/87/90/93/97/100).
- Treatment readout: cooldown average (92/95/98/100).
- Diagnostics: raw final iterate; peak-LR snap average
  (80/83/87/90) as the selection control (below).
Paired by construction: same init, batches, trajectory; gap is
pure averaging-rule effect, noise largely cancels.

## Byte ledger
Exact champion: d384, 10blk, params 12,486,000, state 122,880
floats, stored <= 3,442,470B cap with 379/385 entropy
disclosure (actual coded measured both readouts, coder
roundtrip exact, packed/materialized match 0.005). Averaging
is export-time; stored bytes identical in kind, measured per
readout (ternary requantization of the average must be the
house export path, identity-checked: averaging identical
snaps reproduces that snap within 0.001).

## Bands (pre-registered, do not move)
- PROMOTE seed0 paired gap0 (tail - cooldown-avg, val64)
  > +0.01 + gates -> seed1 immediately same leg.
- PASS two-seed mean paired gap > +0.0235 AND treatment abs
  <= 3.0507 AND gates both seeds. Crown only abs < 3.0272.
- KILL seed0 paired gap0 < -0.01, or falsifier paired gap
  <= +0.01 at 6k/piggyback (axis closed, no 24k spend).
- Mean +0.01..+0.0235 = killed-by-band: rule may still be
  adopted as recipe hygiene by driver decision, but it is not
  a PASS and spawns no stack candidate under this number.
- No rescue: no snap-set, EMA-decay, or weighted-average
  variants under this number after a kill.

## Engagement gate
LR at each snap logged (cooldown snaps must be inside the
decay, peak snaps at peak); pairwise weight distance between
snaps reported (diversity inside one basin is the mechanism);
requantization flip fraction of the average vs raw reported.

## Anti-re-pitch gate (5 lines, mandatory)
1. Ancestor: 260 EMA/tail-average small real gain (sub-band);
   358 soup v2 cross-model averaging fair kill -2.15; 334
   breeding stillborn.
2. Difference: within-trajectory, cooldown-only averaging vs
   cross-basin soup (358, dead) and vs the current peak-
   contaminated tail rule (260's rule, measured tax +0.028..
   +0.038); sign flips because checkpoint distance collapses
   in cooldown by design.
3. Engagement: snap LRs, snap distances, flip fraction above.
4. Shuffled/identity: identity average (same snap x4) within
   0.001; selection control = peak-LR snap average must
   underperform cooldown average, else "when you average"
   claim is dead even if averaging helps.
5. EV: +0.025 x 65% = 0.0163, family base rate recipe
   micro-tweaks sub-band positives (349/260/382) but this one
   has a measured paired tax behind it; crosses under-3.0
   alone at prediction (3.0272-0.025=3.002, marginal) and
   stacks free with 392/396; falsifier ~25 min or free
   piggyback, proof leg ~1.9 PC-h/seed.

## Cost / runner-build notes (owed, not built)
Falsifier first (piggyback on 392 snaps if driver allows, else
6k paired). Proof: clone kaggle/kernel-385-pc to
kernel-397-pc, snap schedule + paired eval readouts, ledger
asserts, VERIFY_ONLY, heartbeat. Driver owns queue/slots.
