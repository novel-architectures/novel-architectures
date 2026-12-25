# 405 EXCESS-LOSS SELECTION GHOST (Rho-1 style token selection)
DESIGNED Dec 24, 2026, breakthrough-swarm wild lane. Spec only:
NOT launched, runner NOT built, STATE/QUEUE untouched, 390-394
untouched. Champion xxlongghost384 tail64 3.0272 ppl (raw final
2.9991), cap 3,442,470B. Bands (ppl): PROMOTE gap0 > +0.01,
PASS two-seed mean > +0.0235 AND abs <= 3.0507, KILL gap0 <
-0.01. Noise SD 0.01177. 6k falsifier before 24k spend.
Sequencing: run AFTER 396 Ocean-Anneal verdict, measured against
the then-current data control.

## Plain verdict / prediction
Most chars in any corpus are already predictable; gradient spent
on them is gradient not spent on the hard tail. Rho-1 (published)
selects tokens by excess loss — student loss minus a reference
model's loss — and trains only on the top fraction. At char
level with a KD teacher already in-leg, the reference is free:
the teach512 teacher's per-token loss. Predicted gap +0.035 ppl
(0.01..0.06), P(PASS) ~35%, EV 0.0123. Novelty honest: Rho-1 is
published at token level for LLMs; ours is char-level excess-loss
selection inside a KD recipe on a ternary fixed-state model,
where per-token signal is noisier and the effect is unproven.

## Mechanism
Identical champion recipe (teach512 3000 steps in-leg, shared,
discarded; student xxlongghost384, WSD warmup800, lr1.25e-3,
KD 0.5CE + 0.5*T^2*KL T=2). Only change: per-token loss weight
= 1 if (student CE - teacher CE) is in the top 60% of the batch,
else 0, applied to both CE and KD terms; weights renormalized
so mean loss scale matches control. Selection fraction 60%
locked pre-leg (Rho-1 used 60-70%); no fraction shopping — a
different fraction is a new candidate number.

## Arms
- Control: identical recipe, all tokens weight 1.
- Treatment: excess-loss top-60% selection as above.
- Shuffled control (falsifier stage only): random 60% of tokens
  selected, same renormalization. If random selection matches
  excess-loss selection, the gain is loss-scale/regularization,
  not selection — mechanism claim dies, re-price or kill.
Engagement gate: log selected-token fraction and mean excess
loss per 500 steps; if selection degenerates (same positions
always selected, e.g. only word-initial chars), report it —
that is a finding about char-level Rho-1, not a silent pass.

## Cheap falsification FIRST
6k paired mini-leg, seed 0, three arms (all / excess / random),
identical init/batches/teacher. PROMOTE to 24k only if excess
gap0 > +0.01 vs all AND excess beats random by > +0.005. KILL
if excess gap0 < -0.01. No rescue, no fraction retune at 6k.

## Byte ledger
Exact champion: d384, 10blk, params 12,486,000, state 122,880
floats, stored <= 3,442,470B cap, entropy disclosure as 379/385,
coder roundtrip exact, packed/materialized match 0.005. Zero
new parameters; reference losses come from the in-leg teacher
already paid for. Recipe candidate, disclosed as such. Raw +
tail + cooldown-avg recorded per arm; primary rule per 397.

## Anti-re-pitch (5 lines)
Not focal loss (selection by excess over reference, not by
own-loss magnitude — focal ancestor prior does not apply
directly), not hard-span ocean (data unchanged, tokens weighted
in place), not curriculum (no ordering change), not unlikelihood
(no negative gradient), not KD change (teacher and KL identical,
only token weights differ).

## Crown wording if PASS
"Excess-loss token selection, recipe change, matched
bytes/steps, random-selection control beaten." Stacks with 396
ocean and 398 ensemble teacher in principle; stacking claims
need their own leg, never assumed.
