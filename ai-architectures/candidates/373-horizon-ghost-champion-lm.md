# 373 HORIZON GHOST (train the student longer, ship same bytes)
DESIGNED Dec 23, 2026, direction-check Dec 22 22:42 owed candidate.
Mechanism-first, not a KD tweak: 361 proved teacher size/source is
not the bottleneck, student horizon/capacity at 3000 steps is. This
tests whether the ghost advantage grows, holds, or saturates when
the student trains 2x longer at identical stored bytes. If it grows,
the vessel answer is train longer offline and ship the same bytes;
if it shrinks, toy-scale saturation is the wall and a scale-up
decider jumps the queue.
Arms (seed0, shared teach512 3000 steps in-leg, discarded):
longghost384 exact champion shape/ledger, ghost recipe (0.5CE +
0.5 T2 KL, w=0.5 locked), student 6000 steps, WSD schedule
stretched proportionally 2x, same peak lr, same tokens/step;
ghost384 in-leg control, identical recipe at standard 3000 student
steps, same teacher; longplain384 diagnostic, CE only, 6000 steps
(KD-gap-at-horizon readout: longplain-longghost vs the 1x KD gap).
Compute-unmatched disclosed: candidate uses 2x student compute,
stored bytes identical, no equal-compute claim.
Gates: leak0 all arms, packed coder match, ledger identity vs
champion. PROMOTE gap0 (ghost384 in-leg minus longghost384)
>+0.01, PASS 2-seed mean gap >+0.0235 AND longghost abs <=3.3036,
KILL gap0 <-0.01. Secondary readout recorded either way: KD gap at
2x vs 1x, and longghost vs champion record 3.2801. No lr/schedule/
step-count/T/w rescue; a 4x follow-up needs a new number and a
direction check, it is not a rescue of this spec.
Predicted gap +0.030, P(PASS) ~35% (longer training usually helps
at toy scale; risk is the stretched schedule mostly re-learns what
the decay phase already settled).
