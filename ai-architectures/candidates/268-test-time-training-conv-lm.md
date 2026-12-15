# Candidate 268 — Test-time training (online adaptation) conv LM

> Design Dec 15, 2026 ~04:50 EST during 258 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 259-266; driver dispatches.
> Evidence: every proof leg so far is a static model —
> same weights for every eval sequence (251-257 gaps
> +0.01..+0.06). WT2 val text has strong local adaptation
> signal (topic, names, formatting repeat within a
> document). No leg has let the model LEARN from the
> eval sequence's own past. That is a different axis
> from architecture shape entirely: inference-time
> learning, the cheap end of the RSI direction.

## Hypothesis (one line)

Exact-214-form trunk trained normally, then at eval time
adapted per sequence with a few gradient steps on the
sequence's own first half (positions <128, next-char
loss, small lr, only final-block + head-side params or
full model — pick in pre-leg) before scoring the second
half, beats the identical static model scored on the
same second half by >0.1 val ppl at proof scale, because
local document statistics are information no static
weight set can contain.

## Why different / closed axes avoided
Not 258 copy (that reads recent chars through a trained
head; this updates weights), not 260 EMA / 259 NEFTune /
265 mixup (training-time recipe; this is eval-time),
not 217 retrieval (no datastore), not an architecture
change at all — trunk is exact 214-form, so a PASS says
the lever is adaptation, and composition with the best
trunk is the follow-up. Params identical all arms by
construction; compute differs at eval only (record
adaptation steps x cost; timing guard covers eval time).

## Expected proof-scale behaviour (not just screen gap)
Proof-scale screen per PROTOCOL-V3.md. Eval protocol
change is the whole design, pre-register it exactly:
all arms scored ONLY on positions 128..255 of the same
fixed-seed eval batches (10 batches, seeds 90000+i);
(b) adapts on positions 0..127 of each sequence first
(K steps, lr_adapt fixed in pre-leg, reset weights per
sequence), (c) static, (d) adapts on a shuffled-position
version of the first half (same chars, destroyed order —
same compute, wrong signal). PASS = gap (c)-(b) > 0.1
AND (d) worse than (b) by >0.02. Training identical
1500 steps all arms (same init/data/lr; arms diverge
only at eval). Diagnostics: adaptation loss drop on
first half, second-half CE by position bucket (does the
gain decay with distance from adaptation window?),
weight-change norm. If adaptation loss drops but
second-half gain ~0, local signal doesn't transfer —
say so; that kills the axis cleanly.

## Arms
- (b) test-time training primary.
- (c) DECISIVE static exact-214-form, same trained
  weights protocol, scored same positions.
- (d) shuffled-adaptation control: same K steps/lr on
  position-shuffled first half.
Leak: adaptation uses only positions <128 of the same
sequence, scoring >=128; future-swap on scored positions
must be 0.0 (swap chars >= t, scored log-probs at <=t
unchanged, adaptation window untouched); leaky control
(adapt on full sequence incl. scored half) must FAIL —
it should also score suspiciously well, recorded as the
leak ceiling. Probe: adaptation grad nonzero, weight
reset per sequence asserted (hash before/after), RF
lag6/lag7 static path.
Protocol: proof-scale leg d256 batch32 1500 lr probe
first (training lr; adaptation lr/K fixed in pre-leg
from a small grid on TRAIN-split sequences only, never
tuned on val), timing guard before probes incl. eval
adaptation cost (256 lesson), PASS as above. Kill:
proof gap <=0.1 or d-tie = KILLED, no rescue.
Stability: bounded cand trunk, pre-LN, clip 1.0,
fail-fast; adaptation lr small enough that K steps
cannot diverge (assert finite, record norms).
