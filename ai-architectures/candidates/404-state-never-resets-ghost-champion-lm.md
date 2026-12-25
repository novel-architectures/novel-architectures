# 404 STATE-NEVER-RESETS GHOST (detached state carryover across training chunks)
DESIGNED Dec 24, 2026, breakthrough-swarm wild lane. Spec only:
NOT launched, runner NOT built, STATE/QUEUE untouched, 390-394
untouched. Champion xxlongghost384 tail64 3.0272 ppl (raw final
2.9991), cap 3,442,470B. Bands (ppl): PROMOTE gap0 > +0.01,
PASS two-seed mean > +0.0235 AND abs <= 3.0507, KILL gap0 <
-0.01. Noise SD 0.01177. 6k falsifier before 24k spend.

## Plain verdict / prediction
If training resets DeltaNet state at every chunk boundary, the
model is re-learning context it already had, every chunk, for
free to fix: carry the detached final state of chunk N as the
initial state of chunk N+1 when chunks are consecutive in the
corpus (truncated BPTT). This is horizon logic — the only lane
paying — applied to state instead of steps. Predicted gap
+0.035 ppl (0.00..0.08), P(PASS) ~30%, EV 0.0105. Novelty
honest: truncated BPTT with state carryover is published
(classic RNN practice); ours is testing it on the pure ternary
DeltaNet ghost shape at matched bytes/steps, where fixed-state
models should benefit most and nobody in our run has checked.

## Engagement gate FIRST (free, before any slot)
Audit the current runner: does state reset per chunk, per batch,
or carry? If it already carries across consecutive chunks, 404
is VOID — no slot, no spend, report the audit and move on. If
chunks are shuffled (non-consecutive), carryover is meaningless
as-is; treatment then requires consecutive-chunk batching, and
the control must use identical consecutive batching with reset
state, so batching order is not the confound. Gate result is
reported either way; it changes what every later control means.

## Mechanism
Identical champion recipe (teach512 teacher 3000 steps in-leg,
shared, discarded; student xxlongghost384, WSD warmup800,
lr1.25e-3, KD 0.5CE + 0.5*T^2*KL T=2). Only change: initial
state of each chunk = detached final state of the previous
consecutive chunk (per stream; streams are independent corpus
positions). Eval unchanged: tail64-style val64, raw + tail +
cooldown-avg readouts recorded per arm, primary rule = whatever
397 locked.

## Arms
- Control: identical consecutive-chunk batching, state reset to
  zero at each chunk boundary (current behavior, isolated).
- Treatment: state carried, detached (no gradient across chunks).
- Shuffled control (falsifier stage only): state carried from a
  *random other stream's* previous chunk. If shuffled carryover
  matches true carryover, the gain is state-statistics
  regularization, not context — mechanism claim dies even if
  val improves, and it gets re-priced as a regularizer.

## Cheap falsification FIRST
6k paired mini-leg, seed 0, three arms (reset / carry /
shuffled-carry), identical init/batches/teacher. PROMOTE to 24k
only if carry gap0 > +0.01 vs reset AND carry beats shuffled by
> +0.005. KILL if carry gap0 < -0.01. Between: no rescue, no
second seed at 6k, slot returns to queue.

## Byte ledger
Exact champion: d384, 10blk, params 12,486,000, state 122,880
floats, stored <= 3,442,470B cap, entropy disclosure as 379/385,
coder roundtrip exact, packed/materialized match 0.005. Zero
new parameters; state carryover is a training-protocol change,
disclosed as recipe, not architecture.

## Anti-re-pitch (5 lines)
Not horizon (steps unchanged), not fast-weight (no weight
update), not episodic tape (no stored episodes, state only),
not TTT (no test-time gradient), not longer context window
(chunk length unchanged). Ancestor risk: none killed in our run
tested state protocol; that absence is the point of the audit.

## Crown wording if PASS
"State carryover, recipe change, matched bytes/steps, shuffled
control beaten" — never "new architecture." If it passes, it
becomes part of the control recipe for 405+ and all gaps after
it are measured against the carryover champion.
