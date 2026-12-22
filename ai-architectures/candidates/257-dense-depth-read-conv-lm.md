# Candidate 257 — Dense depth-read bounded conv LM

> Design Dec 14, 2026 ~23:57 EST during 253 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 254/255/256; driver dispatches.
> Evidence: every 2xx block reads only the current
> residual stream; earlier block outputs survive only
> insofar as later blocks didn't overwrite them. 245(d)
> parallel halves (features preserved side by side) beat
> single-stream by 0.1968 at screen scale, and 253 tests
> the width version of preservation. The depth version —
> each block directly reading all previous branch outputs
> — has never run in the 2xx line.

## Hypothesis (one line)

6L bounded gated conv where block i reads a learned
per-source weighted sum of [embedding, branch_0..branch_{i-1},
current stream] (weights init concentrated on current
stream, so init ~= exact 214) beats single-stream
exact-214-form at matched params by >0.1 at proof scale,
because direct depth reads stop early features being
overwritten before the head can use them.

## Why different / closed axes avoided
Not 253 multi-stream (depth history, not width streams;
single stream, no cross-stream mix), not 245 coupling,
not 234 interpolation (additive residual kept, read side
only changes), not sharing (224; blocks unshared), no
state/retrieval/attention/norm/optimizer/table/kernel
change (251 large-kernel and 252 deformable-lag axes
untouched; RF stays lag6). Read weights per block:
i+2 scalars (softmax over sources, init logit +3 on
current stream) — near-zero params, width trimmed by
<1 channel equivalent to match; record exact.

## Expected proof-scale behaviour (not just screen gap)
Proof-scale screen per PROTOCOL-V3.md (v2 = negative
filter only; driver may send straight to proof as new
family). Screen gaps collapse 13-37x, so no screen
number predicts this; judge only at proof budget.
PASS = gap (c)-(b) > 0.1 AND (d) frozen-uniform-read
does not tie (b) (>0.02 worse). If read weights stay
concentrated on current stream and (d) ties, mechanism
didn't engage — say so even if numbers pass. Prior
proof gains on this trunk are +0.02..0.06, so >0.1 is
a deliberately hard bar; a +0.03 with engaged weights
is a located finding, still KILLED per rules.

## Arms
- (b) dense depth-read primary, width matched params.
- (c) DECISIVE single-stream exact-214-form d256.
- (d) frozen uniform read weights (same params/init
  shape; softmax weights fixed uniform over sources) —
  isolates learned depth weighting vs extra reads.
Diagnostics: read-weight distribution per block (mass
on embedding / early branches / current), branch ratio,
per-source contribution RMS.
Leak: reads are same-position depth history only, causal
padding (1,0); future-swap 0.0, centered leaky FAILS.
Probe: read-weight grad nonzero, branch grad nonzero,
RF lag6/lag7, init (b) fwd vs (c) recorded (near, not
exact — softmax init not pure current-stream).
Protocol: proof-scale leg d256 batch32 1500 lr probe
first, PASS as above. Kill: proof gap <=0.1 or d-tie =
KILLED, no rescue.
Stability: bounded cand, pre-LN, clip 1.0, softmax read
weights bounded by construction, fail-fast; lr probe
past risk point (Dec 11 rule).
