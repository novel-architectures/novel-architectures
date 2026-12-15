# Candidate 253 — Multi-stream residual (hyper-connection) bounded conv LM

> Design Dec 14, 2026 ~23:20 EST during 251 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 252; driver dispatches.
> Evidence: 245(d) parallel-halves beat sequential coupling
> by 0.2671 seq256 and beat single-stream (c) by 0.1968 at
> identical params — parallel streams are a live signal.
> 234 interpolation residual killed (additive growth
> load-bearing); 238 LayerScale killed. Multi-stream keeps
> additive growth per stream and adds learned cross-stream
> mixing, which neither tested.

## Hypothesis (one line)

4 parallel residual streams (d/2 each... width set at impl
to match params), each updated by the bounded gated conv
block reading a learned convex mix of streams, beats
single-stream exact-214-form at matched params by >0.1 at
proof scale, because parallel streams preserve features
the single stream overwrites (245d signal).

## Why different / closed axes avoided
Not 245 coupling (no sequential order, no invertibility),
not 234 interpolation (additive kept), not 224 sharing
(blocks unshared), not MoE/router (206/231 dead; mixing is
dense learned matrix, no top-k), no state/retrieval/
attention/norm/optimizer/table change. Mixing matrices
per block: stream-read mix (4x4) + stream-write scale,
init identity-ish so init ~= 4 independent quarter trunks
reading own stream.

## Expected proof-scale behaviour (not just screen gap)
Screen gaps collapse 13-37x (219/226/230/243/248); a v2
gap under ~0.5 predicts proof gap under ~0.04 = dead.
This family is only worth its proof leg if v2 negative
filter gap is large (>0.5) OR driver sends it straight
to proof as a new family per PROTOCOL-V3.md. At proof:
PASS = gap (c)-(b) > 0.1 AND (d) stream-mix-frozen-
identity does not tie (b) (>0.02 worse). If mixing
matrices stay near identity and (d) ties, mechanism
didn't engage — say so even if numbers pass.

## Arms
- (b) 4-stream primary, width matched params vs (c).
- (c) DECISIVE single-stream exact-214-form widened to
  matched params.
- (d) identity-mix frozen (streams never cross-talk;
  same params/init) — isolates mixing vs parallelism.
Diagnostics: mix matrix off-diagonal mass per block,
per-stream RMS, gate/cand stats, stream cosine sims.
Leak: causal padding (1,0) per stream, future-swap 0.0,
centered leaky must FAIL. Probe: mix grad nonzero,
per-stream branch grad nonzero, RF lag6/lag7, init
b/d shared except mix trainability.
Protocol: v2 screen ONLY as negative filter (kill
gap<=0.1 or d-tie), else straight proof-scale leg
d256 batch32 1500 lr probe first, PASS as above.
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue.
Stability: bounded cand, pre-LN per stream, clip 1.0,
mix init identity, fail-fast; lr probe past risk point.
