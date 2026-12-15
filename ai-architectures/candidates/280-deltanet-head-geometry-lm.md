# Candidate 280 — DeltaNet head geometry: more/smaller states (conditional)

> Design Dec 15, 2026 during 263 confirmation leg. Queued NOT
> launched. CONDITIONAL on 263 confirmation PASS, and behind 279.
> 263 used H=4, dk=32, dv=64 (state 32x64/head). Resid ratio ~0.99:
> writes barely correct stored values — either keys collide in a
> 32-dim key space or beta/alpha regime prevents correction.
> Head geometry is the cheapest knob on that.

## Hypothesis
H=8, dk=16, dv=32 (8 smaller states, same total state elements,
width trim param-matched) OR H=2, dk=64, dv=128 (fewer, richer
keys) — pick by 279 outcome/diagnostics — beats 263 geometry by
>0.05 val at matched 3000 steps. Richer keys should cut resid
ratio below ~0.99 if key collision is the limiter; more heads
should win if parallel associative slots are the limiter.

## Arms / gates
- (b) new geometry delta; (c) DECISIVE 263 geometry delta;
  (d) new geometry additive-write (delta term must still pay >0.02).
- Same leak/equiv/RF/grad gates, chunk16, per-arm lr probe.
- PASS gap (c)-(b) >0.05 AND (d)-(b) >0.02, resid ratio reported.
  Else geometry axis closed at this scale.
