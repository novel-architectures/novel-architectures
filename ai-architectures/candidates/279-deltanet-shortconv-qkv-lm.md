# Candidate 279 — DeltaNet + short causal conv on q/k/v (conditional)

> Design Dec 15, 2026 during 263 confirmation leg. Queued NOT
> launched. CONDITIONAL: only if 263 confirmation (3000 steps)
> PASSes (gap >0.1, d-b >0.02). If confirm kills, this dies with it.
> Real DeltaNet/Gated DeltaNet put a short depthwise causal conv
> (k=4) + SiLU on q/k/v before the delta rule; 263 omitted it.
> Alpha learned short memory (0.51-0.79) — local conv may be what
> the state is spending capacity simulating.

## Hypothesis
263 delta arm + depthwise causal conv k4 on q/k/v projections
(width trim to param-match 1,876,593 within 0.5%) beats plain 263
delta by >0.05 val at matched 3000 steps, because local token
mixing before associative writes gives cleaner keys/values.

## Arms / gates
- (b) delta+shortconv; (c) DECISIVE plain 263 delta (same steps/lr
  probe protocol); (d) delta+conv on v only (locates q/k vs v).
- Leak future-swap 0.0 (causal pad conv), leaky centered conv FAILS.
- Chunk16, per-arm lr probe on exact schedule, clip 1.0, skip guard.
- PASS gap (c)-(b) >0.05 AND (d)-(b) >0.02. Else killed, conv axis
  on delta closed.
