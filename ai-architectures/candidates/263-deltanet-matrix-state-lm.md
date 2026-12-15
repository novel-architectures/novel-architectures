# Candidate 263 — Delta-rule matrix-state (DeltaNet-lite) LM

> Design Dec 15, 2026 ~01:10 EST during 256 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 257-262; driver dispatches.
> Evidence: state axis tried diagonal/fixed only — 211
> RWKV/WKV located, 227 Legendre killed, 225 frozen
> reservoir killed, 256 selective diagonal SSM running.
> Matrix-valued associative state with error-correcting
> delta-rule writes (DeltaNet / gated delta rule, the
> other literature-proven linear-recurrence family) has
> never run here. Diagonal state can only decay/keep
> per channel; a matrix state can overwrite a specific
> key's stored value — content-addressable memory.

## Hypothesis (one line)

6L delta-rule linear-attention LM (d256, head dim
split into H heads, state S per head (d_k x d_v),
per-position q/k/v/beta projections, causal sequential
update, gated output, tied head, params matched to
dense 214-form proof trunk ~1.87M within 0.5%) beats
exact fixed-lag 214-form trunk by >0.1 val ppl at
proof scale, because error-correcting writes keep
associative memory clean over 256 positions instead
of smearing every write additively.

## Why different / closed axes avoided

Not 256 (matrix state + delta rule, not diagonal
selective decay), not 211 (write is error-correcting,
not fixed-decay WKV), not attention (no T x T scores,
fixed-size state), not retrieval/tables (state written
online by gradient-free rule, read by query), not
kernel/norm/objective. Sequential update in kernel
(seq256 batch32, loop 256 steps, record s/step, quota
guard applies; chunkwise WY form only if loop too slow
and equivalence asserted vs loop reference).

## Expected proof-scale behaviour (not just screen gap)

Judged at proof scale d256/1500 (PROTOCOL-V3.md):
PASS = gap (c)-(b) > 0.1 AND (d) additive-write
control (same shapes/params/init, S += beta k v^T
with decay matched, no error-correction term
(v - S^T k)) worse than (b) by >0.02 — (d) tying
means plain linear-attention accumulation was enough
and the delta rule is not the lever. Diagnostics:
beta distribution per block (collapse to ~0 = writes
never engage; to ~1 = thrash), state Frobenius norm
over position buckets (blow-up/saturation), write
residual ||v - S^T k|| / ||v|| (should fall if memory
is being used), gate stats, val bucket CE (late
positions should gain most).

## Arms

- (b) delta-rule primary, params recorded exact,
  matched to (c) within 0.5% by width/head trim.
- (c) DECISIVE exact 214-form fixed-lag trunk d256
  (1,874,688; dense proof anchor val 3.834-3.844).
- (d) additive-write control: (b) shape/init/params,
  delta term removed (plain decayed linear attention).
Leak: update causal by construction (read before or
after write at t recorded pre-leg; read-after-write
with own k/v is causal), future-swap 0.0 b/c/d;
leaky control (bidirectional / full-seq state) must
FAIL. Probe: q/k/v/beta projection grad nonzero every
block (b/d), state grad at lag100 nonzero, init b=d
shared, RF lag200 live recorded.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first (Dec 11: state-norm blow-up / beta saturation
over 256-step recurrence is the named risk — probe
past risk point on exact schedule, clip 1.0, fail-fast,
state norm logged; do not assume screen stability
transfers).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue,
matrix-state axis closed for this run.

## Result (fill in only after running it)
