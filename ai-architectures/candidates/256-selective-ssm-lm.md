# Candidate 256 — Selective state-space (Mamba-lite) LM

> Design Dec 14, 2026 ~23:40 EST during 252 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 252/253/254/255; driver dispatches.
> Evidence: state axis tried only in fixed forms —
> 211 RWKV/WKV located (gap +0.6872, miss +3.2423),
> 227 Legendre fixed basis killed, 225 frozen reservoir
> killed. Input-dependent (selective) state transition
> — the actual Mamba mechanism — has never run here.
> It is the one literature-proven transformer
> alternative family still untested in this run, and
> 221/252 say content-chosen context is the live
> signal; selectivity is content-chosen memory decay.

## Hypothesis (one line)

6L diagonal selective SSM (d256, state N=16/channel,
input-dependent delta/B/C per position, causal scan,
gated output, tied head, params matched to dense
214-form proof trunk ~1.87M) beats exact fixed-lag
214-form trunk by >0.1 val ppl at proof scale,
because selective forgetting keeps state for content
that matters instead of a fixed 6-lag window.

## Why different / closed axes avoided

Not 211 (decay/B/C input-dependent, not fixed
per-channel decay), not 227 (learned selective state,
not fixed polynomial basis), not 225 (state trained
end-to-end, not frozen), not attention/retrieval/
tables/kernel/norm/objective. Sequential scan in
kernel (seq256, batch32 — loop 256 steps or chunked
associative scan; record s/step, quota guard applies).

## Expected proof-scale behaviour (not just screen gap)

SSMs are known to start slow and gain with length/
steps, so a v2 screen gap would UNDERstate — screen
is negative filter only, judged at proof scale
d256/1500: PASS = gap (c)-(b) > 0.1 AND (d)
non-selective control (delta/B/C frozen at init
means, same shapes/params, LTI SSM) worse than (b)
by >0.02 — (d) tying means fixed state was enough
and selectivity is not the lever (211/227 verdict
stands). Diagnostics: delta distribution per block
(collapse to constant = selectivity didn't engage,
say so even if numbers pass), state RMS over position
buckets, gate stats, val bucket CE (late positions
should gain most if long memory forms).

## Arms

- (b) selective SSM primary, params recorded exact,
  matched to (c) within 0.5% by width/state trim.
- (c) DECISIVE exact 214-form fixed-lag trunk d256
  (1,874,688; dense proof anchor val 3.834-3.844).
- (d) LTI control: (b) shape/init, delta/B/C input
  projections zeroed/frozen — same params, no
  selectivity.
Leak: scan causal by construction, future-swap 0.0
b/c/d; leaky control (bidirectional scan) must FAIL.
Probe: delta/B/C projection grad nonzero every block
(b), exactly 0 in (d); state grad at lag100 nonzero,
init b=d shared; RF lag200 live (state) recorded.
Protocol: proof-scale leg d256 batch32 1500, lr probe
first (Dec 11: delta saturation / state blow-up over
256-step scan is the named risk — probe past risk
point on exact schedule, clip 1.0, fail-fast,
state RMS logged; do not assume screen stability
transfers).
Kill: proof gap <=0.1 or d-tie = KILLED, no rescue,
selective-state axis closed for this run.

## Result (fill in only after running it)
