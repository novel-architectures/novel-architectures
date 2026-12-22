# Candidate 258 — Pointer-copy head bounded conv LM

> Design Dec 14, 2026 ~23:57 EST during 253 proof leg.
> Design only — nothing launched. Queued NOT launched
> behind 254/255/256/257; driver dispatches.
> Evidence: every 2xx head is tied-embedding vocab
> softmax only (231 mixture-of-softmaxes killed — more
> vocab-head capacity). Char-level WT2 next chars very
> often repeat a char from the recent window (names,
> markup, repeated words); a copy distribution over
> recent positions is an output mechanism this run has
> never tested, distinct from input-side retrieval
> (217 product-key killed) and table capacity (219).

## Hypothesis (one line)

Exact-214-form trunk + pointer-copy head (query from
final hidden, keys from trunk hidden at positions
t-63..t, copy distribution = attention over those
positions scattered onto their chars, mixed with vocab
softmax by a learned per-position gate init small)
beats the same trunk vocab-only at matched params by
>0.1 val ppl at proof scale, because copying recent
chars is a shortcut the tied head must synthesize
through the residual stream today.

## Why different / closed axes avoided
Not 217 retrieval (output copy, no memory read into
trunk), not 231 MoS (copy mass, not extra softmaxes),
not 219 tables (positions, not hashed n-grams), no
state/attention-in-trunk/norm/optimizer/kernel change
(251 large-kernel, 252 deformable-lag untouched; trunk
RF stays lag6, copy window is head-only). Params:
query/key projections d->64 each + gate d->1, width
trimmed to match (c) total; record exact per arm.

## Expected proof-scale behaviour (not just screen gap)
Proof-scale screen per PROTOCOL-V3.md (v2 = negative
filter only; driver may send straight to proof as new
family). Judge only at proof budget; screen gaps
collapse 13-37x. PASS = gap (c)-(b) > 0.1 AND (d)
rolled-copy does not tie (b) (>0.02 worse). If copy
gate stays near init / copy mass ~0 and (d) ties,
mechanism didn't engage — say so even if numbers pass.
Copy could plausibly clear 0.1 where trunk tweaks
landed +0.02..0.06, because it adds a new output
pathway rather than re-allocating trunk capacity; it
could also collapse to gate~0 if the trunk already
encodes repeats — either outcome is decisive.

## Arms
- (b) pointer-copy primary, width matched params.
- (c) DECISIVE vocab-only exact-214-form, width matched
  to (b) total params.
- (d) rolled-copy: copy attention computed as (b) but
  scattered onto chars rolled T//2 positions (same copy
  mass distribution, wrong char identity) — isolates
  copy identity from copy-mass regularization.
Diagnostics: copy gate mean/distribution, copy mass on
correct next char (val), attention entropy + mean copy
lag, vocab-vs-copy loss split.
Leak: copy sources positions <= t only (chars at <=t,
predicting t+1); future-swap 0.0; leaky control copying
from t+1 must FAIL. Probe: query/key/gate grad nonzero,
trunk branch grad nonzero, RF lag6/lag7 for trunk path
(copy path RF recorded separately, window 64), init
gate small so init fwd near (c), recorded.
Protocol: proof-scale leg d256 batch32 1500 lr probe
first, PASS as above. Kill: proof gap <=0.1 or d-tie =
KILLED, no rescue.
Stability: bounded cand trunk, pre-LN, clip 1.0, copy
attention softmax bounded, gate sigmoid init -2,
fail-fast; lr probe past risk point (Dec 11 rule).
