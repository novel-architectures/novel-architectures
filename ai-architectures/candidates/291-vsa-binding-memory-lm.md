# Candidate 291 — Vector-symbolic binding memory (no delta correction)

> Design Dec 16, 2026, daily direction check. Queued behind
> 290, ahead of deprioritized 284/285. NOT launched.

## Hypothesis
Every winner so far corrects: read S k, subtract, write the
error. Test whether correction is needed at all. State is
a bound superposition S = sum_t bind(k_t, v_t) with a fixed
random orthogonal binding (permutation/block-circulant
convolution), read by unbinding with the query; no error
term, no beta, only alpha decay. Interference between
bindings is the known cost; the claim is that at dk32/dv64
with learned k/v projections the model learns near-orthogonal
keys and binding noise stays below the delta correction's
overwrite cost. If it matches or beats plain 263, the
memory algebra is genuinely different (superposition, not
regression) and publishable as such. Beats plain 263 by
>0.05 val at matched 3000 steps d255; params matched
(beta projection removed, binding is fixed/buffer).

## Why novel / not closed
Not additive-write control (that was unbound outer-product
accumulation, killed as control arm in 263 legs): binding
rotates each value into a key-specific subspace before
superposition, which is what makes unbinding selective.
286 slot addressing partitioned the state; 291 keeps one
shared state and changes the write algebra. Read SNR /
key-cosine diagnostics reported either way.

## Arms / gates
- (b) VSA binding memory; (c) DECISIVE plain 263 delta;
  (d) identity-binding control: bind = plain outer product
  accumulation with same decay (binding itself must matter,
  not just dropping correction).
- Block-circulant binding keeps chunk16 parallel form;
  equiv vs sequential loop asserted. Lr probes 600 exact
  schedule, timing guard first, leak/grad gates.
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed;
  a tie with (c) plus (d) gap >0.02 is a located finding
  for Thomas/driver, not a pass.
- Est ~2.3h; Kaggle post-refresh (Dec 19) first, else AWS
  under $200 cap (cumulative ~$127.3 Dec 16).
