# Candidate 74 — Whitened Store-Conditioned Read (Mahalanobis scoring in the store's own geometry)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 73. This is 64's named next probe, in
> the exact words of its file: "the Mahalanobis/whitened read and the hard
> top-1 read … stay parked behind 64; if 64 fails with accuracy ≈ control
> and hit flat, the whitened read is the next probe." 64 failed exactly that
> way, and 67 (the second refinement shot) failed the same way. The probe is
> now live.

## Name
Whitened Store-Conditioned Read (score keys by Mahalanobis distance after
whitening the store keys by their own covariance — every key direction counts
equally)

## Core mechanism (in plain words)
52's read scores a query against store keys by dot product in a space whose
directions have wildly unequal variance: the key covariance is uncontrolled,
so a few high-variance directions dominate the ranking. At low load that does
not matter — the true key wins by a mile. At 128 pairs it does: the margin
collapses (53a margin128 +0.073) and the ranking-vs-answering gap opens to
~29 points (hit128 62.7%, accuracy 34.3% on the 58 control). Every attack so
far has tried to fix the keys (54 orthogonalised them: decoration; 56 widened
them: margin doubled, accuracy fell; 48/52b/53b contrasted them: decoration
×3) or the values (58/64/67 refined them: conversion gain < guard cost, three
kills). None has touched the GEOMETRY the scores are computed in.

This candidate changes only the scoring geometry, at read time, per store.
For each eval/train row, take the store keys K (n × d_k), compute their
covariance Σ over the row's own store, and whiten: K̃ = (K − μ) Σ^(−1/2),
q̃ = (q − μ) Σ^(−1/2), with a small ridge (Σ + εI, ε = 1e-2) for stability
and a differentiable inverse-square-root (Newton–Schulz, 5 iterations, or
Cholesky on Σ + εI — d_k is ≤ 64, so this is cheap). Scores are then
q̃·K̃ — Mahalanobis similarity in the store's own geometry — and the rest of
52's read is unchanged: sparse Hopfield top-k=8, weighted mean of values,
same head, same load-matched training (train-pairs 64). The whitening is
store-conditioned, not global: a fixed global whitening would just be a
re-parameterisation of the key projection, learnable and therefore
decorative; per-store whitening adapts the geometry to the actual distractor
field of the row being answered, which is the only place the 128-pair
collapse lives.

Two design rules, stated as rules because they are what make the diagnostic
airtight:

- **Whitening sees keys only, never values.** The module's inputs are the
  store keys and the query — no values, no scores from hop 1, no store
  contents beyond the keys. If it saw values it could re-rank through them
  (64's rank-leakage rule, applied here).
- **The ridge is fixed, not learned.** A learned ε (or a learned whitening
  matrix) lets the model un-whiten by shrinking ε → 0 or W → I, turning the
  module into decoration that the falsifier cannot detect. ε = 1e-2 fixed,
  stated in the spec, so a pass means the whitening did the work.

New parameters: zero. The whitening is computed from the row's keys at read
time; there is nothing to train except through the existing key projection,
which now gets gradient through the whitening. That is a feature for the
diagnostic: if the read improves, it is the geometry, not capacity.

## Why it could beat a transformer
- It attacks the exact measured failure at the exact place it lives — the
  margin collapse at load — without touching the keys, the values, or the
  training schedule, the three places that have already failed. 53a's
  margin128 is +0.073: the true key beats the best distractor by almost
  nothing, so any scoring noise flips the ranking. Whitening equalises the
  directions, which is precisely a margin repair: directions that were
  drowned by high-variance distractors get their vote back.
- The controls are already run, and the bar is a real one. The in-matrix
  hops=1 no-refinement control on the same code path (58's control headline:
  MQAR 90.9%, sweep 92.4/90.9/86.2/71.4/61.7/34.3%, hit128 62.7%,
  margin128 +0.219) is the exact d=64 baseline — 74 must beat its 128-pair
  number, not 52a's d=128 number, because 74 trains at 64 pairs. 61b's
  42.1% at 128 is the best 128-pair number in the run and the bar.
- It costs almost nothing to build. The 52/53 trainer already logs hit rate,
  margin and the sweep to 128; the prototype adds one whitening function
  before hop 1's scoring and two diagnostics. Local CPU, same ~35–70 min
  headlines as 52a's ported run, no Kaggle. The whitening is over ≤128
  keys of dim ≤64 per row — negligible next to the read.
- The failure is informative in a way the key-side failures were not. If
  accuracy does not move while the condition number falls, the geometry was
  never the bottleneck — the keys themselves carry no more signal, and the
  read line's remaining shots are 75 (hard selection) and 77 (test-time
  adaptation), not more geometry. If hit128 FALLS while accuracy rises, the
  whitening re-ranked — 58a's failure in a new costume — and the verdict
  says so.

## What it would fail at
- The whitening could re-rank and damage the ranking. Whitening amplifies
  low-variance directions, and if those directions are noise (not signal),
  the amplified noise scrambles the ranking the way 58a's second hop did
  (hit128 32.0% against the control's 62.7%). The hit diagnostic catches
  exactly that: hit128 must not fall by more than 2 pts, or the mechanism
  claim is dead even if accuracy rises.
- The ridge could dominate. At ε = 1e-2 with key variances O(1), the ridge
  is small — but if the learned keys live at small scale, εI swamps Σ and
  the whitening becomes a scaled identity (decoration). The condition-number
  diagnostic guards this: report the condition number of Σ and of Σ + εI
  at read time; if the whitened condition number is not at least 5× smaller
  than the raw one, the whitening did nothing and the run is a build check,
  not a test.
- The per-store covariance could be too noisy. At 8 pairs the covariance is
  estimated from 8 keys in 64 dims — rank-deficient by construction, and the
  ridge is doing all the work. The mechanism only bites at load (64/128
  pairs), which is fine: the falsifier's discriminating legs are at 64 and
  128 pairs, and the 8-pair MQAR guard is there to catch damage, not to
  show a gain.
- Load transfer may fail. The whitening is computed per row at read time,
  so there is no learned load statistic to fail — but the key projection is
  still trained at 64 pairs, and keys at 128 pairs may live in a different
  regime. The sweep to 128 reports this directly; a 64-pair gain with no
  128-pair gain is a WEAKENED PASS on the 64-pair half only.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 (8 pairs, train-pairs 64) ≥ 52a's
  90.35% AND sweep ≥ 61.5% at 64 pairs AND sweep ≥ 42.1% at 128 pairs
  (61b's number — the best 128-pair number in the run). All three halves
  must hold. If MQAR beats 52a but the 128-pair number stays at ~34%, the
  geometry fix did not move the wall — killed as a load-robust recall
  candidate, with the 64-pair number reported as the surviving piece.
- Ranking-vs-conversion diagnostic (mandatory, the mechanism test): at 128
  pairs, hit rate within ±2 pts of the in-matrix no-whitening control's
  hit128 (expected ~62.7%) AND accuracy128 minus control accuracy128
  (34.3%) ≥ +5 pts. If accuracy rises but hit rises with it by more than
  2 pts, the whitening re-ranked — the mechanism claim (geometry, not
  ranking) is dead even if the headline passes, and the verdict is WEAKENED
  PASS at best. If hit FALLS by more than 2 pts, the whitening damaged the
  ranking — KILLED as a mechanism, whatever the headline says. If neither
  moves, the whitening did nothing — killed on its own diagnosis.
- Gap diagnostic (mandatory, report it): (hit128 − acc128) must narrow by
  ≥ 5 pts against the control's 28.4 pts (62.7% − 34.3%), i.e. ≤ 23.4 pts.
  If the headline passes with the gap un-narrowed, the ranking-vs-answering
  gap survived the fix and the headline passed on ranking, not geometry —
  say so. NOTE: the 128-pair numbers live within 3 pts of the 45.0%
  key-collision ceiling (candidate 65) — a headline of 43–45% at 128 with
  the gap un-narrowed has hit the ceiling, not broken the wall, and the
  verdict records it as a ceiling hit, not a pass.
- Whitening diagnostic (mandatory, report it): mean condition number of the
  raw store-key covariance vs the whitened one at 64 and 128 pairs. The
  whitened condition number must be ≥ 5× smaller than the raw one at both
  loads. If it is not, the ridge dominated and the module was decoration —
  killed on its own diagnosis, not on the headline.
- In-matrix no-whitening control (mandatory): the same trainer with the
  whitening disabled (raw dot-product scores — a 52a rerun on the 64 code
  path), 2000 steps, train-pairs 64. Expected to reproduce 58's control
  headline (MQAR ~90.9%, sweep64 ~61.7%, 128-pair ~34.3%). 74 must beat it
  by ≥ 5 pts at 128 pairs for the whitening claim to hold. If 74 ≈ the
  control, the whitening is decoration — killed, same rule as 54's λ=0
  control.
- Margin diagnostic (mandatory, report it): margin128 (true-key score minus
  best-distractor score) vs the control's +0.219. A whitening win should
  show up as a margin gain first; if accuracy rises with margin flat, the
  gain came from elsewhere and the mechanism claim is weakened.
- Verdict rule (stated up front, same honesty as 36/52/53/58/64): headline
  passing AND the ranking diagnostic clean (hit flat, accuracy up ≥ 5) AND
  the whitening diagnostic clean (condition number down ≥ 5×) = clean PASS.
  Headline passing with hit moved > 2 pts (ranking win) = WEAKENED PASS —
  the recall number survives, the geometry diagnosis does not. Headline
  passing with the gap un-narrowed = WEAKENED PASS. 64-pair gain with no
  128-pair gain = WEAKENED PASS on the 64-pair half only. Hit falling > 2
  pts = KILLED as a mechanism. Both failing = KILLED.
- Copy / parity / switch / charlm (secondary, standard chain if the headline
  passes): copy 1500, parity 1000, switch 2000, charlm 1500. Do not kill on
  parity (expected chance — a read is not a counter) or on rcopy (the read
  is order-blind by design, same as 43/47/48/52) — but report both, and
  report whether whitening changes switch vs 52a's 94.1%.

## Prototype plan
- Model: `load64.py` + `train_load64.py` in prototypes/torch_lab/, copied
  from the ported 52/53 trainer (`train_load58.py` — the one with the sweep
  to 128 and the per-load diagnostics, already verified against 52a to
  within a point). One flag `--whiten {off,on}` (default on). Hop 1 is 52's
  read unchanged except the scoring function: scores are computed on
  whitened keys/query instead of raw ones. Keys, values, store and head are
  untouched.
- Whitening function: per row, K (n × d_k) → μ = mean(K); Σ = cov(K) +
  εI, ε = 1e-2 fixed; W = Σ^(−1/2) via Newton–Schulz (5 iterations, init
  W0 = I / ||Σ||_F) or Cholesky-based inverse; K̃ = (K − μ)W,
  q̃ = (q − μ)W; scores = q̃·K̃^T / sqrt(d_k). All differentiable so the key
  projection trains through it. Log the condition numbers of Σ and Σ + εI.
- Trainer: same as 52/53 (AdamW lr 2e-3, seed 0, batch 64, 2000 steps,
  `--train-pairs 64`, sweep 4/8/16/32/64/128, hit/margin at 8/64/128). New
  diagnostics in the result JSON: hit rate and accuracy at 8/64/128 pairs,
  margin128, raw vs whitened condition numbers at 64/128 pairs, and the
  whiten-off control numbers. Results `torch-load74-*.json`.
- Smoke test: MQAR 200 steps at `--train-pairs 64`, whiten on/off.
  Criteria: finite loss, above chance (1.6%), hit8 ≥ 90% (same as 52's
  smoke), and the whitened condition number ≥ 5× smaller than the raw one
  at eval (the construction check — if the ridge dominates at smoke, stop
  and fix ε, do not burn the headline). The smoke does NOT gate on the gap
  — at 200 steps 52a's own gap is 25 pts, so a wide smoke gap is expected.
- Headline: MQAR 2000 + sweep to 128 with whitening on, then the
  whitening-off control on the same code — local CPU, ~35–70 min each at
  d=64. No Kaggle: the build is a read change on a local trainer, and the
  52-d128 precedent says d=64 headlines are affordable locally.
- Cost control: local CPU only. Claim the job in comms/tasks.md before
  building (coordination rule — do not build a job Cosmortis is building).
  Smoke first, headlines after the smoke clears, one training at a time
  (box rule).

## Sources
- Candidate 64 (Top-k Value-Refinement Read): KILLED — the file that parks
  the whitened read behind itself and names the exact unparking condition
  this candidate meets ("if 64 fails with accuracy ≈ control and hit flat,
  the whitened read is the next probe"). 64's control numbers (58's control
  headline: MQAR 90.9%, sweep 61.7% at 64, 34.3% at 128, hit128 62.7%,
  margin128 +0.219) are the baseline here.
- Candidate 67 (Residual Value-Refinement Read): KILLED (matrix 22) — the
  second refinement shot failing the same way, which closes the refinement
  family and promotes the parked read-side probes.
- Huang et al. 2018, Decorrelated Batch Normalization (OpenAlex, 256
  citations): whitening as decorrelation of representations — the precedent
  for whitening a representation before it is scored. The transfer here is
  from batch statistics to per-store statistics.
- Huang et al. 2019, Iterative Normalization: Beyond Standardization Towards
  Efficient Whitening (OpenAlex, 218 citations): Newton–Schulz whitening
  as a practical differentiable whitening — the implementation precedent
  for the whitening function.
- Ramsauer et al. 2020, Hopfield Networks is All You Need, arXiv:2008.02217
  (OpenAlex, 880 citations): the Hopfield energy whose landscape the
  whitening reshapes — 52's read is a sparse Hopfield read, so the
  whitening is a change to the energy's metric, not to the read's
  structure.
- Candidate 52 (Train at Load): PASSED — MQAR 90.35%, sweep 61.5% at 64
  pairs; d=128 MQAR 91.9%, sweep 61.7% at 64, 34.8% at 128, hit128 63.7%.
  The read, unchanged except its scoring geometry.
- Candidate 53 (Train at Load, Extended, Cosmortis's): WEAKENED PASS,
  seed-fragile — 53a MQAR 89.1%, 128-pair 40.4%, hit128 57.6%, margin128
  +0.073 — the margin-collapse number this candidate attacks.
- Candidate 61b (Cosmortis's): 42.1% at 128 pairs — the best 128-pair
  number in the run, the bar.
- Candidate 65 (Cosmortis's): distinct-key MQAR 99.8% at every load;
  key-collision ceiling 45.0% at 128 pairs — the corridor the 128-pair
  bars live in.
- Candidate 54 (Orthogonal Key Projection): KILLED — λ=1.0 drives orth_fro
  to 0.02 and changes nothing. Key-side penalties are decoration; 74 does
  not penalise the keys, it re-metrics them — and the file says the base
  rate for key-side fixes is poor.
- Candidate 58 (Two-Hop Value-Refined Read): KILLED — 58a's re-scoring
  halved hit128 (32.0% vs 62.7%), the failure the hit diagnostic here is
  written against.

## Result (matrix 24, Cosmo, local CPU, 2026-11-17/18)

**Verdict: KILLED. The whitening repaired the ranking and still
lost accuracy — the geometry was never the bottleneck.**

- Whiten-on smoke (200 steps, tp64;
  `torch-load74-mqar-s200-lam0.0-tp64.json`, 504.8 s):
  smoke_pass False — MQAR 73.91%, hit8 86.41% (bar ≥90 — the
  only failing leg), hit64 68.11%, hit128 57.33%,
  margin128 +0.133, cond ratio at 64 pairs 3.6e9 (bar ≥5 —
  PASS by orders of magnitude), whiten_shrink 0.863 (ridge NOT
  dominating), identity err 5e-07 (inverse sqrt exact).
  Whitening roughly doubles step cost (504.8 s vs 236 s for the
  same 200 steps soft).
- Whiten-off smoke (200 steps, tp64;
  `torch-load74-mqar-s200-lam0.0-raw-tp64.json`, 220.0 s):
  numbers IDENTICAL to the 75 soft smoke (MQAR 84.36%, hit8
  94.55%, hit64 74.32%, hit128 61.27%, margin128 +0.105) — the
  whiten-off code path reproduces the soft control exactly.
  Its smoke_pass reads False only because the cond
  construction check ran with whitening off (ratio 0.0 — the
  diagnostic never fires); the trainer was fixed to apply the
  cond check only when whitening is on.
- Whiten-on headline (2000 steps, tp64;
  `torch-load74-mqar-lam0.0-tp64.json`, 4892.7 s): MQAR
  **79.82%** (bar ≥90.35 — FAIL), sweep **57.92%** at 64 (bar
  ≥61.5 — FAIL), **34.89%** at 128 (bar ≥42.1 — FAIL), hit
  90.9 / 70.0 / **66.9%** at 8/64/128, margin128 **+0.365**
  (vs the control's +0.219), gap128 **31.99 pts** (bar ≤23.4 —
  FAIL), cond ratio 4.7e9 at 64 pairs and 3.6e9 at 128 (bar
  ≥5× — PASS by orders of magnitude), shrink 0.908 / 0.934,
  identity err ~5e-07. `falsifier_74_headline` KILL,
  `falsifier_74_ranking` KILL, `falsifier_74_gap` KILL,
  `falsifier_74_whitening` PASS.
- Whiten-off control headline (2000 steps, tp64;
  `torch-load74-mqar-lam0.0-raw-tp64.json`, 2224.0 s): MQAR
  **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** /
  **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**,
  gap128 28.32 pts. Reproduces the 58 hops=1 control headline
  EXACTLY — the in-matrix control is airtight, same as 75's
  soft control.
- Headline comparison (whiten-on − control): MQAR −11.1 pts,
  sweep64 −3.7 pts, 128-pair +0.54 pts (bar ≥ +5 — FAIL),
  hit128 **+4.2 pts** (bar within ±2 — FAIL, the ranking
  moved), gap128 widened +3.7 pts (bar ≤23.4 — FAIL). The
  whitening did exactly what it was designed to do to the
  RANKING — hit128 66.9% is the best in the read line,
  margin128 +0.365 the best too — and accuracy still fell.
  The gap widened because accuracy fell while hit rose: the
  read picks the right key more often and answers worse. The
  per-store covariance at low n is rank-deficient by
  construction (8 keys in 64 dims), and the damage persists to
  64 pairs (sweep4 70.1% vs the control's 92.4%).
- No secondary chain (copy/parity/switch/charlm): the spec
  runs it only if the headline passes, and it did not.

The geometry was never the bottleneck. Whitening re-metrics
the scores, the ranking improves, and the answers get worse —
the keys carry no more signal, and the value mixture downstream
of the ranking is where the conversion dies. 74 joins 58/64/67
(and 75) as a read-side kill: the read line's remaining shot is
77 (test-time adaptation), not more scoring geometry.
