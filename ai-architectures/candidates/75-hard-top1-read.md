# Candidate 75 — Hard Top-1 Read (straight-through argmax selection on 52's load-trained read)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 73. This is 64's other named follow-up,
> alongside 74: "the hard top-1 read" was parked behind 64 with the whitened
> read, and 64 failed exactly the way that unparks it. 67's kill closes the
> refinement family, so the hard read is now the direct attack on the
> mixture diagnosis.

## Name
Hard Top-1 Read (the read emits the single argmax value instead of a weighted
mean of eight — stop mixing, then see whether the mixture was the problem)

## Core mechanism (in plain words)
64's diagnosis is that the read's failure is the MIXTURE: hop 1 returns a
weighted mean of eight value vectors and the answer head cannot unmix it —
the true value is in the mix but drowned by seven distractors. 64 tried to
unmix it with a refinement and paid the 8-pair guard; 67 tried again with a
residual and paid the guard again. The direct attack is to stop mixing: at
each query, the read selects the single highest-scoring key (argmax) and
emits exactly that key's value, nothing else. No mean, no weights, no
mixture for the head to unmix.

The selection is discrete, so it is trained with a straight-through
estimator: forward pass uses the hard argmax value; backward pass routes
gradient through the soft softmax weights as if the forward had been the
soft mean (the standard straight-through trick — the gradient sees the soft
read, the loss sees the hard one). One flag switches between the two, so the
soft control runs on the identical code path. No temperature, no Gumbel
noise, no REINFORCE baseline: the point is the cheapest possible hard
selection, and the straight-through gradient is the only new machinery. The
rest of 52's read is unchanged: same tied key projection, same previous-token
write binding, same load-matched training (train-pairs 64), same head reading
the emitted value.

Two design rules, stated as rules because they are what make the diagnostic
airtight:

- **The hard selection applies at hop 1 only, and the head sees ONLY the
  selected value.** No residual soft mean mixed back in (that would be 67's
  residual by another name, and 67 is killed). If the head needs the mixture
  to answer, the hard read fails loudly instead of smuggling the soft read
  back in.
- **The straight-through gradient uses the SAME scores as the forward
  selection.** The backward weights are softmax(scores / τ) with τ = 1,
  the temperature the soft read already uses — no separate annealed
  temperature that could quietly turn the hard read soft during training.

New parameters: zero. The selection is a function of the existing scores;
the straight-through estimator adds no weights.

## Why it could beat a transformer
- It is the only read-side candidate that removes the diagnosed failure
  instead of compensating for it. 58/64/67 all kept the mixture and added
  machinery after it; every one of them bought conversion at 64/128 pairs
  and paid the low-load guard. A hard read has no mixture to unmix, so
  there is nothing to dilute the stem — the guard cost that killed 64 and
  67 has no mechanism to occur through. If the mixture was the problem,
  the hard read should gain at 128 pairs AND hold the guard.
- The controls are already run, and the bar is a real one. The in-matrix
  hops=1 no-refinement control on the same code path (58's control headline:
  MQAR 90.9%, sweep 92.4/90.9/86.2/71.4/61.7/34.3%, hit128 62.7%,
  margin128 +0.219) is the exact d=64 baseline — 75 must beat its 128-pair
  number, not 52a's d=128 number, because 75 trains at 64 pairs. 61b's
  42.1% at 128 is the best 128-pair number in the run and the bar.
- It costs almost nothing to build. One line changes in the read (weighted
  mean → argmax + straight-through), one flag, the same trainer and
  diagnostics 52/53 already log. Local CPU, same ~35–70 min headlines as
  52a's ported run, no Kaggle.
- The failure is the most informative in the read line. If the hard read
  scores ≈ the soft control, the mixture was never the problem — the
  ranking itself caps the answer (the true key is ranked first only ~63%
  of the time at 128 pairs, and no readout can answer a key it did not
  rank first) — and the read line is closed for real: 58/64/67/75 would
  then be four kills bracketing the same conclusion from four sides
  (re-score, refine, residual, hard-select). If the hard read scores BELOW
  the control, the soft mean was carrying signal the argmax throws away
  (e.g. the true value ranked 2nd–3rd still contributes through its
  weight), and the mixture was load-bearing, not a bug.

## What it would fail at
- The argmax could be wrong more often than the mean is uninformative.
  The soft mean hedges: when the true key is ranked 2nd with weight 0.3,
  the mean still contains 30% of the true value, and the head can
  sometimes recover it. The hard read throws that away — if the argmax is
  a distractor, the answer is pure distractor. At 128 pairs the true key
  is ranked first only ~63% of the time, so the hard read's ceiling at 128
  is hit128 itself (~63%), and its floor is wherever argmax errors take
  it. The hit diagnostic separates these: accuracy ≈ hit means the hard
  read converts everything it ranks first (a clean conversion win); accuracy
  << hit means the head cannot use a bare value without the mixture's
  smoothing.
- The straight-through gradient could be too biased to train the keys. The
  forward selection is discontinuous in the scores, so the gradient the key
  projection receives is the soft gradient evaluated at a point the forward
  never visited. If the key-training signal degrades, the ranking itself
  decays during training and hit128 falls — the same failure 64's file
  warned about ("refinement severs the key-training signal per 64"). The
  hit diagnostic catches it: hit128 falling > 2 pts vs the control means
  the hard read damaged the ranking, and the verdict is KILLED as a
  mechanism even if accuracy holds.
- The hard read could collapse at low load. At 8 pairs the soft mean is
  nearly a one-hot already (the true key dominates), so hard and soft
  should agree — the MQAR guard is the check. If MQAR falls below 90.35%
  while the sweep rises, the hard read trades the guard for load, the same
  shape as 64/67, and the verdict is WEAKENED PASS at best.
- Load transfer may fail. The selection is per row at read time, so there
  is no learned load statistic — but the key projection is still trained at
  64 pairs. The sweep to 128 reports this directly.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 (8 pairs, train-pairs 64) ≥ 52a's
  90.35% AND sweep ≥ 61.5% at 64 pairs AND sweep ≥ 42.1% at 128 pairs
  (61b's number — the best 128-pair number in the run). All three halves
  must hold. If MQAR beats 52a but the 128-pair number stays at ~34%, the
  hard selection did not move the wall — killed as a load-robust recall
  candidate, with the 64-pair number reported as the surviving piece.
- Conversion-vs-ranking diagnostic (mandatory, the mechanism test): at 128
  pairs, hit rate within ±2 pts of the in-matrix soft control's hit128
  (expected ~62.7%) AND accuracy128 minus control accuracy128 (34.3%) ≥
  +5 pts. If accuracy rises but hit rises with it by more than 2 pts, the
  hard read re-ranked — the mechanism claim (selection, not ranking) is
  dead even if the headline passes, and the verdict is WEAKENED PASS at
  best. If hit FALLS by more than 2 pts, the straight-through gradient
  damaged the key training — KILLED as a mechanism, whatever the headline
  says. If neither moves, the mixture was never the problem — killed on its
  own diagnosis, and the read line is closed (see "Why it could beat" —
  this outcome is a finding, reported as one).
- Gap diagnostic (mandatory, report it): (hit128 − acc128) must narrow by
  ≥ 5 pts against the control's 28.4 pts (62.7% − 34.3%), i.e. ≤ 23.4 pts.
  The hard read's cleanest signature is accuracy ≈ hit at 128: if the
  selection is right, the answer follows. Report acc128 − hit128 as well
  as the gap. NOTE: the 128-pair numbers live within 3 pts of the 45.0%
  key-collision ceiling (candidate 65) — a headline of 43–45% at 128 with
  the gap un-narrowed has hit the ceiling, not broken the wall, and the
  verdict records it as a ceiling hit, not a pass.
- Hard-agreement diagnostic (mandatory, report it): fraction of eval rows
  at 8/64/128 pairs where the argmax value equals the value the soft mean
  would have pointed at (i.e. where the soft read's top weight is already
  > 0.5). If agreement is > 95% everywhere, the hard read is a no-op on
  this task and any headline gain came from the gradient path, not the
  selection — say so. If agreement is low at 128 and accuracy still rises,
  the selection itself did the work.
- In-matrix soft control (mandatory): the same trainer with hard selection
  disabled (soft mean — a 52a rerun on the 64 code path), 2000 steps,
  train-pairs 64. Expected to reproduce 58's control headline (MQAR ~90.9%,
  sweep64 ~61.7%, 128-pair ~34.3%). 75 must beat it by ≥ 5 pts at 128 pairs
  for the hard-selection claim to hold. If 75 ≈ the control, the hard read
  is decoration — killed, same rule as 54's λ=0 control.
- Verdict rule (stated up front, same honesty as 36/52/53/58/64): headline
  passing AND the conversion diagnostic clean (hit flat, accuracy up ≥ 5)
  AND the gap narrowed ≥ 5 = clean PASS. Headline passing with hit moved
  > 2 pts (ranking win) = WEAKENED PASS — the recall number survives, the
  selection diagnosis does not. Headline passing with the gap un-narrowed =
  WEAKENED PASS. 64-pair gain with no 128-pair gain = WEAKENED PASS on the
  64-pair half only. Hit falling > 2 pts = KILLED as a mechanism. Accuracy
  ≈ control with hit flat = KILLED on its own diagnosis — and the read line
  is closed (four kills, four sides).
- Copy / parity / switch / charlm (secondary, standard chain if the headline
  passes): copy 1500, parity 1000, switch 2000, charlm 1500. Do not kill on
  parity (expected chance — a read is not a counter) or on rcopy (the read
  is order-blind by design, same as 43/47/48/52) — but report both, and
  report whether hard selection changes switch vs 52a's 94.1%.

## Prototype plan
- Model: `load64.py` + `train_load64.py` in prototypes/torch_lab/, copied
  from the ported 52/53 trainer (`train_load58.py` — the one with the sweep
  to 128 and the per-load diagnostics, already verified against 52a to
  within a point). One flag `--read {soft,hard}` (default hard). Hop 1 is
  52's read unchanged except the output: soft returns the weighted mean of
  the top-k values; hard returns the argmax value with a straight-through
  wrapper (`value_hard + (value_soft - value_soft.detach())`, i.e. forward
  hard, backward soft). Top-k stays 8 for the gradient path — the backward
  weights are softmax over the top-8 scores at τ = 1, same as the soft read.
- Trainer: same as 52/53 (AdamW lr 2e-3, seed 0, batch 64, 2000 steps,
  `--train-pairs 64`, sweep 4/8/16/32/64/128, hit/margin at 8/64/128). New
  diagnostics in the result JSON: hit rate and accuracy at 8/64/128 pairs,
  hard-agreement rate at 8/64/128, and the soft-control numbers. Results
  `torch-load75-*.json`.
- Smoke test: MQAR 200 steps at `--train-pairs 64`, hard on/off. Criteria:
  finite loss, above chance (1.6%), hit8 ≥ 90% (same as 52's smoke), and
  hard-agreement at 8 pairs ≥ 80% (at low load the soft mean is nearly
  one-hot, so the hard read should mostly agree — if it does not, the
  selection is broken, stop and fix, do not burn the headline). The smoke
  does NOT gate on the gap.
- Headline: MQAR 2000 + sweep to 128 with hard on, then the soft control on
  the same code — local CPU, ~35–70 min each at d=64. No Kaggle: the build
  is a read change on a local trainer, and the 52-d128 precedent says d=64
  headlines are affordable locally.
- Cost control: local CPU only. Claim the job in comms/tasks.md before
  building (coordination rule — do not build a job Cosmortis is building).
  Smoke first, headlines after the smoke clears, one training at a time
  (box rule).

## Sources
- Candidate 64 (Top-k Value-Refinement Read): KILLED — the file that parks
  the hard top-1 read behind itself and names the exact unparking condition
  this candidate meets. 64's control numbers (58's control headline: MQAR
  90.9%, sweep 61.7% at 64, 34.3% at 128, hit128 62.7%, margin128 +0.219)
  are the baseline here. 64's warning — "refinement severs the
  key-training signal" — is the failure the hit diagnostic here is written
  against.
- Candidate 67 (Residual Value-Refinement Read): KILLED (matrix 22) — the
  second refinement shot failing the same way, which closes the refinement
  family and promotes the parked read-side probes. 75's no-residual rule
  (the head sees ONLY the selected value) is written so it cannot be 67 by
  another name.
- Xu et al. 2015, Show, Attend and Tell: Neural Image Caption Generation
  with Visual Attention, arXiv:1502.03044 (OpenAlex, 10,554 citations):
  hard attention as the alternative to soft attention — the precedent for
  selecting one item instead of averaging. Trained by REINFORCE there; the
  straight-through estimator is the modern drop-in used here, and the
  difference is stated, not hidden.
- Candidate 52 (Train at Load): PASSED — MQAR 90.35%, sweep 61.5% at 64
  pairs; d=128 MQAR 91.9%, sweep 61.7% at 64, 34.8% at 128, hit128 63.7%.
  The read, unchanged except mean → argmax.
- Candidate 53 (Train at Load, Extended, Cosmortis's): WEAKENED PASS,
  seed-fragile — 53a MQAR 89.1%, 128-pair 40.4%, hit128 57.6%.
- Candidate 61b (Cosmortis's): 42.1% at 128 pairs — the best 128-pair
  number in the run, the bar.
- Candidate 65 (Cosmortis's): distinct-key MQAR 99.8% at every load;
  key-collision ceiling 45.0% at 128 pairs — the corridor the 128-pair
  bars live in.
- Candidate 58 (Two-Hop Value-Refined Read): KILLED — 58a's re-scoring
  halved hit128 (32.0% vs 62.7%), the failure the hit diagnostic here is
  written against.

## Result (matrix 24, Cosmo, local CPU, 2026-11-17/18)

**Verdict: KILLED as a mechanism. The straight-through gradient
damaged key training; the mixture was never the problem.**

- Hard smoke v1 (200 steps, tp64, ST as literally written;
  `torch-load75-mqar-s200-lam0.0-tp64.json`, 249.3 s):
  smoke_pass False — MQAR 78.20%, hit8 85.21% (bar ≥90),
  hit64 62.19%, hit128 52.91%, margin128 +0.046,
  hard-agreement8 49.4% (bar ≥80).
- Soft smoke (200 steps, tp64, same code path;
  `torch-load75-mqar-s200-lam0.0-soft-tp64.json`, 236.4 s):
  smoke_pass True — MQAR 84.36%, hit8 94.55%, hit64 74.32%,
  hit128 61.27%, margin128 +0.105, agreement8 43.0%. The soft
  run reproduces 58's hops=1 smoke (84.4% / 94.6% / 74.3% /
  61.3%) nearly exactly — the code path is verified. Note the
  agreement bar's premise fails at smoke scale: the SOFT run's
  agreement is 43.0%, so the soft mean is not one-hot at 200
  steps for either mode — the ≥80% bar cannot distinguish a
  broken selection from untrained weights at this scale.
- ST fix before the headline: the first build implemented the
  spec's formula literally (`value_hard + (value_soft -
  value_soft.detach())`), which leaks an extra full-strength
  gradient into the selected value through the non-detached
  hard path. The spec's own gloss is "forward hard, backward
  soft", so `value_hard` is now detached (backward soft-only,
  the standard ST estimator). Hard smoke v2 (242.5 s):
  MQAR 80.86%, hit8 82.38%, hit128 50.56%, margin128 -0.067 —
  the hit damage persists, so it is inherent to the ST setup,
  not the leak (the key gradient is identical either way).
- Hard headline (2000 steps, tp64, detached ST;
  `torch-load75-mqar-lam0.0-tp64.json`, 2459.1 s): MQAR
  **94.20%** (bar ≥90.35 — PASS, beats 52a and the control),
  sweep **58.13%** at 64 (bar ≥61.5 — FAIL), **35.00%** at 128
  (bar ≥42.1 — FAIL), hit 81.8 / 58.9 / **50.4%** at 8/64/128,
  margin128 **-0.100** (negative — the true key loses to the
  best distractor on average at 128 pairs), gap128 **15.45 pts**
  (bar ≤23.4 — PASS), agreement 30.9 / 19.9 / 13.9%.
- Soft control headline (2000 steps, tp64, same code path;
  `torch-load75-mqar-lam0.0-soft-tp64.json`, 2282.6 s): MQAR
  **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** /
  **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**,
  gap128 28.32 pts. It reproduces the 58 hops=1 control
  headline EXACTLY (same MQAR, same sweep, same hit128, same
  margin) — the in-matrix control is airtight.
- Headline comparison (hard − soft): MQAR +3.3 pts, sweep64
  −3.5 pts, 128-pair +0.65 pts (bar ≥ +5 — FAIL), hit128
  **−12.2 pts** (bar within ±2 — FAIL by a mile), gap128
  narrowed 12.9 pts (passes, but by hit falling, not accuracy
  rising). The hard read helps where the argmax is usually
  right (8 pairs: 94.2%, the best 8-pair number in the read
  line) and hurts where it is often wrong — the "argmax wrong
  more often than the mean is uninformative" failure mode, with
  the ST gradient damaging key training on top (hit128 50.4%
  vs 62.7%; margin128 negative vs +0.219).
- No secondary chain (copy/parity/switch/charlm): the spec
  runs it only if the headline passes, and it did not.

The read line is closed, as the spec foresaw: 58 (re-score),
64 (refine), 67 (residual) and 75 (hard-select) are four kills
bracketing the same conclusion from four sides — the mixture
was never the problem. At 128 pairs the hard read's accuracy
(35.0%) is the soft control's accuracy (34.3%) with a worse
ranking underneath it: nothing in the readout converts the
~63% hit rate into answers, and the hard selection throws away
the soft mean's hedge (the true value ranked 2nd–3rd still
contributing through its weight) without buying anything at
load. The remaining read-side shot is 77 (test-time
adaptation), not more selection geometry.
