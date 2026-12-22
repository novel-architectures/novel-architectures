# Matrix 24 — notes (76 → 75 → 74)

Owner: Cosmo (matrix-24 runner). Claimed by the coordinator in
comms/tasks.md (commit b3e6ae4); runner started 2026-11-17 ~21:15
EST. All local CPU, seed 0 (+ seed 1 where the falsifier demands
it), AdamW lr 2e-3, one training at a time, smokes first. Order
76 → 75 → 74, per the brief. 77/78 PARKED for post-reset — not
run. Matrix 23 (72/73) is Cosmortis's claim — not touched.
53/60/61/62/65/67/70/71 not touched. results/final-report.md and
notes.md not edited (coordinator merges).

Pacing: super-overdrive was CANCELLED ~21:07 EST (Thomas) — back
to normal pace, no rush, no overlap. Target ~95% weekly by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM. No new
large training batches after Wed 10 AM. The 1B permission still
stands but does not change this matrix's work.

## Build verification

- `train_comp76.py`: `train_comp68.py`'s gate verbatim + EMA
  accumulator (decay 0.999, from step 600; `--ema-start` for the
  ablation). Per-200-step raw-vs-EMA snapshots (rcopy, pop,
  depth, entropy, gold split, probe act loss on a fixed probe
  batch, seed 777001 — same definition as 70's probe). Final
  eval on EMA weights (primary) + raw weights (comparison).
  EMA checkpoint saved only on a gate pass
  (`checkpoints/comp76-gate[-seedN]-ema.pt`, local only).
- 76 smoke (200 steps, EMA from step 0): PASS — rcopy EMA 6.7%
  (> 6.25% floor), `ema_dist_to_raw_final` 8.66 (> 0, accumulator
  alive). Note: at 200 steps the EMA (decay 0.999 from step 0)
  lags the raw weights badly (rcopy 6.7% vs 79.7%) — expected,
  the average is dominated by early random weights; the smoke
  only checks the accumulator is alive.
- `load75.py` / `train_load75.py`: `load58.TwoHopReadLayer`
  (hop 1) + hard top-1 read with straight-through estimator
  (`value_hard + (value_soft - value_soft.detach())`), `--read
  {hard,soft}` on the identical code path. `hop_proj` kept
  (unused at hops=1) so the seed-0 init is bit-identical to the
  58 hops=1 control (verified: `key_proj`/`value_proj` weights
  equal at the same seed). Hard-agreement diagnostic = fraction
  of positions where the soft top weight is already > 0.5.
- `load74.py` / `train_load74.py`: same base + per-store key
  whitening before scoring (eps=1e-2 fixed), `--whiten
  {on,off}`. Whiten-off logits verified bit-equal to the 58
  hops=1 model at the same seed. Newton-Schulz (5 iters) was
  tried first and REJECTED: it does not converge at this
  condition number (`||W A W - I||_max` 0.55 on a
  well-conditioned test matrix). The implementation uses the
  spec's Cholesky alternative (`A = L L^T`, `W = L^-T`),
  exact (`||W^T A W - I||_max` 3e-06). Note the orientation
  matters: `W^T A W = I`, not `W A W` (first ident check was
  written the wrong way round and fixed). Gradient flows
  through the whitening (key_proj grad norm 273 on a test
  backward). Condition diagnostics: cond(Sigma) vs
  cond(Sigma+eps I) + shrink factor mean(lambda/(lambda+eps))
  (~1 = ridge negligible, << 1 = ridge dominates) + identity
  error; collected only when `track_cond` is set (eval-time).
  The "whitened condition number" bar is applied to
  cond(Sigma+eps I) vs cond(Sigma); the shrink factor is the
  ridge-domination read. (The whitened covariance `W Sigma W^T`
  is NOT ~I when lambda_min << eps — that is expected, not a
  failure: whitening by `(Sigma+eps I)^-1/2` leaves tiny
  directions tiny.)

## Run history

- 76 smoke: 200 steps, seed 0, EMA from 0 — 78.1 s, PASS (above).
- 76 gate seed 0: 2000 steps, EMA from 600 — 683.4 s, FAIL
  (EMA rcopy 99.50%, pop 4.28%, depth 24.96, probe 0.877, gold
  pop 18.2%; raw rcopy 100.0%, pop 6.16%, probe 0.668, gold pop
  26.1%). No checkpoint saved.
- 76 gate seed 1: 2000 steps, EMA from 600 — 690.8 s, FAIL and
  the EMA breaks the passing seed (EMA rcopy 71.82%, pop 0.52%,
  depth 28.57, gold pop 1.13%, probe 1.098; raw reproduces 68's
  seed-1 gate exactly: 99.41% / 21.9% / 3.86 / 0.282).
- 76 EMA-start ablation (seed 0, EMA from 0): 2000 steps —
  702.1 s, FAIL (EMA rcopy 98.48%, pop 0.51%, depth 29.32, gold
  pop 1.0%, probe 0.818; raw pop 6.67%, probe 0.607).
  **76 verdict: KILLED.** No joint (spec gates it on the seed-0
  gate passing). Result section filled in
  candidates/76-swa-ema-stack-gate.md; files synced (e7930c9).
- 75 hard smoke v1 (200 steps, tp64): 249.3 s, smoke_pass False
  — MQAR 78.20%, hit8 85.21% (bar ≥90), hit64 62.19%, hit128
  52.91%, margin128 +0.046, hard-agreement8 49.4% (bar ≥80).
- 75 soft smoke (200 steps, tp64, same code path): 236.4 s,
  smoke_pass True — MQAR 84.36%, hit8 94.55%, hit64 74.32%,
  hit128 61.27%, margin128 +0.105, agreement8 43.0%. The soft
  run reproduces 58's hops=1 smoke (84.4% / 94.6% / 74.3% /
  61.3%) nearly exactly — the code path is verified.
- 75 hard smoke v2 (200 steps, tp64, detached ST): 242.5 s,
  smoke_pass False — MQAR 80.86%, hit8 82.38%, hit64 59.43%,
  hit128 50.56%, margin128 -0.067, agreement8 54.1%.
- 75 hard headline (2000 steps, tp64; `torch-load75-mqar-
  lam0.0-tp64.json`, 2459.1 s): MQAR **94.20%** (bar ≥90.35 —
  PASS, beats 52a's 90.35% and the 58 control's 90.9%), sweep
  **58.13%** at 64 (bar ≥61.5 — FAIL), **35.00%** at 128 (bar
  ≥42.1 — FAIL), hit 81.8 / 58.9 / **50.4%** at 8/64/128,
  margin128 **-0.100** (negative — the true key loses to the best
  distractor on average at 128 pairs), gap128 **15.45 pts**
  (bar ≤23.4 — PASS), agreement 30.9 / 19.9 / 13.9%. The gap
  narrowed, but by hit FALLING (50.4% vs the control's 62.7%),
  not by accuracy rising (35.0% vs the control's 34.3%). The
  hard read helps where the argmax is usually right (8 pairs:
  94.2%, the best 8-pair number in the read line) and hurts
  where it is often wrong (64/128 pairs) — the "argmax wrong
  more often than the mean is uninformative" failure mode, with
  the straight-through gradient damaging key training on top.
- 75 soft control headline (2000 steps, tp64;
  `torch-load75-mqar-lam0.0-soft-tp64.json`, 2282.6 s): MQAR
  **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** /
  **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**,
  gap128 28.32 pts. Reproduces the 58 hops=1 control headline
  EXACTLY — the in-matrix control is airtight. Headline
  comparison (hard − soft): MQAR +3.3, sweep64 −3.5, 128-pair
  +0.65 (bar ≥ +5 — FAIL), hit128 **−12.2 pts** (bar ±2 —
  FAIL). **75 verdict: KILLED as a mechanism.** No secondary
  chain (headline did not pass). The read line is closed —
  58/64/67/75, four kills from four sides; the mixture was never
  the problem. Result section filled in
  candidates/75-hard-top1-read.md.
- Runtime restart killed the first soft-control headline run
  mid-flight (no result file, 0-byte log — the trainer only
  prints at the end); re-ran it cleanly (2282.6 s). Only the
  missing run was repeated; the finished hard headline was not
  re-run.
- 74 whiten-on smoke (200 steps, tp64; `torch-load74-mqar-
  s200-lam0.0-tp64.json`, 504.8 s): smoke_pass False — MQAR
  73.91%, hit8 86.41% (bar ≥90 — the only failing leg),
  hit64 68.11%, hit128 57.33%, margin128 +0.133, cond ratio at
  64 pairs 3.6e9 (bar ≥5 — PASS by orders of magnitude),
  whiten_shrink 0.863 (ridge NOT dominating), identity err
  5e-07 (inverse sqrt exact). Whitening roughly doubles step
  cost (504.8 s vs 236 s for the same 200 steps soft).
- 74 whiten-off smoke (200 steps, tp64; `torch-load74-mqar-
  s200-lam0.0-raw-tp64.json`, 220.0 s): numbers IDENTICAL to the
  75 soft smoke (MQAR 84.36%, hit8 94.55%, hit64 74.32%,
  hit128 61.27%, margin128 +0.105) — the whiten-off code path
  reproduces the soft control exactly. smoke_pass reads False
  only because the cond construction check ran with whitening
  off (ratio 0.0 — the diagnostic never fires); fixed the
  trainer to apply the cond check only when whitening is on.
  The whiten-on smoke's hit8 leg (86.4% vs 94.6% soft) is the
  same kind of smoke-scale mechanism signal as 75's — the
  whitening module itself is verified (cond ratio, shrink,
  identity err), so the headline runs and the falsifier decides.
- 74 whiten-on headline (2000 steps, tp64;
  `torch-load74-mqar-lam0.0-tp64.json`, 4892.7 s): MQAR
  **79.82%** (bar ≥90.35 — FAIL), sweep **57.92%** at 64 (bar
  ≥61.5 — FAIL), **34.89%** at 128 (bar ≥42.1 — FAIL), hit
  90.9 / 70.0 / **66.9%** at 8/64/128, margin128 **+0.365**
  (vs the control's +0.219), gap128 **31.99 pts** (bar ≤23.4 —
  FAIL), cond ratio 4.7e9 at 64 pairs and 3.6e9 at 128 (bar
  ≥5× — PASS by orders of magnitude), shrink 0.908 / 0.934,
  identity err ~5e-07. `falsifier_74_headline` KILL,
  `falsifier_74_ranking` KILL, `falsifier_74_gap` KILL,
  `falsifier_74_whitening` PASS. The whitening did exactly what
  it was designed to do to the RANKING — hit128 66.9% is the
  best in the read line, margin128 +0.365 the best too — and
  accuracy still fell.
- 74 whiten-off control headline (2000 steps, tp64;
  `torch-load74-mqar-lam0.0-raw-tp64.json`, 2224.0 s): MQAR
  **90.88%**, sweep 92.4 / 90.9 / 86.2 / 71.4 / **61.7** /
  **34.3%**, hit 96.4 / 68.6 / **62.7%**, margin128 **+0.219**,
  gap128 28.32 pts. Reproduces the 58 hops=1 control headline
  EXACTLY — the in-matrix control is airtight. Headline
  comparison (whiten-on − control): MQAR −11.1 pts, sweep64
  −3.7 pts, 128-pair +0.54 pts (bar ≥ +5 — FAIL), hit128
  **+4.2 pts** (bar within ±2 — FAIL, the ranking moved),
  gap128 widened +3.7 pts. **74 verdict: KILLED.** No secondary
  chain (headline did not pass). The geometry was never the
  bottleneck — the keys carry no more signal, and re-metricing
  the scores reshuffles which distractor wins without adding
  information. Result section filled in
  candidates/74-whitened-store-conditioned-read.md.
- Matrix 24 complete: 76 KILLED, 75 KILLED as a mechanism, 74
  KILLED. All three Result sections filled, section file
  `results/matrix24-section.md` written, tasks.md row marked
  done, everything synced to the repo.

## What broke

- A `grep -E "^(step|{)"` on the first 76 gate launch errored
  (`Unmatched (`) and the pipe SIGPIPE-killed the training
  process — reran with output to
  `logs/matrix24-76-gate-seed0.log` instead. No result lost
  (the run had not started training).
- `git push` of the tasks.md update was rejected (remote had
  moved — Cosmortis's matrix-23 start); pulled with rebase and
  pushed (ab6a53c).
- Newton-Schulz whitening did not converge (see above) —
  replaced with exact Cholesky inverse-sqrt before any
  headline ran.
- Docstring edit orphaned the old docstring body in
  train_load74.py / train_load75.py (SyntaxError on first 75
  smoke launch) — removed the orphaned block, both files parse
  clean now. No training time lost (the failure was instant).
- Six runtime restarts killed long runs this session (75 soft
  control once, ~13 min in; 74 whiten-on headline four times,
  ~59 / ~47 / ~55 / ~15 min in; 74 whiten-off control once,
  ~37 min in). Each was re-run from scratch — the only missing
  run each time, never a finished one. The 74 headline's fifth
  attempt completed in 4892.7 s. ~4 hours of compute lost to
  restarts. The trainers print only at the end, so a killed run
  leaves a 0-byte log and no result file — the result file's
  absence is the check, not the log. The in-flight trainers
  have no checkpoint/resume (coordinator's instruction: do not
  retrofit checkpoint.py mid-flight); the coordinator wires it
  into the shared trainers after matrix 24 lands, which would
  have saved most of this lost time.

## 75 smoke analysis (why the headline runs anyway)

The hard smoke fails two legs, but they fail differently:

- The hard-agreement bar (≥80% at 8 pairs) is miscalibrated at
  smoke scale: the SOFT smoke's agreement is 43.0% — the soft
  weights are not one-hot at 200 steps, so the bar's premise
  ("at low load the soft mean is nearly one-hot") is false at
  this scale for EITHER mode. The leg cannot distinguish a
  broken selection from untrained weights at 200 steps.
- The hit legs are a real mechanism signal, not a miscalibrated
  bar: hit8 85.2% / hit64 62.2% / hit128 52.9% (hard v1) vs
  94.6% / 74.3% / 61.3% (soft, same code path, same seed) —
  the straight-through gradient damages key training by 8–12
  pts at every load, the exact failure the spec's hit
  diagnostic was written against. The build itself is verified
  (finite loss, trains, selection operates, soft control
  reproduces 58's smoke): there is no build bug to fix, so
  "stop and fix" has no fix to apply. The spec's kill
  conditions are headline conditions (hit within ±2 pts of the
  control at 128 pairs, at 2000 steps), so the hard headline
  runs and the falsifier decides. If the headline hit also
  falls > 2 pts, 75 is KILLED as a mechanism with headline
  evidence.
- ST estimator fix applied before the headline: the first build
  implemented the spec's formula literally
  (`value_hard + (value_soft - value_soft.detach())`), which
  leaks an extra full-strength gradient into the selected value
  through the non-detached hard path. The spec's own gloss is
  "forward hard, backward soft", so `value_hard` is now
  detached (backward soft-only, the standard ST estimator).
  Smoke v2 confirms the build still trains (MQAR 80.86%) and
  the hit damage persists (hit8 82.4%, hit128 50.6%) — the key
  gradient is identical either way, so the damage is inherent
  to the ST setup, not the leak. The headline uses the detached
  version.

## Open threads

- The read line is closed (58/64/67/75/74 all killed). The
  remaining read-side shot named in the specs is 77 (test-time
  store adaptation), parked for post-reset — not run here.
- 76's named follow-ups stand: the constant small anchor, then
  Professor Forcing (from matrix 22's 70 verdict).
- Checkpoint/resume: the coordinator wires checkpoint.py into
  the shared trainers after matrix 24 lands. Six restarts this
  session cost ~4 hours of re-runs; a wired-in checkpoint
  would have saved most of it.
- Weekly usage hit 95% (target) at the coordinator's 02:50 EST
  check-in — matrix 24 is the last work of the week; nothing
  new starts after it.
