# Rescreen 189-paired — Paired re-screen of the 25% code dose, with common-init pairing

> Rescreen, not a new candidate number (Q-design-189-paired brief).
> The resolution of 189's INCONCLUSIVE verdict — NOT a third seed.
> The decisive (c)−(d) seq-256 gap is 0.0566 (per-seed 0.0016 /
> 0.1116, spread 0.110), inside the 0.05–0.15 grey band and smaller
> than the seed spread; pairing cancels init noise so the paired gap
> decides between the linear branch (0.15–0.40), the KILLED tie
> (< 0.05), and a confirmed grey zone. Local design only, no AWS
> touched, no screen launched by this spec.

## Name

Paired re-screen of the 189 mixed-corpus 25% code dose — the same
four already-measured configs, the same tokens, the same bars, with
common-init pairing (`--init-seed-mode name`, PROTOCOL-174) added,
to decide whether the 25% dose transfer gap is linear, a tie, or a
confirmed grey zone

## Core mechanism (in plain words)

Change nothing about any model and nothing about the mixture. Re-run
the 189 screen exactly — arms (a) matched H-Net, (b) 169(c)
replication, (c) 169(c) on 25% code / 75% WikiText at full tokens,
(d) 169(c) WikiText-only at 75% tokens, protocol v2, 172 bucket
reporting on every leg — with the one change that the 171-paired
screen proved tightens a close comparison: every parameter is
initialised from a generator seeded by a hash of (parameter name,
leg seed), so identically-named parameters get identical values in
both arms of the decisive comparison. The 189 verdict failed because
the gap it had to locate (0.0566) was smaller than the seed spread
measuring it (0.110) and the two seeds disagreed by a factor of 70
(0.0016 vs 0.1116). PROTOCOL-174 §2 proved from the trainer code
that same-seed legs already share data order, so the remaining
spread is init noise — and the pairing instrument has now been
measured twice on this run: 171-paired tightened the SE 4.9×
(0.0300 → 0.0062) and 172-paired 2.4× (0.0831 → 0.0342 ppl),
with the paired and unpaired gaps agreeing in both cases (0.0808
vs 0.0661; 0.1269 vs 0.1084). This re-screen applies the same
instrument to the dose question: if the paired gap lands cleanly in
one of the three pre-registered branches, the dose-response shape
is decided; if the paired SE does not tighten below the unpaired
SE, the question is unresolvable at two seeds and is recorded as
such — either way it is a decision, not a deferral.

## Why this re-run, why now

- **The 189 verdict was a coin-edge grey zone, not a deferral.**
  The decisive gap 0.0566 misses the linear branch (0.15–0.40) by
  0.093 and misses the KILLED tie (< 0.05) by 0.007 — it is barely
  above a tie and barely inside the inconclusive band, and the
  per-seed gaps disagree by 0.110, nearly twice the gap itself.
  No third seed is owed (156/158 precedent) — a third seed would
  not resolve a gap smaller than the seed spread it measures.
  What the grey zone needs is not another seed but a tighter
  discriminator, and the run has since validated exactly one:
  common-init pairing, measured on 171-paired and 172-paired.
- **The dose curve hangs on this one number.** Two points are
  measured: 0.5236 @ 50% (188), 0.0566 @ 25% (189). The 25% gain
  is ~11% of the 50% gain at half the dose — far below the linear
  prediction (0.26) and nowhere near concave (≥ 0.40). If the
  paired re-screen confirms ~0.06, the shape is sub-linear /
  threshold-like: the transfer needs the 50% dose, no smaller
  dose is owed, and the mixture axis closes with a measurement.
  If it confirms ~0.15+, the linear branch fires and the mixture
  axis still closes (gain/cost ≈ 0.54 < 1 at every dose). Either
  way the practical question is nearly settled against the
  mixture — (c) loses to (b) by 0.417 / 0.494 — but "nearly" is
  not a verdict, and the paired gap is what turns it into one.
- **The instrument is already built and validated — this re-run is
  a combination, not a build.** `--init-seed-mode name` exists in
  `train_hnet_charlm.py` (Q-impl-common-init, driver-verified
  Dec 5), the mixed-corpus loader exists at frac 0.25
  (Q-impl-189, driver-verified Dec 8), and the bucket eval exists
  in the same trainer (Q-impl-172). No new flag, no new module,
  no new mixer, no new loss. The impl row verifies the
  combination (paired init + mixed loader coexist: probe, gates,
  smokes with both features on); the script row writes
  `run-189-paired-screen.sh` modeled on `run-189-screen.sh` +
  `run-172-paired-screen.sh`. The 172-paired precedent for both
  rows is in QUEUE.md (Q-impl-172-paired, Q-script-172-paired,
  Q-screen-172-paired).
- **What it would fail at.** If the paired SE does not tighten
  below the unpaired SE (0.0550 ppl / 0.0080 nats, computed from
  the 189 result JSONs — see Implementation), or the paired
  per-seed gaps still scatter wider than the gap itself, the
  instrument did not tighten on this question — record "the
  25% dose gap is unresolvable at two seeds even paired;
  init×mixture interaction dominates" and close the dose
  question as unresolvable, not as open. No more seeds are owed
  without a new argument (PROTOCOL-174 §4).

## What it would fail at (189's branches, now on paired means)

- **The PASS branch (GPU proof).** Paired (c) beats (b) by ≥ 0.10
  at BOTH screens AND passes both bars (seq-64 ≤ 5.7737,
  seq-256 ≤ 6.4980, computed from the re-measured (a)). Propose
  GPU proof (Kaggle first, Dec 7 rule — AWS only if Kaggle
  cannot run it; d=128, 1500 steps, bar beat H-Net 3.713).
  Honest expectation: this branch is essentially impossible —
  it would need a gain above 188's 50% gain at half the dose,
  i.e. a non-monotone dose-response. The screen's product is
  the dose-response shape, not a pass.
- **The concave shape (LOCATED FINDING, dose-response).** Paired
  (c)−(d) gap ≥ 0.40 at seq-256 — keeps ≥ ~75% of 188's 0.5236
  at half the dose. The transfer gain saturates early; record
  the dose curve (0.5236 @ 50%, X @ 25% paired) and the
  implication: a still smaller dose may win vs (b) (at f = 0.10
  the token cost is ≈ 0.20, so a concave gain near 0.40 would
  net ≈ +0.20 vs (b)). Follow-up owed: a 10% dose screen, not
  a GPU proof.
- **The linear shape (LOCATED FINDING, dose-response).** Paired
  (c)−(d) gap 0.15–0.40 at seq-256 — consistent with the linear
  prediction (0.26). The mixture axis closes as a practical
  question: gain/cost ≈ 0.54 < 1 at every dose (first-order
  arithmetic in the 189 spec), so no dose beats full WikiText
  training. Record the dose curve and the ratio; no smaller-dose
  follow-up is owed.
- **The tie shape (KILLED).** Paired (c)−(d) gap < 0.05 at
  seq-256 with paired SE ≤ 0.03 — the gap is resolved as a tie
  (171-paired precedent: a sub-threshold gap needs SE ≤ 0.03 to
  be called, not merely measured). 25% code adds nothing beyond
  its tokens; the dose-response is a threshold (the gain needs
  the 50% dose) or 188's gain was a dose artifact. If (c)
  LOSES to (d) by > 0.05 (paired mean < −0.05), code data at 25%
  actively hurts — record that instead of a tie. Either way the
  mixture axis closes for WikiText val.
- **The grey-zone shape (INCONCLUSIVE, confirmed).** Paired
  (c)−(d) gap 0.05–0.15 at seq-256 — the grey zone is confirmed
  by the tighter instrument, not resolved by it. Record the
  paired gap exactly with its paired SE; the dose curve carries
  the paired point (0.5236 @ 50%, X @ 25% paired). No further
  re-test is owed: two paired screens is the limit (156/158
  precedent) — a third seed, paired or not, would not fix a gap
  the paired instrument itself leaves grey.
- **The instrument-did-not-tighten shape (INCONCLUSIVE,
  unresolvable).** The paired SE of the mean (c)−(d) seq-256 gap
  is not below the unpaired SE computed from the 189 result
  JSONs (0.0550 ppl / 0.0080 nats). Record both SEs; close the
  dose question as unresolvable at two seeds — no more seeds
  owed without a new argument.
- **The instrument shape (DEFERRED, not a verdict).** The
  bucket-mean CE differs from the leg's eval CE by > 0.05 on any
  leg, or any paired-comparison anchor fails — the screen stops,
  no verdict until the discrepancy is explained. A level-anchor
  failure alone does NOT defer (see "Replication anchors" below
  — the 172-paired investigation already established that
  pattern as a benign level effect).

## Falsifiable prediction

The paired SE of the mean (c)−(d) seq-256 gap falls below the
unpaired SE (0.0550 ppl / 0.0080 nats) — the 171-paired 4.9× and
172-paired 2.4× tightenings predict a clear narrowing — and the
paired-mean gap lands in one of the three decision branches
(linear 0.15–0.40, KILLED tie < 0.05 with SE ≤ 0.03, or
confirmed grey 0.05–0.15), not in the instrument-failure branch.
The paired gap reproduces the unpaired gap's sign (positive: (c)
beats (d)) — a paired gap below 0 would contradict the unpaired
measurement, not merely refine it.

## Arms (identical to 189, only the init flag added)

- (a) matched H-Net, WikiText-only, full tokens — `train_hnet_charlm.py
  --stages 2`, no HGRN2 flags. Replication anchor: 6.2737 seq-64
  (800 steps) / 6.9980 seq-256.
- (b) 169(c) replication, WikiText-only, full tokens — 164(c) flags
  (`--hnet-hgrn2-enc-only --hnet-hgrn2-bounds --hnet-hgrn2-enc-loop
  --hnet-hgrn2-enc-loop-unshared --hnet-hgrn2-enc-loop-stack enc1
  --hnet-enc1-vector-mlstm --hnet-enc1-vector-mlstm-scope pass2
  --hnet-dec-loop-unshared`). Replication anchor: 5.9423 / 6.3479.
- (c) 169(c) + mixed corpus, 25% code / 75% WikiText, full total
  tokens (primary) — (b) flags + `--lm-data mixed --mix-code-frac
  0.25 --code-cross-eval`. Replication anchor: 6.3596 / 6.8424.
- (d) 169(c), WikiText-only, 75% tokens (the dose-matched control)
  — (b) flags, 600 steps at seq-64 / 150 steps at seq-256, batch 8
  — 307,200 chars/leg, exactly the WikiText tokens (c) sees.
  Replication anchor: 6.1922 / 6.8990. Schedule note (173
  correction, flagged prominently): (d)'s cosine LR and tau
  schedules scale with its own total steps (T_max = 600/150), so
  (d) is a fully-decayed final model like (b)/(c) at their own
  T_max — final evals are comparable, mid-run evals across T_max
  are not, and no verdict reads a mid-run (d) number.

Every `train_hnet_charlm.py` call (legs AND H-Net smokes) passes
`--init-seed-mode name`. The flag is NOT passed to the comp101 smoke
(that trainer has no such flag), to `leak-check.py` (strict parse_args,
no such flag; causality is init-independent), or to the grad probe
(builds models directly) — the 171-paired / 172-paired script
precedent. Result filenames `cpu-screen-189-paired-*` (smokes
`cpu-screen-189-paired-{ctrl,a,b,c,d}-smoke30.json`, legs
`cpu-screen-189-paired-{a,b,c,d}-seq{64,256}-seed{0,1}.json`).

## Bars (computed per screen, protocol v2, reported not verdict-bearing except for PASS)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (expected 5.7737, but (a) will shift under the new init — the bar is
  computed from the re-measured (a), never copied).
- seq-256 bar = (re-measured (a) seq-256 mean) − 0.5 (expected 6.4980
  computed, never 6.46 — the 172 bookkeeping note: 6.46 is stale).
- No PASS is expected — (c) fails both bars on its measured numbers
  by ~0.59 / ~0.34, and the PASS branch would need a non-monotone
  dose-response. The bars are reported so the screen stays comparable
  with 188/189, not so a pass can fire.

## Replication anchors (pre-registered from the shift distribution — the 172-paired lesson applied)

Common-init pairing moves LEVELS as well as tightening comparisons:
172-paired moved all four arms at seq-64 by a mean −0.088 ppl, and
(b) by −0.185 — 12× its seed spread — which deferred that screen
on a ±0.15 level band that turned out to be too tight. The
172-paired investigation then established the shift is a benign
common-init LEVEL effect (all four arms improved, same sign, present
from step 100 in all buckets on both seeds, mechanism diagnostics
unchanged within seed noise). This spec pre-registers the fix both
ways the lesson allows:

- **Level band ±0.25, pre-registered from the arms' own
  paired-vs-unpaired shift distribution.** The eight verified
  172-paired shifts (paired − unpaired): seq-64 (a) −0.044,
  (b) −0.185, (c) −0.017, (d) −0.107; seq-256 (a) +0.022,
  (b) −0.038, (c) −0.045, (d) −0.064 — mean −0.060, sd 0.063,
  max |shift| 0.185. The 171-paired shifts are consistent:
  (a) −0.044 / +0.022, (b) −0.017 / −0.045, (c) seq-256 −0.086,
  (d) seq-256 +0.061. The ±0.25 band is the shift distribution's
  mean minus three standard deviations (−0.060 − 3×0.063 ≈
  −0.25): it covers the worst observed level shift with margin,
  and it is set from measured shifts, not copied from a precedent.
  The eight level anchors are (a) 6.2737 / 6.9980, (b) 5.9423 /
  6.3479, (c) 6.3596 / 6.8424, (d) 6.1922 / 6.8990, all ±0.25.
- **Binding anchor check: the paired comparisons, which cancel the
  level shift.** The paired (b)−(a), (c)−(b), and (d)−(b) gaps at
  both screens must reproduce the unpaired 189 gaps within ±0.15.
  Unpaired reference gaps (189 two-seed means): (b)−(a) −0.3314
  seq-64 / −0.6501 seq-256; (c)−(b) +0.4173 / +0.4945;
  (d)−(b) +0.2499 / +0.5511. The ±0.15 tolerance covers the
  largest observed pairwise shift difference (0.141, 172-paired
  (b)−(a) seq-64) with margin. If a level anchor fails but all
  six paired-comparison anchors pass, the verdict PROCEEDS and
  the level failure is recorded as the benign common-init level
  effect (172-paired investigation precedent) — it does NOT
  defer. DEFERRED fires only if a paired-comparison anchor
  fails: then the pairing itself has moved an arm relative to
  the others, and the screen stops for investigation, as
  172-paired deferred before its investigation.

## Verdict rule (pre-registered)

Computed on the paired two-seed-mean (c)−(d) gap at seq-256 (ppl
gaps, (d) minus (c), positive = (c) beats (d)), with per-seed gaps
and the paired SE alongside. The paired SE is reported against the
unpaired SE (0.0550 ppl / 0.0080 nats, computed from the 189 result
JSONs — see Implementation) so the instrument's tightening on THIS
question is measured, not assumed.

- **PASS:** (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both
  bars. Propose GPU proof (Kaggle first). Honest expectation:
  essentially impossible.
- **LOCATED FINDING (dose-response, concave):** paired (c)−(d)
  gap ≥ 0.40 at seq-256. Record the dose curve (0.5236 @ 50%,
  X @ 25% paired) and queue the 10% dose screen as the follow-up.
- **LOCATED FINDING (dose-response, linear):** paired (c)−(d)
  gap 0.15–0.40 at seq-256. Record the dose curve and the
  gain/cost ratio (≈ 0.54 < 1); the mixture axis closes as a
  practical question; no smaller-dose follow-up is owed.
- **KILLED:** paired (c)−(d) gap < 0.05 at seq-256 with paired SE
  ≤ 0.03. Record the dose curve (0.5236 @ 50%, X @ 25% paired)
  as a threshold shape; the mixture axis closes for WikiText
  val. If the paired mean is < −0.05, record "25% code actively
  hurts" instead of a tie.
- **INCONCLUSIVE (confirmed grey zone):** paired (c)−(d) gap
  0.05–0.15 at seq-256. The grey zone is confirmed by the
  tighter instrument. Record the paired gap and its SE exactly;
  no further re-test is owed.
- **INCONCLUSIVE (instrument did not tighten):** paired SE is not
  below the unpaired SE (0.0550 ppl / 0.0080 nats). Record both
  SEs; close the dose question as unresolvable at two seeds.
- **DEFERRED:** instrument-check failure or paired-comparison
  anchor failure — screen stops, verdict deferred, not killed.

## What would falsify it (a test that could kill it)

- Protocol: char-LM CPU screen only, protocol v2. Seq-64 legs **800
  steps** ((d) 600 steps), seq-256 legs **200 steps** ((d) 150
  steps), batch 8 — 409,600 characters per (a)/(b)/(c) leg, 307,200
  per (d) leg. The screen script MUST source
  `scripts/cpu-screen/screen-protocol.sh` and run
  `screen_protocol_assert` before any leg runs, MUST use
  `$SCREEN_SEQ64_STEPS` (800) / `$SCREEN_SEQ256_STEPS` (200) /
  `$SCREEN_BATCH`, and MUST include `scripts/cpu-screen/screen-protocol.sh`
  in the launch spec's `sync_files`. The protocol-v2 assert runs for
  (a)/(b)/(c) ONLY; (d)'s 75%-token budget is asserted separately in
  the script (189 precedent), and the deviation is flagged in the
  script header so no later reader "fixes" it back. The fixed 7.76
  seq-64 bar is RETIRED.
- Leak gate: the gate re-runs on the instance for every arm with its
  actual flags PLUS `--init-seed-mode name` where the trainer accepts
  it (the 171-paired / 172-paired smoke-battery precedent — gates PASS
  0.000e+00 under common init); leaky controls must FAIL (189: leaky
  (b) 8.692 / (c) 9.289 / (d) 8.692 / (c) hgrn2 12.19 — identical to
  188's values, as expected: the model is unchanged, frac does not
  touch the gate). Worst diff exactly 0.0 for every arm.
- Instrument check (mandatory, before the verdict): for every leg, the
  mean of the four equal-sized bucket CE means must equal the leg's
  val CE (eval CE, in nats — NOT perplexity) within ±0.05. Buckets
  computed over the SAME eval batches as the screen val (172's
  implementation, unchanged). Note for the impl agent: the 189
  result JSONs record `val_loss` as None — the check reads the
  eval CE field the 172-paired probe verified (eval_loss), never
  `val_loss`.
- Param check (mandatory, before the screen): (b) must equal (d)
  exactly (1,183,952 = 1,183,952); (a) 875,120; (c) 1,190,918 =
  1,183,952 + 54 × 129 (the 54 code-only chars × d_model 129 —
  the union vocab is the only param difference between (c) and
  (b)/(d), by construction). If (b) ≠ (d), or (c) − (b) ≠ 6,966,
  the decisive comparison is confounded and the screen does not
  run. Param counts are recorded from the smoke JSONs; the
  common-init flag changes no param count (171-paired:
  875,120 / 1,055,056 / 1,183,952 / 1,184,056 unchanged on the
  171 arms; 172-paired: 875,120 / 1,069,128 / 1,055,056 /
  1,055,056 unchanged).
- Replication anchors (mandatory): the eight level anchors in the
  "Replication anchors" section above (±0.25, pre-registered from
  the shift distribution) AND the six paired-comparison anchors
  (±0.15, binding). If any paired-comparison anchor fails, the
  screen stops. If only a level anchor fails, the verdict
  proceeds with the failure recorded (see that section).
- Diagnostics (mandatory, report): bucket profile (c)−(d) at both
  screens in CE (189 unpaired seq-256: [+0.0040, −0.0124,
  −0.0103, −0.0144], small and roughly uniform, no late-bucket
  concentration — the paired profile is the comparison that
  matters, same sign convention); val@100 + step-100 bucket
  profile at seq-256 from `val_bucket_ce_by_step["100"]` (172's
  second, earlier measurement); timescale signatures for (c) vs
  (b) and (c) vs (d) under the 159/161/164 convention; step cost
  relative to (a) (bound **3.0×**, the 189 precedent — measured
  2.24×; if an arm measures above the bound the 163 lesson
  applies: re-base from the measurements, do not kill on the
  estimate); code-valid cross-eval for (c)/(d) at both sequence
  lengths, against the 189 anchors ((c) code_valid_ce 1.9070 /
  1.9019 at seq-256 vs (d)'s 4.8868 / 4.9147 — the 25% model
  should land between 188's (c) 1.7583/1.7668 and (d)'s
  4.8817/5.0441, as 189 did); token-cost yardstick (b)−(d)
  against the token-law prediction (≈ 0.34 seq-64 / ≈ 0.57
  seq-256; operational band 0.0–1.0 / 0.2–1.0 — a measurement
  outside the band defers, it does not verdict on a broken
  yardstick).
- Screen A (seq-64, 800 steps for (a)/(b)/(c), 600 for (d),
  seeds 0+1) + Screen B (seq-256, 200 steps for (a)/(b)/(c),
  150 for (d), seeds 0+1): arms (a)/(b)/(c)/(d). The summary
  block reports the paired (c)−(d) seq-256 gaps per seed + mean
  + paired SE vs the unpaired SE (0.0550 ppl / 0.0080 nats) +
  the paired-comparison anchors + the pre-registered verdict
  rule above. 21 result files (5 smokes + 16 legs).

## Implementation (Q-impl-189-paired, local only — combination verification, no new code expected)

- Verify the combination, do not rebuild it: the common-init flag
  (Q-impl-common-init) and the mixed-corpus loader at frac 0.25
  (Q-impl-189) and the bucket eval (Q-impl-172) all exist in
  `prototypes/torch_lab/train_hnet_charlm.py` (+ the 188 loader
  in `prototypes/torch_lab/train.py`). The impl agent runs
  `probe_189_grad.py` AND `probe_common_init.py` (or a combined
  probe modeled on both, `probe_189_paired_grad.py`) with
  `--init-seed-mode name` on: (b) reproduces 169(c), frac=0
  bit-identical to (b), frac=0.25 batch composition (2 code rows
  / 6 WikiText rows per 8-row batch, same step → same batch
  across leg seeds), frac=1 reproduces the code-only build's
  smoke, shared-param bit-identity holds across arms under
  pairing, leg seeds 0/1 still differ, and the bucket instrument
  check passes at smoke scale under pairing (mean of the four
  bucket CE means equals the smoke eval CE within ±0.05, both
  sequence lengths, as the 172-paired probe did). If the two
  features interact (e.g. the common-init re-draw disturbs the
  mixed loader's batch discipline), report back before the
  screen — a diagnostic whose instrument cannot be validated
  under the new init is worse than no diagnostic (167 precedent).
- **Embedding pairing check (pre-registered, do not assume it).**
  Arm (c) trains at the union vocab (1207 chars) while (b)/(d)
  train at 1153 — the embedding differs in shape, so the
  decisive (c)-vs-(d) comparison cannot share the embedding
  init the way same-shape params do. The redraw draws
  normal(0,1) elementwise in order from the per-name generator
  (`_apply_common_init`, Embedding branch), so the first 1153
  rows of (c)'s embedding draw are EXPECTED to equal (b)/(d)'s
  — the combined probe must VERIFY this (bit-identity on the
  shared 1153 rows), not assume it. If it does not hold, the
  embedding is a documented unpaired exception (171-paired
  deviation (a) class — same class as the mlp.2.bias fan_in
  case) and the verdict still stands on the ~1.18M shared trunk
  params, which is where PROTOCOL-174 §2 locates the init
  noise. Either outcome is recorded in the candidate file.
- Leak gates with the flag on for every arm (171-paired /
  172-paired smoke-battery precedent); leaky controls must FAIL
  (189: (b) 8.692 / (c) 9.289 / (d) 8.692 / (c) hgrn2 12.19).
  Smoke30s for all four arms + comp101 control with the flag on
  where accepted; record the flag-on smoke values (they are NEW
  measurements — do not copy 172-paired's flag-on smokes, those
  were different arms). Flag-off smokes must still reproduce
  exactly (comp101 14.2867 / H-Net 13.9129 / (b) 12.9701 /
  (c) 14.7083 / (d) 12.9701, the 189 values) — the flag-off path
  is untouched. Exception: the flag-on H-Net control smoke
  (a) is expected to reproduce 14.3938 exactly (171-paired and
  172-paired both measured it) — the script asserts it at ±0.01;
  the other arm flag-on smokes are recorded, not asserted
  (thread count moves them by ~0.05–0.11, 172-paired precedent).
- Verify (do not recompute from scratch) the unpaired SE of the
  (c)-vs-(d) seq-256 gap from `results/cpu-screen-189-*.json`
  (per-seed gaps, two-seed mean, SE = sd/√2): **0.0550 ppl**
  (per-seed gaps 0.0016 / 0.1116, two-seed mean 0.0566) and
  **0.0080 nats** (per-seed 0.0002 / 0.0163, mean 0.0083).
  Cross-check: the two-seed-mean per-bucket CE gaps
  [+0.0040, −0.0124, −0.0103, −0.0144] reproduce the 189 Result
  section exactly. The screen's summary compares the paired SE
  against 0.0550 ppl / 0.0080 nats.
- No AWS touched, no screen launched. Local verification only.

## Screen script (Q-script-189-paired, local only)

Write `scripts/cpu-screen/run-189-paired-screen.sh` modeled on
`scripts/cpu-screen/run-189-screen.sh` (21 files, (d) 600/150
steps, (d) token budget asserted separately, fatal smoke asserts,
summary uses `test_eval_loss` never `test_perplexity` — the 186
lesson) + `run-172-paired-screen.sh` (`--init-seed-mode name` on
every `train_hnet_charlm.py` call via `$INITFLAG`, NOT on the
comp101 smoke / leak-check / probe; H-Net smoke asserts use the
flag-on values from Q-impl-189-paired, with (a) asserted at
14.3938 ± 0.01; `init_seed_mode == "name"` asserted on every
H-Net smoke/leg JSON + a summary-block audit; protocol-v2 assert,
NOT v3; replication anchors per the pre-registered section above
(level ±0.25, paired-comparison ±0.15 binding); summary prints
paired (c)-vs-(d) seq-256 gaps per seed + mean + paired SE vs the
unpaired SE (0.0550 ppl / 0.0080 nats) + the paired-comparison
anchors + the verdict rule above). Verify: `bash -n` clean, the
summary-block Python compiles, the v2 assert passes when sourced,
the summary runs end-to-end on a synthetic 21-file fixture (each
verdict branch fires on a suitable fixture; the audit aborts on a
flag-less file). Do NOT launch anything (the driver dispatches
Q-screen-189-paired separately after verification). Local only,
no AWS touched.

**SUMMARY-BUG WARNING (190 lesson, Dec 8 ~16:48 EST — read before
writing the screen script): the run-190-screen.sh summary crashed
at `{_v100:.4f}` — the 100-step seq-256 legs (c-phase1, c-phase2,
d) record `val_at_100=None` because the step-100 eval IS the final
eval and no intermediate fires, so `mean_key` returns None and the
format dies. The 186 fix (use `test_eval_loss`, never
`test_perplexity`) was followed; a NEW None slipped in via
`val_at_100` on short legs. Rule for this script: NEVER format a
diagnostic that can be None on a subset of legs — guard every
formatted diagnostic with a default (e.g. `f"{x:.4f}" if x is not
None else "n/a"`) or skip the field for legs whose step count
equals the eval interval. In this screen (d) seq-256 is 150 steps
so `val_at_100` fires, but the rule is general and the fixture
must exercise it (a 100-step leg in the fixture). The same guard
applies to `val_loss`, which is None in the 189 result JSONs —
never format it; use `eval_loss` / `val_perplexity`. Audit the
summary block against the actual JSON keys before the script is
marked done.**

**SMOKE-ASSERT WARNING (188 lesson, Dec 8 ~11:02 EST — read before
writing the screen script): run-188-screen.sh used `set -uo
pipefail` with NO `-e`, so a failed smoke assert did not abort the
batch — the assert fired and the batch ran on. A smoke assert that
cannot stop the batch is a comment, not a gate.
run-189-paired-screen.sh must make smoke asserts fatal (`set -e`
or an explicit exit after the assert), as run-189-screen.sh does.**

**NEW-SMOKE WINDOW WARNING (190 lesson, Dec 8 ~15:16 EST): for a
NEW smoke with no prior instance number, the window should be set
from the instance re-measure (or widened) before launch, not from
a single local measurement — the (c)-phase1 window cost 190 a
failed launch + re-launch cycle. The (c) flag-on smoke is a NEW
measurement: record it, do not assert it (172-paired precedent).**

## Screen (Q-screen-189-paired)

Fire-and-forget via `run-189-paired-screen.sh`, standard launcher
(Dec 8 singleton guard in the launch path). GATED on
Q-impl-189-paired AND Q-script-189-paired being driver-verified
DONE (170 precedent). Launcher note (171-paired lesson, already
fixed — do not re-fix): the launcher accepts string candidates
(`[A-Za-z0-9-]+` validation), so candidate `189-paired` passes
validation and the manifest builder falls back to the string; the
launch spec's `sync_files` MUST include
`scripts/cpu-screen/screen-protocol.sh` plus `train_hnet_charlm.py`
(the file both features live in), `train.py` (the mixed loader),
and `probe_189_grad.py` / `probe_common_init.py` /
`probe_189_paired_grad.py`. Disk pre-check (171-paired lesson —
the launcher aborts if < 500MB free on /). 21 files, ~1.5–2h,
~$1.20–1.70 est. Budget check at dispatch: spent ~$71.04,
projected total ~$72.74 — well under the $200 cap. No Kaggle.

## Sources

- Candidate 189 screen (this run, Dec 8): INCONCLUSIVE, grey zone —
  decisive gap 0.0566 (per-seed 0.0016 / 0.1116, spread 0.110),
  misses linear by 0.093 and the KILLED tie by 0.007; dose curve
  0.5236 @ 50% / 0.0566 @ 25%. Full spec:
  `candidates/189-mixed-corpus-dose-25.md`.
- PROTOCOL-174-common-init.md §2 (remaining spread is init noise),
  §4 (pre-registered paired verdict rule — adapted here for the
  dose gap), §5–§6 (implementation shape; probe results).
- Q-screen-171-paired close-out (LESSONS.md, Dec 6): paired SE
  0.0062 vs unpaired 0.0300 (4.9× tightening); paired gap 0.0808
  < 0.10 → KILLED as sub-threshold; repair claim + decloop line
  closed on the 168(c) base. The instrument worked on the gap
  question; this re-run is its second use on a gap question
  (172-paired used it on a profile question).
- Q-screen-172-paired close-out (LESSONS.md, Dec 8 ~10:15 /
  ~10:50 EST): paired SE 0.0342 ppl vs unpaired 0.0831 (2.4×
  tighter); DEFERRED on the (b) seq-64 level anchor (−0.1853 vs
  ±0.15), investigation established the benign common-init LEVEL
  effect, verdict INCONCLUSIVE (grey zone). The anchor-band
  lesson this spec pre-registers against.
- Candidate 188 screen (Dec 8): mixed-corpus 50/50 LOCATED FINDING
  (transfer gap, mechanism narrowed) — (c) beats (d) by 0.5236 at
  seq-256, uniform buckets, does not hold at seq-64, loses to (b)
  by 0.92 at both screens; token-cost yardstick (b)−(d) −0.8548 /
  −1.4442. Full spec + impl notes:
  `candidates/188-mixed-corpus-wikitext-code.md`.
- Candidate 190 screen (Dec 8): LOCATED FINDING (sequential
  transfer, uniform + sequential beats interleave) — decisive
  (c)−(d) seq-256 gap 0.9322 vs 188's 0.5236 (+0.4086), phasing
  matters at matched 50/50 split. The 190 summary-bug lesson
  (never format a diagnostic that can be None on a subset of
  legs) is carried in this spec's script notes.

## Result
