# Rescreen 172-paired — Position-resolved val diagnostic on the 168(c)/(d) reversal, with common-init pairing

> Rescreen, not a new candidate number (Q-design-188 brief). The 187 spec
> made this re-run owed: 187 closed without a located finding, which is the
> spec's trigger — "the paired 172 re-run is owed before any position-gated
> mixer is designed". 172 was INCONCLUSIVE in the grey zone; the
> 171-paired common-init instrument is the discriminator that could
> resolve it. This spec is that re-run. Local design only, no AWS touched,
> no screen launched by this spec.

## Name

Paired re-screen of the 172 position-resolved val diagnostic — the same
four already-measured configs, the same per-position-bucket CE reporting,
with common-init pairing (`--init-seed-mode name`, PROTOCOL-174) added,
to decide whether the 168(c) seq-256 loss is positional or a
sequence-length effect

## Core mechanism (in plain words)

Change nothing about any model and nothing about the diagnostic. Re-run
the 172 screen exactly — arms (a) matched H-Net, (b) 164(c), (c) 168(c),
(d) 168(d), protocol v2, four position buckets per leg — with the one
change that the 171-paired screen proved tightens a close comparison:
every parameter is initialised from a generator seeded by a hash of
(parameter name, leg seed), so identically-named parameters get identical
values in both arms of the decisive comparison. The 172 verdict failed
because the gap it had to locate (0.1084) was smaller than the seed spread
measuring it ((c) spread 0.1347) and the per-seed late-half shares
disagreed (0.724 vs 0.530, spread 0.195). PROTOCOL-174 §2 proved from the
trainer code that same-seed legs already share data order, so the
remaining spread is init noise — and 171-paired measured the pairing
cancelling it: SE 0.0300 → 0.0062, a 4.9× tightening, with the paired and
unpaired gaps agreeing (0.0808 vs 0.0661). This re-screen applies the same
instrument to the bucket profile: if the per-seed late-half shares
converge, the profile is decided; if they still scatter, the question is
unresolvable at two seeds and is recorded as such — either way it is a
decision, not a deferral.

## Why this re-run, why now

- **The 172 verdict was a real grey zone, not a deferral.** Neither
  pre-registered branch fired. Positional failed: (c)-vs-(d) seq-256
  bucket ppl gaps [0.0987, 0.0940, 0.1469, 0.0908], mean 0.1076,
  late-half share 0.552 (< 0.60) and early bucket 0.0987 (> 0.05); the
  (c)-vs-(b) consistency check failed too (early 0.1379 > 0.10). Uniform
  failed on its second condition: the (c)-vs-(b) seq-64 bucket ppl gaps
  [-0.0951, -0.0152, -0.1569, -0.1338], mean -0.1002, max dev 0.0850 —
  NOT uniform, and the two seeds disagreed on that profile's shape
  (seed0 late-heavy, seed1 scattered). Per-seed (c)-vs-(d) late-half
  shares [0.724, 0.530], spread 0.195 < 0.30. No third seed owed
  (156/158 precedent) — a third seed would not resolve a profile smaller
  than the seed spread it measures. What the grey zone needs is not
  another seed but a tighter discriminator, and the run has since built
  exactly one: common-init pairing, validated on 171-paired.
- **The instrument is already built and validated — this re-run is a
  combination, not a build.** `--init-seed-mode name` exists in
  `train_hnet_charlm.py` (Q-impl-common-init, driver-verified Dec 5) and
  the bucket eval exists in the same file (Q-impl-172, driver-verified
  Dec 5). No new flag, no new module, no new mixer, no new loss. The
  impl row verifies the combination (paired init + bucket reporting
  coexist: probe, gates, smokes with both features on); the script row
  writes `run-172-paired-screen.sh` modeled on `run-172-screen.sh` +
  `run-171-paired-screen.sh`. The 171-paired precedent for both rows is
  in QUEUE.md (Q-impl-common-init, Q-script-171-paired,
  Q-screen-171-paired).
- **The consumer question is settled by the task, not re-litigated
  here.** PROTOCOL-174 §3 says "Do NOT queue a paired 172 re-screen
  now. 172's question has no consumer" — and the 187 spec, written
  after 187 closed without a located finding, overrides that deferral:
  the re-run is owed before any position-gated mixer is designed, and
  187's close is the trigger. The design brief for this batch (Q-design-188)
  repeats the instruction: spec and queue the re-run, or record clearly
  why the instrument cannot resolve it. The instrument analysis is in
  the design report (candidates/188-design-report.md): it CAN resolve
  it, with one pre-registered failure mode (paired per-seed shares still
  disagreeing by > 0.30 → unresolvable at 2 seeds, PROTOCOL-174 §3
  honest limit). This spec carries that branch in its verdict rule.
- **What it would fail at.** If the paired per-seed late-half shares
  still disagree by > 0.30, or the paired SE of the mean (c)-vs-(d)
  bucket gap does not tighten below the unpaired SE, the instrument did
  not tighten on this question — record "the positional question is
  unresolvable at two seeds even paired; init×mechanism interaction
  dominates" and close the position-gated mixer line as unresolvable,
  not as open. No more seeds are owed without a new argument
  (PROTOCOL-174 §4).

## What it would fail at (172's branches, now on paired means)

- **The positional shape (LOCATED, positional).** Paired-mean
  late-half share ≥ 0.60 AND paired-mean early-bucket gap ≤ 0.05 on
  (c)-vs-(d) at seq-256, with per-seed shares agreeing within 0.30 and
  the (c)-vs-(b) consistency check (late-half share ≥ 0.50, early-bucket
  gap ≤ 0.10). Record "the 168(c) seq-256 loss concentrates in positions
  128–255; the vector in pass 1 fails late in the sequence" — and the
  follow-up is a position-gated mixer on the 168(c) base with the gate
  direction the diagnostic determines, queued as the next design (not
  designed here).
- **The uniform shape (LOCATED, length).** All four paired-mean
  (c)-vs-(d) bucket gaps at seq-256 within ±0.05 of the mean bucket gap,
  AND the (c)-vs-(b) bucket gaps at seq-64 uniform within ±0.05. Record
  "the 168(c) seq-256 loss is uniform across positions; the reversal is
  a sequence-length effect" — the position-gated mixer line closes with
  a measurement (168's inference confirmed).
- **The grey-zone shape (INCONCLUSIVE).** Late-half share 0.50–0.60
  with early bucket ≤ 0.05, or the (c)-vs-(d) and (c)-vs-(b) profiles
  disagreeing beyond the consistency thresholds. Record the measured
  bucket gaps exactly; no third seed owed (156/158 precedent).
- **The instrument-did-not-tighten shape (INCONCLUSIVE, unresolvable).**
  Paired per-seed late-half shares disagree by > 0.30, or the paired SE
  of the mean (c)-vs-(d) seq-256 bucket gap is not below the unpaired SE
  computed from the 172 result JSONs. Record the paired SE against the
  unpaired SE (the 171-paired precedent: 0.0300 → 0.0062) and close the
  positional question as unresolvable at two seeds — no more seeds owed
  without a new argument.
- **The gap-did-not-reproduce shape (INCONCLUSIVE).** The paired
  two-seed-mean (c)-vs-(d) seq-256 gap reproduces below 0.05. Record
  "the 168(c)-vs-(d) seq-256 gap did not reproduce under pairing; no
  positional verdict is drawn".
- **The instrument shape (DEFERRED, not a verdict).** The bucket-mean CE
  differs from the leg's val CE by > 0.05 on any leg, or any replication
  anchor fails — the screen stops, no verdict until the discrepancy is
  explained.

## Falsifiable prediction

The paired per-seed late-half shares converge to within 0.30 of each
other (unpaired: 0.724 / 0.530, spread 0.195 — the pairing must at least
not widen this, and the 171-paired 4.9× tightening predicts a clear
narrowing), and the paired-mean profile lands in one of the two
pre-registered branches (positional or uniform), not in the grey zone.
The paired SE of the mean (c)-vs-(d) seq-256 bucket gap is reported
against the unpaired SE computed from the 172 result JSONs, so the
instrument's tightening on THIS question is measured, not assumed.

## Arms (identical to 172, only the init flag added)

- (a) matched H-Net — `train_hnet_charlm.py --stages 2`, no HGRN2
  flags. Replication anchor: 6.2737 seq-64 (800 steps) / 6.9980
  seq-256, band ±0.15 (171-paired precedent — arms shift under the new
  init by up to a seed spread; the driver adjudicates the band before
  launch, do not copy ±0.10 blindly).
- (b) 164(c) — `--hnet-hgrn2-enc-only --hnet-hgrn2-bounds
  --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
  --hnet-hgrn2-enc-loop-stack enc1`. Replication anchor: 6.1455 /
  6.4191, band ±0.15.
- (c) 168(c) — (b) flags + `--hnet-enc1-vector-mlstm
  --hnet-enc1-vector-mlstm-scope pass1`. Replication anchor: 6.0469 /
  6.5729, band ±0.15.
- (d) 168(d) — (b) flags + `--hnet-enc1-vector-mlstm
  --hnet-enc1-vector-mlstm-scope pass2`. Replication anchor: 6.0206 /
  6.4645, band ±0.15.

Every `train_hnet_charlm.py` call (legs AND H-Net smokes) passes
`--init-seed-mode name`. The flag is NOT passed to the comp101 smoke
(that trainer has no such flag), to `leak-check.py` (strict parse_args,
no such flag; causality is init-independent), or to the grad probe
(builds models directly) — the 171-paired script precedent
(Q-script-171-paired close-out). Result filenames
`cpu-screen-172-paired-*` (smokes
`cpu-screen-172-paired-{ctrl,a,b,c,d}-smoke30.json`, legs
`cpu-screen-172-paired-{a,b,c,d}-seq{64,256}-seed{0,1}.json`).

## Bars (computed per screen, protocol v2, reported not verdict-bearing)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (expected 5.7737, but (a) will shift under the new init — the bar is
  computed from the re-measured (a), never copied).
- seq-256 bar = (re-measured (a) seq-256 mean) − 0.5 (expected 6.4980
  computed, never 6.46 — the 172 bookkeeping note: 6.46 is stale).
- No PASS branch exists in the val sense — (c) and (d) fail the seq-64
  bar on their measured numbers, and no GPU proof can come out of this
  screen; the bars are reported so the screen stays comparable with
  172/171-paired, not so a pass can fire.

## Verdict rule (pre-registered)

Computed on the paired two-seed-mean bucket gaps at seq-256 (ppl gaps,
as 172 reported them), with per-seed late-half shares alongside:

- **LOCATED FINDING, positional:** paired-mean late-half share ≥ 0.60
  AND paired-mean early-bucket gap ≤ 0.05 on (c)-vs-(d) at seq-256,
  per-seed shares agree within 0.30, AND the (c)-vs-(b) consistency
  check holds (late-half share ≥ 0.50, early-bucket gap ≤ 0.10).
- **LOCATED FINDING, uniform (length):** all four paired-mean
  (c)-vs-(d) bucket gaps at seq-256 within ±0.05 of the mean bucket gap
  AND all four (c)-vs-(b) bucket gaps at seq-64 within ±0.05 of their
  mean.
- **INCONCLUSIVE (grey zone):** late-half share 0.50–0.60 with early
  bucket ≤ 0.05, or the (c)-vs-(d) and (c)-vs-(b) profiles disagreeing
  beyond the consistency thresholds. No third seed owed.
- **INCONCLUSIVE (instrument did not tighten):** paired per-seed
  late-half shares disagree by > 0.30, or the paired SE of the mean
  (c)-vs-(d) seq-256 bucket gap is not below the unpaired SE from the
  172 JSONs. Record both SEs; close the positional question as
  unresolvable at two seeds.
- **INCONCLUSIVE (gap not reproduced):** paired (c)-vs-(d) seq-256 gap
  below 0.05. No positional verdict is drawn.
- **DEFERRED:** instrument-check failure or replication-anchor failure
  — screen stops, verdict deferred, not killed.

## What would falsify it (a test that could kill it)

- Protocol: char-LM CPU screen only, protocol v2. Seq-64 legs **800
  steps**, seq-256 legs **200 steps**, batch 8 — 409,600 characters per
  leg. The screen script MUST source
  `scripts/cpu-screen/screen-protocol.sh` and run
  `screen_protocol_assert` before any leg runs, MUST use
  `$SCREEN_SEQ64_STEPS` (800) / `$SCREEN_SEQ256_STEPS` (200) /
  `$SCREEN_BATCH`, and MUST include `scripts/cpu-screen/screen-protocol.sh`
  in the launch spec's `sync_files`. The fixed 7.76 seq-64 bar is RETIRED.
- Leak gate: the gate re-runs on the instance for every arm with its
  actual flags PLUS `--init-seed-mode name` where the trainer accepts
  it (the 171-paired smoke-battery precedent — gates PASS 0.000e+00
  under common init); leaky controls must FAIL (172: leaky (c) 12.57 /
  (d) 8.76; 171-paired: leaky (c) vector 12.66, hgrn2 7.751, (d) vector
  13.06). Worst diff exactly 0.0 for every arm.
- Instrument check (mandatory, before the verdict): for every leg, the
  mean of the four equal-sized bucket CE means must equal the leg's val
  CE (val_loss, in nats — NOT perplexity) within ±0.05. Buckets computed
  over the SAME eval batches as the screen val (172's implementation,
  unchanged).
- Param check (mandatory, before the screen): (c) must equal (d)
  exactly (1,055,056 = 1,055,056); (b) 1,069,128; (a) 875,120. If
  (c) ≠ (d), the decisive comparison is confounded and the screen does
  not run. Param counts are recorded from the smoke JSONs; the common-init
  flag changes no param count (171-paired: 875,120 / 1,055,056 /
  1,183,952 / 1,184,056 unchanged).
- Replication anchors (mandatory): (a) vs 135/167 (6.9980 / 6.2737),
  (b) vs 164(c) (6.4191 / 6.1455), (c) vs 168(c) (6.5729 / 6.0469),
  (d) vs 168(d) (6.4645 / 6.0206) — all ±0.15, the 171-paired band. If
  any fails, the screen stops.
- Diagnostics (mandatory, report): per-block forget means for (b)/(c)/(d)
  at both screens (bounds floor graded on BOTH the vector gate and the
  HGRN2 λ, as 168/172 reported them); state rank (reported only — the
  rank watch is RETIRED as a design driver per 167); chunk stats
  (report only); val@100 + step-100 bucket profile at seq-256 from
  `val_bucket_ce_by_step["100"]` (172's second, earlier measurement);
  timescale signatures for (c) vs (b) and (c) vs (d) under the 159/161/164
  convention; step cost relative to (a) (bound **2.5×**, the 172
  precedent — set from the start, not relaxed mid-screen; if an arm
  measures above the bound the 163 lesson applies: re-base from the
  measurements, do not kill on the estimate).
- Screen A (seq-64, 800 steps, seeds 0+1) + Screen B (seq-256, 200
  steps, seeds 0+1): arms (a)/(b)/(c)/(d). The summary block reports the
  per-bucket gaps and late-half shares for (c)-vs-(d) and (c)-vs-(b) at
  both screens, per-seed late-half shares for (c)-vs-(d) at seq-256, the
  paired SE of the mean (c)-vs-(d) seq-256 bucket gap, the unpaired SE
  computed from the 172 result JSONs, and the pre-registered verdict
  rule above. 21 result files (5 smokes + 16 legs).

## Implementation (Q-impl-172-paired, local only — combination verification, no new code expected)

- Verify the combination, do not rebuild it: the common-init flag
  (Q-impl-common-init) and the bucket eval (Q-impl-172) both exist in
  `prototypes/torch_lab/train_hnet_charlm.py`. The impl agent runs
  `probe_172_grad.py` AND `probe_common_init.py` (or a combined probe
  modeled on both) with `--init-seed-mode name` on: (b) reproduces
  164's (c) numbers, (c)/(d) reproduce 168's (c)/(d) numbers,
  shared-param bit-identity holds across arms under pairing, leg seeds
  0/1 still differ, and the bucket instrument check passes at smoke
  scale under pairing (mean of the four bucket CE means equals the smoke
  val CE within ±0.05, both sequence lengths, as 172's probe did
  unpaired). If the two features interact (e.g. the common-init
  re-draw disturbs the bucket capture), report back before the screen —
  a diagnostic whose instrument cannot be validated under the new init
  is worse than no diagnostic (167 precedent).
- Leak gates with the flag on for every arm (171-paired smoke-battery
  precedent); leaky controls must FAIL. Smoke30s for all four arms +
  comp101 control with the flag on where accepted; record the flag-on
  smoke values (they are NEW measurements — 171-paired's flag-on smokes
  were ctrl 14.3938, (b) 13.9566, (c) 13.6507, (d) 13.3846 on the 171
  arms, not these arms; do not copy them). Flag-off smokes must still
  reproduce exactly (comp101 14.2867 / H-Net 13.9129 / (b) 13.1317 /
  (c) 13.8403 / (d) 13.0119, the 172 values) — the flag-off path is
  untouched.
- Record the unpaired SE of the (c)-vs-(d) seq-256 bucket gap computed
  from `results/cpu-screen-172-*.json` (per-seed gaps, two-seed mean,
  SE) so the screen's summary has the comparison number ready.
- No AWS touched, no screen launched. Local verification only.

## Screen script (Q-script-172-paired, local only)

Write `scripts/cpu-screen/run-172-paired-screen.sh` modeled on
`scripts/cpu-screen/run-172-screen.sh` (21 files, bucket reporting,
instrument check, replication anchors) + `run-171-paired-screen.sh`
(`--init-seed-mode name` on every `train_hnet_charlm.py` call via
`$INITFLAG`, NOT on the comp101 smoke / leak-check / probe; H-Net smoke
asserts use the flag-on values from Q-impl-172-paired; `init_seed_mode
== "name"` asserted on every H-Net smoke/leg JSON + a summary-block
audit; protocol-v2 assert, NOT v3; replication anchors ±0.15; summary
prints paired (c)-vs-(d) seq-256 bucket gaps per seed + mean + paired SE
vs the unpaired SE + the verdict rule above). Verify: `bash -n` clean,
the summary-block Python compiles, the v2 assert passes when sourced,
the summary runs end-to-end on a synthetic 21-file fixture (positional
branch fires on a widened-gap fixture; the audit aborts on a flag-less
file). Do NOT launch anything (the driver dispatches Q-screen-172-paired
separately after verification). Local only, no AWS touched.

## Screen (Q-screen-172-paired)

Fire-and-forget via `run-172-paired-screen.sh`, standard launcher
(Dec 8 singleton guard in the launch path). GATED on Q-impl-172-paired
AND Q-script-172-paired being driver-verified DONE (170 precedent).
Launcher note (171-paired lesson, already fixed — do not re-fix): the
launcher accepts string candidates (`[A-Za-z0-9-]+` validation), so
candidate `172-paired` passes validation and the manifest builder falls
back to the string; the launch spec's `sync_files` MUST include
`scripts/cpu-screen/screen-protocol.sh` plus `train_hnet_charlm.py`
(the file both features live in) and `probe_172_grad.py` /
`probe_common_init.py`. Disk pre-check (171-paired lesson — the launcher
aborts if < 500MB free on /). 21 files, ~2.0–2.3h, ~$1.31 est. Budget
check at dispatch: spent ~$66.59, projected total ~$67.90 — well under
the $200 cap. No Kaggle.

## Sources

- Candidate 172 screen (this run, Dec 5): INCONCLUSIVE, grey zone —
  bucket gaps [0.0987, 0.0940, 0.1469, 0.0908], late-half share 0.552,
  early bucket 0.0987; per-seed shares [0.724, 0.530]. Full spec:
  `candidates/172-position-resolved-val-diagnostic.md`.
- PROTOCOL-174-common-init.md §2 (remaining spread is init noise),
  §3 (decision to build pairing; honest limits; "Do NOT queue a paired
  172 re-screen now" — superseded by the 187 trigger, see above), §4
  (pre-registered paired verdict rule — adapted here for bucket gaps),
  §5–§6 (implementation shape; probe results).
- Q-screen-171-paired close-out (LESSONS.md, Dec 6): paired SE 0.0062
  vs unpaired 0.0300 (4.9× tightening); paired gap 0.0808 < 0.10 →
  KILLED as sub-threshold; repair claim + decloop line closed on the
  168(c) base. The instrument worked on the gap question; this re-run
  is its first use on a profile question.
- Candidate 187 screen (Dec 8): KILLED, retrieval axis closed in both
  positions; the spec's follow-up trigger for this re-run.

## Implementation / verification (Dec 8, 2026 — Q-impl-172-paired, local only)

Combination verified — the two features coexist, no interaction found,
no STOP condition fired. Full record: `logs/impl-172-paired.md`.
No trainer code was written or changed; one new probe file only,
`prototypes/torch_lab/probe_172_paired_grad.py`. No AWS touched, no
screen launched.

- **Probes.** `probe_172_grad.py` **PROBE PASS** (flag-off reproductions
  exact: (b) 5-step loss 11.129 -> 6.647, (c) 11.552 -> 7.498,
  (d) 11.373 -> 6.504; instrument check (c) seq-64 eval CE 6.8008 vs
  bucket mean 6.8008, (d) seq-256 6.2731 vs 6.2732).
  `probe_common_init.py` **PROBE PASS** (171 arms, instrument re-run).
  `probe_172_paired_grad.py` (combined, 172 arms under pairing)
  **PROBE PASS**: param counts unchanged under pairing (875,120 /
  1,069,128 / 1,055,056 / 1,055,056, (c) == (d)); shared-param
  bit-identity holds across all six arm pairs at leg seed 0 except
  the documented fgate.bias collisions (deviation (a)); leg seeds 0/1
  differ on exactly the redrawn params ((b): 214 differ, 98 identical);
  re-apply at seed 0 is bit-identical; deliberate inits preserved
  (differing set == expected redrawn set, 214); R=1 structural
  identities hold under pairing ((c) R=1 is 167's flat vector arm,
  (d) R=1 is 164's (b), both 0.000e+00); leak gate under pairing passes
  at exactly 0.0 on all four arms, leaky controls fail ((c) 11.42,
  (d) 10.11); grad probe under pairing trains ((c) 5-step loss
  11.438 -> 7.524, (d) 10.994 -> 6.695, mixer grads 24/24 nonzero,
  super-chunks 56.88 / 46.62); bucket instrument check under pairing
  passes at both sequence lengths ((c) seq-64 eval CE 6.9662 vs bucket
  mean 6.9662, (d) seq-256 6.2087 vs 6.2087 — diff 0.0000 both).
- **Leak gates** (`scripts/leak-check.py`, no flag — strict parse_args,
  causality is init-independent; flag-on gate is the combined probe's
  in-process check above). All four arms PASS, worst diff exactly 0.0.
  Leaky controls FAIL at the 172 reference values exactly: (c) 12.57,
  (d) 8.76.
- **Smoke30s** (`results/verify-172-paired-*-smoke30.json`, d=64, batch 8,
  30 steps, seq-64, seed 0). Instrument check passes on all 8 H-Net
  smokes, flag-off and flag-on (bucket-mean vs eval CE diffs <= 3e-05).
  Flag-off reproduces the 172 values exactly at the screen's 3-thread
  setting: ctrl 14.2867, (a) 13.9129, (b) 13.1317, (c) 13.8403,
  (d) 13.0119 (deviation (b) — the 4-thread modes). Flag-on values are
  NEW measurements (seed 0, 3-thread screen reference; 4-thread in
  parentheses): (a) **14.3938** (14.3938 — reproduces 171-paired's
  flag-on H-Net control exactly and is thread-stable; the screen
  script asserts this one at ±0.01), (b) **13.1713** (13.2858),
  (c) **13.9566** (13.9788), (d) **12.7010** (12.7000). Arm flag-on
  smokes are recorded, not asserted (171-paired precedent — thread
  count moves them by ~0.05–0.11). Step costs vs (a)-on at 3 threads:
  (b) 2.17×, (c) 2.04×, (d) 1.99× — inside the 2.5× bound.
  `init_seed_mode` is recorded in every H-Net smoke JSON.
- **Unpaired SE of the (c)-vs-(d) seq-256 bucket gap**, from
  `results/cpu-screen-172-{c,d}-seq256-seed{0,1}.json` (per-seed mean
  gaps, SE = sd/√2): **0.0831 ppl** (per-seed mean gaps 0.0249 / 0.1910,
  two-seed mean 0.1079) and **0.0127 nats** (per-seed 0.0039 / 0.0293,
  mean 0.0166). Cross-check: two-seed-mean per-bucket ppl gaps
  [0.0987, 0.0940, 0.1469, 0.0908] and per-seed late-half shares
  [0.724, 0.530] reproduce the spec exactly. The screen's summary
  compares the paired SE against 0.0831 ppl / 0.0127 nats.

### Spec deviations

- (a) **Shared-param bit-identity is scoped to semantically-shared
  parameters.** `encoder1.{0,1}.mixer.cell.fgate.bias` and
  `encoder_loop2.{0,1}.mixer.cell.fgate.bias` denote the MLSTMCell's
  deliberate linspace bias [3, 4, 5, 6] on a vector block and the
  HGRN2Cell's redrawn random bias on an HGRN2 block — different
  parameters sharing a dotted name. The combined probe asserts the
  collision set is exactly those four names and that exactly one side
  is the linspace on each; (c)-vs-(d) is 288/292 bit-identical, the 4
  exceptions being the swapped mechanism blocks themselves. No init
  scheme can pair a vector mixer against an HGRN2 mixer; the pairing
  cancels noise on everything that can be shared. 171-paired
  precedent: the widened mlp.2 biases were excluded the same way.
  `_apply_common_init` untouched.
- (b) **Flag-off smoke values are thread-count modes.** At the default
  4 threads the (b)/(c)/(d) smokes land on 13.0803 / 13.8116 / 13.0280
  (the 168 values / the (b) bimodal alternate), bit-identical across a
  re-run; at the screen's 3-thread setting they reproduce the 172
  values exactly (13.1317 / 13.8403 / 13.0119). The probe is the exact
  reproduction and passed with exact numbers. No trainer change.
- (c) **(c) vecgate graded at smoke scale under pairing**
  ([0.9647, 0.9777] at 3 threads) where flag-off flips ([0.9818,
  0.9464]) — smoke-scale observation only, same class as 172
  deviation (c); the screen reads the 200/800-step gate means as
  recorded.

## Result (fill in only after running it)
