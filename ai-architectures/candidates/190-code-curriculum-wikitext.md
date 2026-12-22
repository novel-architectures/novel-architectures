# Candidate 190 — Code as a curriculum phase: code pretrain → WikiText fine-tune, evaluated on WikiText

> Design batch 189, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (189 dose, 190 curriculum) — see
> candidates/189-design-report.md for why the second hypothesis
> survives scrutiny this time. Big-idea round continues (Thomas,
> Dec 7): whole new architectures, not tweaks — and the one axis with
> unmeasured ground under it is still the data domain, not another
> architecture piece (175: "The data domain is the only axis with
> unmeasured ground under it"; 188 located the transfer gap for
> interleaving, this batch measures whether phasing it keeps the gain).

## Name

Code as a curriculum phase on the 169(c) stack: pretrain on Python
code alone, then fine-tune on WikiText alone, evaluated on WikiText —
does a concentrated code phase teach long-range structure that
survives the WikiText phase, and does it beat the 50/50 interleave
188 measured?

## Core mechanism (in plain words)

188 interleaved code and WikiText in every batch and found the gain
is uniform across positions — code data helps, but not by teaching
long-range structure, at least not in interleaved form. Interleaving
has a structural weakness as a teacher: the code signal is always
diluted (half the batches) and the model never has to hold code
structure as a durable skill, because the next WikiText batch is
always coming. A curriculum phase is the opposite shape: the model
spends a whole phase on code alone, where the only way to predict
well is to hold exact long-range facts (an identifier defined far
back, a bracket opened far back), and then a whole phase on WikiText
alone, where it must keep whatever of that skill survives. If the
phase-1 skill is durable, the fine-tuned model should beat the
half-token control — and if the skill is genuinely long-range
structure, the gain should concentrate in the late position buckets,
which is exactly where 188's interleave gain did NOT concentrate.
That bucket contrast is the discriminator between the two phasings:
same token split (50/50), same base, same control — only the
ordering changes, and the bucket profile says whether the ordering
changed the mechanism.

## Why this, why now

- The counter-evidence is named first, because it is strong: 166
  measured sequential transfer at 37% efficiency same-domain
  (pretrain seq-256 → fine-tune seq-64 bought ≈ 153,600
  chars-equivalent of direct training from 409,600 pretrain chars).
  Sequential phases forget most of what the first phase taught.
  The honest prior for this candidate is weak — the curriculum
  will probably lose to the interleave, not beat it. It survives
  scrutiny anyway, for two reasons that 166 does not cover.
- First, 166's transfer was same-domain, cross-length: pretrain
  and fine-tune were the same distribution (WikiText), so the
  "transfer" it measured was about length, not content. The
  content was identical; only the window changed. This candidate's
  transfer is cross-domain, same-length: the pretrain teaches
  different content (exact long-range dependencies at high density)
  at the same window. 166 says nothing about whether code content
  survives a phase boundary — its pretrain had no new content to
  lose. The 188 spec excluded a sequential arm on the grounds that
  "sequencing is the tested form"; that exclusion conflated
  same-domain sequencing with cross-domain sequencing, and the
  distinction is the hypothesis.
- Second, the falsifier differs from 166's. 166's verdict read the
  val gap alone. This screen's verdict reads the gap AND the
  bucket profile: if the curriculum gain concentrates late (buckets
  3–4 improving relative to bucket 2 by ≥ 0.03 nats, the 176
  signature), the long-range-structure claim that 188's interleave
  failed revives in sequential form — a new mechanism finding, not
  a re-measure. If the gain is uniform like 188's, the mechanism
  claim narrows the same way and the comparison reduces to
  sequential-vs-interleave efficiency, which is itself the
  adjudication (188's gap was 0.5236; this screen's gap is the
  second number).
- The comparison that matters is (c)-vs-(d), and (d) is already
  measured: 188's (d) (WikiText-only, half tokens) is 6.7972 at
  seq-64 and 7.7921 at seq-256, and this screen re-measures it
  in-screen as its own control arm, so the curriculum gap is
  measured against the same yardstick 188 used — the two gaps are
  directly comparable across screens (0.5236 for interleave, X
  for curriculum). If X ≥ 0.62, sequential beats interleave by
  ≥ 0.10 at matched split; if X ≈ 0.52, phasing doesn't matter;
  if X ≈ 0, cross-domain sequential transfer is dead and the
  curriculum form closes alongside 166's same-domain form.
- The phase-1 diagnostic is free and informative either way: the
  code-phase val (expected between 175's full-token 4.3220/4.9041
  and worse, at half tokens) shows whether the pretrain actually
  learned code before the fine-tune starts. If phase 1 never
  learns code, a killed (c) is a pretrain failure, not a transfer
  failure — the screen records which.
- Honest expectation, stated before the screen: a PASS is
  essentially impossible. (c) sees half the WikiText tokens of
  (b) and would need the code phase to buy back ~1 ppl — more
  than any transfer in the run has ever bought (166 bought 0.24
  at seq-64; 188's interleave bought 0.52 against the control but
  still lost 0.92 to (b)). The screen's product is the
  sequential-vs-interleave adjudication and the bucket profile.
  A LOCATED FINDING on the transfer branch (with or without the
  late concentration) is the realistic good outcome; a kill closes
  the curriculum form with a measurement.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).

Phase 1 (code pretrain): the 169(c) flags on the code corpus
(`data/code-py/train.txt`, the 175 path) at the UNION vocab (1207
chars — the 188 mixed build's vocab), 400 steps at seq-64 / 100
steps at seq-256, batch 8, lr 5e-3, 204,800 code chars/leg. The
union vocab is REQUIRED, not optional: phase 2 must init from
phase 1's weights (`--init-from`, the 166 mechanism — weights only,
fresh optimizer moments), and a code-vocab-only phase-1 build
(224 chars, 1,064,111 params) cannot transfer its embedding/head
rows into a WikiText-vocab phase-2 build. Both phases use the
identical build (1,190,918 params, the 188 (c) count); the impl
agent records the flag that forces the union vocab on a code-only
leg (the 188 mixed loader builds vocab from the corpora actually
drawn from, so a new flag or vocab override is needed — the impl
names it and records it as a deviation). The 54 code-only chars'
embeddings train in phase 1; the WikiText-only chars' embeddings
stay at init through phase 1 and train in phase 2 — recorded, not
hidden.

Phase 2 (WikiText fine-tune): `--init-from` the phase-1 checkpoint
(same seed — phase-2 seed s inits from phase-1 seed s, never
cross-seed), WikiText only, 400 steps at seq-64 / 100 steps at
seq-256, batch 8, lr 5e-3, fresh optimizer moments, cosine LR and
tau schedules with T_max = phase-2 steps (the 166 precedent: the
fine-tune is a fully-decayed final model at its own T_max, so final
evals are comparable). `--save-final` writes the phase-1 checkpoint
per seed (166's mechanism).

Eval is on WikiText valid throughout the verdict legs (the run's
bar), with the 172 bucket reporting (four position buckets, same
eval batches as the screen val) on every phase-2 leg — the bucket
profile is the mechanism's falsifier, so it is mandatory, not
optional. Phase-1 legs are evaluated on code valid (diagnostic,
against 175's anchors: (d) 169(c) on code 4.3220 seq-64 / 4.9041
seq-256 at FULL tokens — phase 1 at half tokens will land worse;
record the number, do not anchor on it).

Router check (166 deviation (c), flagged prominently): the
pretrained router may chunk coarsely at fine-tune start (166's
probe showed superchunks 1.75 at probe scale vs 52.75 from
scratch, near the disconnected state 1.00; at screen scale it
stayed connected, 4.25 / 3.9). The impl's grad probe must show the
fine-tune router connected (superchunks > 1.5 at probe scale) and
the screen summary must report chunk stats for the phase-2 legs.
If a phase-2 leg's router disconnects (superchunks → ~1), the
verdict is DEFERRED (confounded by a router failure), not killed.

Causality: no model code changes — phase 1 and phase 2 are the
same build on different corpora, joined only by `--init-from`.
The leak gate still runs with the exact screen-script flags for
every arm; the leaky controls must FAIL (the gate is not blind).
The gate runs on the touched trainer (156/158 precedent). No
cross-time pooling anywhere in the design.

## Arms

- (a) matched H-Net, WikiText-only, full tokens (control, re-measured
  in this screen; anchors 6.2737 seq-64 / 6.9980 seq-256, ±0.10).
- (b) 169(c) replication, WikiText-only, full tokens (the best config;
  anchors 5.9423 seq-64 / 6.3479 seq-256, ±0.10). The (c)-vs-(b) gap is
  the practical curriculum question.
- (c) 169(c) curriculum: phase 1 code-only (400 steps seq-64 / 100
  steps seq-256, union vocab) → phase 2 WikiText-only (400 steps
  seq-64 / 100 steps seq-256, `--init-from` phase-1 checkpoint,
  fresh moments) (primary): 409,600 chars/leg total, 204,800 of
  them WikiText — the same token split as 188's (c), only the
  ordering differs. Tests whether a concentrated code phase teaches
  durable long-range structure, and whether sequential beats
  interleave at matched split.
- (d) 169(c), WikiText-only, HALF tokens (the token-matched control):
  400 steps at seq-64 / 100 steps at seq-256, batch 8 — 204,800
  chars/leg, exactly the WikiText tokens (c)'s phase 2 sees. The
  (c)-vs-(d) gap is the cross-domain sequential transfer value,
  measured instead of estimated — the same comparison 166 made
  same-domain. Expected from 188's measurement: 6.7972 seq-64 /
  7.7921 seq-256 (±0.10 — 188's values are the anchor here, since
  this arm IS 188's (d), re-measured in-screen). Token-cost
  yardstick (b)−(d): −0.8548 seq-64 / −1.4442 seq-256, measured by
  188 — the screen reports the re-measured yardstick against it
  as a sanity check.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — computed, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops. (d) must reproduce 188's (d)
  (6.7972 / 7.7921) within ±0.10 — it is the same arm, re-measured.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

- PASS: (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both bars
  (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: this branch is
  essentially impossible (see "Why this, why now") — it would need
  the code phase to buy back ~1 ppl. The screen's product is the
  sequential-vs-interleave adjudication, not a pass.
- LOCATED FINDING (sequential transfer, long-range): (c) beats (d)
  by ≥ 0.10 at seq-256 AND the bucket profile shows the
  late-bucket concentration (buckets 3–4 CE improves relative to
  bucket 2 by ≥ 0.03 nats, the 176 signature, reused) — code
  pretrain teaches durable long-range structure that survives the
  WikiText phase. This REVIVES the mechanism claim 188's interleave
  failed, in sequential form. Record the gap and the bucket profile
  exactly.
- LOCATED FINDING (sequential transfer, uniform): (c) beats (d) by
  ≥ 0.10 at seq-256 but the bucket profile is uniform (late-vs-
  bucket-2 diff < 0.03) — code pretrain helps, mechanism narrowed
  to "code data helps" (same narrowing as 188). Record which.
- LOCATED FINDING (sequential beats interleave): this screen's
  (c)-vs-(d) gap exceeds 188's 0.5236 by ≥ 0.10 at seq-256 —
  sequential beats interleave at matched token split. Cross-screen
  comparison; the gaps are the comparable quantities (both measured
  against the same (b)/(d) anchors, (d) re-measured in-screen).
  Record alongside whichever transfer branch fires.
- LOCATED FINDING (practical mixture): (c) beats (b) by ≥ 0.10 at
  either screen with ≤ 0.05 give-back at the other but fails a bar —
  the curriculum helps at matched total tokens without passing.
  Record which screen(s) it holds at.
- KILLED: (c) ties (d) (< 0.05) at both screens — cross-domain
  sequential transfer adds nothing beyond its tokens; the
  curriculum form closes (166 same-domain + this cross-domain).
  If (c) LOSES to (d) at either screen by > 0.05, the code phase
  actively hurts (the 181 shape, sequential form) — record that
  instead of a tie.
- INCONCLUSIVE: the decisive (c)-vs-(d) gap lands in the 0.05–0.10
  band at seq-256; no third seed (156/158 precedent). If the
  decisive gap is smaller than the seed spread, the paired
  re-screen (171-paired precedent, common-init pairing) is the
  resolution, not a third seed.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail, including (d) vs 188's (d) ±0.10;
phase-1 and phase-2 param counts differ (both must be 1,190,918 —
the union-vocab build); `--init-from` weight-equality fails (max
abs diff > 0 between the phase-1 checkpoint and the phase-2 init —
166's check); the fine-tune router disconnects (superchunks → ~1
in a phase-2 leg — 166 deviation (c)); the leaky control passes
the gate (blind gate); step cost > 3.0× the (a) smoke (operational
bound — the 163/183 lesson: if the instance re-measure contradicts
the bound by > 10%, re-base the bound from the instance measurement,
do not kill on the estimate); phase 2 diverges at the control lr at
smoke scale (see Implementation — no lr re-probe; diagnose, do not
re-probe endlessly); the (b)−(d) yardstick lands wildly outside
188's measured −0.8548 / −1.4442 (±0.15 band — a measurement the
screen cannot explain, record and defer, do not verdict on a broken
yardstick).

## What 166/175/188 just measured (why this is not a repeat)

- 166 transfer: sequential pretrain→fine-tune, SAME domain
  (WikiText→WikiText), cross-length, 37% efficiency. This is
  sequential pretrain→fine-tune, CROSS-domain (code→WikiText),
  same length. The transfer being measured is different in kind
  (content, not length), and the falsifier differs (bucket profile
  + the (d) half-token control at matched split, not a fine-tune
  trajectory against an 850-step arm).
- 188 interleave: same 50/50 token split, different ordering. The
  (c)-vs-(d) gaps are the comparable quantities (0.5236 for
  interleave, X for curriculum) — this screen IS the
  interleave-vs-sequence measurement at matched split.
- 175 code ordering: evaluated text-trained models ON code. This
  trains on code and evaluates ON text, as 188 did, in phases
  rather than interleaved.
- 155 repetition: same-domain duplication. Code is new information
  with new structure, not duplicated text — the 188 distinction
  stands in this phasing too.
- 181 state carryover: raw recurrent state carried across window
  boundaries actively hurt at seq-64. This candidate carries no
  state anywhere — the phases are joined by weights (`--init-from`),
  not by state. A weights transfer is not a state carry.

## NOT-included list

- No reverse curriculum (WikiText phase first, code phase last):
  the eval is on WikiText, so a code phase last would hurt WikiText
  val directly — the only sensible order is code first. Not a
  missing arm, a wrong arm.
- No block-alternating curriculum (e.g. 4 blocks of code/WikiText):
  that is interleaving at coarser granularity and confounds phase
  with interleave — the clean contrast is pure sequential vs pure
  interleave, which is what 188 measured.
- No second code phase after the WikiText phase (code→WT→code):
  same objection as the reverse curriculum — the final phase must
  be WikiText for a WikiText eval.
- No mixer swap: the HGRN2/vector mixers in 169(c) stay exactly as
  they are. The corpus changes; the model does not.
- No router change (151 closed), no global-stage change (149 closed),
  no decoder change (163/169 closed as a lever on this base).
- No optimiser change: AdamW, same betas, same weight decay, same
  cosine schedule, same lr 5e-3 as (a)/(b) in both phases. No lr
  probe — the arms run at the control lr, because the claim is
  about the *data order*, not about a new lr optimum (140/146
  precedent). Each phase's schedule scales with its own step count
  by construction (T_max = phase steps) — the protocol's own rule,
  flagged in Arms.
- No normalization change (186 closed), no copy head (184), no bidir
  (185), no VQ (183), no state carry-over (181), no aux loss (134),
  no MoE (138), no hyper-connections (125/146/152/157), no chunkwise
  TTT (148), no learned state reset (139), no ACT (137), no focal
  loss (136), no multi-horizon aux (134), no looped transformer
  (144/159).
- No dose variation inside this candidate: the split is fixed at
  50/50 (the 188 split) so the ONLY change from 188 is the
  ordering. The dose question is 189's claim; mixing dose and
  phasing in one screen would confound both.

## Implementation

No new model code expected: phase 1 is the 169(c) build on the code
corpus with the union vocab (one flag or vocab override to force
the union vocab on a code-only leg — the impl agent names it; the
188 mixed loader builds vocab from the corpora actually drawn
from, so this is the one new piece); phase 2 is `--init-from` (the
166 mechanism — weights only, fresh moments, `--save-final` on the
phase-1 checkpoint, mutually exclusive with `--resume`) + the 172
bucket reporting on every phase-2 leg (already in
`train_hnet_charlm.py` — verify it is present on both phases' paths,
do not re-derive it). New flags: the union-vocab forcing flag +
`--init-from` / `--save-final` already exist from 166 (verify, do
not re-derive). Trainer: `train_hnet_charlm.py` + CLI pass-through,
result-JSON fields (`lm_corpus`, `mix_code_frac`, `val_bucket_ce`,
`code_valid_ce`, `val_at_100`, plus phase-1 code val on the phase-1
legs). Gate: `scripts/leak-check.py` with the exact screen-script
flags for every arm — and the gate ALSO runs on the touched trainer
(156/158 precedent). Probe: `probe_190_grad.py` modeled on
`probe_166_grad.py` + `probe_188_grad.py` — (b) reproduces 169(c);
phase-1/phase-2 param counts both 1,190,918; weight-equality max
abs diff 0.0 across `--init-from`; loss continuity diff 0.0; fresh
moments; fine-tune loss falls in 5 steps (166: 6.648 → 4.030);
fine-tune router connected (superchunks > 1.5 at probe scale);
phase-1 code smoke reproduces the code-only build's smoke at the
union vocab; gate-off / loop-off ablations as in 169; leak gates
PASS, leaky controls FAIL. LR probe: none (see NOT-included list).
If phase 2 diverges at 5e-3, stop and diagnose; do not re-probe
endlessly (186 KILLED-branch precedent).

**SUMMARY-BUG WARNING (186 lesson — read before writing the screen
script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key on the
instance files — `None:.4f` raises TypeError, the summary exits 1, and
the wrapper writes a FAILED marker on an otherwise clean batch (51/51
clean streak broken on a print bug). Do NOT copy that line into
run-190-screen.sh — use `test_eval_loss` or drop the field. Audit the
summary block against the actual JSON keys before the script is
marked done.**

**SMOKE-ASSERT WARNING (188 lesson, Dec 8 ~11:02 EST — read before
writing the screen script): run-188-screen.sh used `set -uo pipefail`
with NO `-e`, so a failed smoke assert did not abort the batch — the
assert fired and the batch ran on. A smoke assert that cannot stop
the batch is a comment, not a gate. run-190-screen.sh must make smoke
asserts fatal (`set -e` or an explicit exit after the assert).**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): the mixed-loader file(s) / vocab-override file,
`train_hnet_charlm.py`, `leak-check.py`, `probe_190_grad.py`,
`run-190-screen.sh`, `screen-protocol.sh`. The screen agent
md5-verifies the full sync list on the instance before launch.

### Implementation notes (Q-impl-190 — left for the impl agent)

## Screen

`scripts/cpu-screen/run-190-screen.sh` (modeled on
run-188-screen.sh + run-166-screen.sh, standard AWS CPU-instance
fire-and-forget path): control smoke30 (comp101 perblock, must
reproduce 14.2867), H-Net smoke30 (must reproduce 13.9129), leak
gates for all four arms must PASS, leaky controls must FAIL, grad
probe + weight-equality + router-connected check + phase-1 code
smoke, (b)/(c)-phase1/(d) smoke30s (gate diagnostics present,
step-cost bound 3.0× vs the (a) smoke — the 169 precedent), then
Screen A (seq-64: (a)/(b) 800 steps, (c) phase 1 400 steps on code
+ phase 2 400 steps on WikiText, (d) 400 steps) + Screen B (seq-256:
(a)/(b) 200 steps, (c) phase 1 100 steps on code + phase 2 100 steps
on WikiText, (d) 100 steps), arms (a)/(b)/(c)/(d), seeds 0 + 1,
`--eval-every 100` (the val@100 signature for the §4 speed check),
protocol-v2 tokens-matched for (a)/(b) (409,600 chars/leg); (c)
total 409,600 chars/leg (204,800 code + 204,800 WikiText); (d)
204,800 chars/leg (the protocol-v2 assert runs for (a)/(b) ONLY;
(c)'s split and (d)'s token budget are asserted separately in the
script, and the deviation is flagged in the script header so no
later reader "fixes" it back). 25 result files (5 smokes + 20 legs:
(a) 4, (b) 4, (c) phase-1 4 + phase-2 4, (d) 4). Expected ~2h /
~$1.30–1.80 on the CPU instance (the phase-1 legs are code-eval
diagnostics; the phase-2 legs are verdict-bearing). GATED on
Q-impl-190 being driver-verified DONE (170 precedent). Launch goes
through the standard fire-and-forget launcher (the Dec 8 singleton
guard is in the launch path — the driver watches for the
"singleton check" line on this screen's launch, per the
Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if the long-range
transfer branch locates, the next question is whether the code
phase can be SHORTER (a 25% code phase — the dose and phasing
questions combined, only after each is measured alone). If (c)
ties (d), the curriculum form closes alongside 166's same-domain
form and no phasing follow-up is owed. 189 (dose) is a separate
candidate in this batch, not a follow-up to this screen.

## Sources

- Candidate 188 screen (Dec 8): mixed-corpus 50/50 LOCATED FINDING
  (transfer gap, mechanism narrowed) — (c) beats (d) by 0.5236 at
  seq-256, uniform buckets, does not hold at seq-64, loses to (b)
  by 0.92 at both screens; token-cost yardstick (b)−(d) −0.8548 /
  −1.4442; (d) 6.7972 / 7.7921. Full spec + impl notes:
  `candidates/188-mixed-corpus-wikitext-code.md`.
- Candidate 166 screen (Dec 4): seq-256 pretrain → seq-64
  fine-tune, same domain, 37% efficient; (d) tokens-matched
  850-step 6.0416; `--init-from` (weights only, fresh moments),
  `--save-final`, `--eval-at`; deviation (c) — pretrained router
  chunks coarsely at probe scale (superchunks 1.75), stays
  connected at screen scale (4.25 / 3.9).
- Candidate 175 screen (Dec 6): code-domain ordering KILLED as a
  direction, secondary LOCATED FINDING — (d) 169(c) on code beats
  (b) comp101 by 0.3616 / 0.4281 and (a) by 0.1756 / 0.6781; code
  bars 3.9976 / 5.0822; (d) 169(c) on code 4.3220 / 4.9041 at full
  tokens. Corpus path `data/code-py/{train,valid,test}.txt`,
  `--lm-data code`.
- Candidate 169 screen (Dec 5): 168(d) + deep decoder — LOCATED
  FINDING at seq-256 ((c) 6.3479 beats (b) 6.4645 by 0.1166 and (d)
  6.4568 by 0.1089, no give-back at seq-64). Best seq-64 config
  (5.9423, tied with 163(c)).
- DEEP-FORMULATIONS.md §1 (token law, α ≈ 0.22–0.28), §5 (wall
  decomposition), §6 (bar for any future mechanism).
- Candidate 181 screen (Dec 7): cross-window state carry-over
  actively hurts at seq-64 — KILLED. Weights transfer
  (`--init-from`) is not state carry; the distinction is stated
  in "What 166/175/188 just measured".

## Verdict (filled by the driver after the screen)
