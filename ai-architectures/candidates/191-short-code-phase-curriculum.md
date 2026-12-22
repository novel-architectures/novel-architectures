# Candidate 191 — Shorter code phase: 25% code / 75% WikiText, sequential curriculum

> Design batch 191, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (191 short phase, 192 self-rewrite) — see
> candidates/191-design-report.md for why the second hypothesis
> survives scrutiny this time. Big-idea round continues (Thomas,
> Dec 7): whole new architectures, not tweaks — and the live lead is
> still the data domain, not another architecture piece (190 located
> the sequential transfer gap; this batch measures whether it survives
> at half the code, and whether a verified self-rewrite phase adds to
> it).

## Name

Shorter code phase in the sequential curriculum: code pretrain on
25% of the token budget, then WikiText fine-tune on 75% — does the
0.93 transfer gap 190 measured at 50/50 survive at half the code
dose, or was the 190 advantage a 50%-dose phenomenon?

## Core mechanism (in plain words)

190 proved phasing matters at 50/50: the same tokens, ordered
code-then-WikiText instead of interleaved, transfer 0.93 ppl instead
of 0.52. But 190 changed two things at once relative to the
interleave baseline — the ordering AND the concentration (a whole
phase of pure code). This screen separates them. At 25% code the
interleave form buys ~nothing (189: 0.0566 unpaired, 189-paired:
+0.0259, tie unresolved). If the sequential form at 25% still buys
~0.9, the gain is about the phase — a concentrated code phase
teaches something durable regardless of dose, and the 190 advantage
is a phasing effect. If the sequential gap collapses to ~0.05 like
the interleave's, the gain was about the dose — 190's advantage
needs the 50% code phase, and phasing stops mattering at 25%.
Either way the screen adjudicates dose × phasing, which is the
interaction neither 188/189 (dose, interleave only) nor 190
(phasing, 50% only) could measure.

## Why this, why now

- This is 190's own pre-registered follow-up, quoted from its spec:
  "if the long-range transfer branch locates, the next question is
  whether the code phase can be SHORTER (a 25% code phase — the
  dose and phasing questions combined, only after each is measured
  alone)." The transfer branch located (uniform, 0.9322), and each
  question has now been measured alone: dose in interleave form
  (188/189/189-paired), phasing at 50% (190). The combination is
  now owed, not premature.
- The counter-evidence is named first, because it is strong: the
  interleave dose curve is brutally sub-linear — 0.5236 @ 50%,
  0.0566 @ 25% unpaired, +0.0259 @ 25% paired. If the sequential
  form follows the same shape, this screen's gap lands at ~0.05
  and the candidate is killed with a measurement. The honest prior
  is a partial retention, not a full one: a concentrated phase
  should hold up better than a diluted interleave (190's whole
  point), but halving the code phase halves the teaching signal
  too. The screen's product is the dose curve for the sequential
  form (0.9322 @ 50%, X @ 25%), whatever X turns out to be.
- The cost side of the question is already measured, so the screen
  measures only the gain side. The token-law yardstick (b)−(d) at
  75% WikiText tokens is known from 189: −0.2499 seq-64 /
  −0.5511 seq-256. The (c)-vs-(b) practical gap is therefore
  predictable in advance: (c) must beat (d) by more than ~0.55 at
  seq-256 just to tie (b). 190's (c) lost to (b) by 0.512 with a
  0.93 gap over its (d); this screen's (c) has more WikiText
  tokens than 190's (307,200 vs 204,800) and less code, so the
  (c)-vs-(b) gap is expected to narrow — the screen records it,
  but the verdict rests on (c)-vs-(d), as in 188/189/190.
- The falsifier differs from 189's in one respect that matters:
  189's verdict read the gap alone. This screen reads the gap AND
  the bucket profile, as 190 did. If the short phase's gain
  concentrates late (buckets 3–4 improving relative to bucket 2
  by ≥ 0.03 nats, the 176 signature), the long-range-structure
  claim that 188's and 190's uniform profiles both failed revives
  in short-phase form — a new mechanism finding, not a re-measure.
  If the gain is uniform like 188's and 190's, the mechanism claim
  narrows the same way and the comparison reduces to the
  dose × phasing adjudication, which is itself the product.
- Honest expectation, stated before the screen: a PASS is
  essentially impossible. (c) sees 307,200 WikiText tokens
  against (b)'s 409,600 and would need the 102,400 code chars to
  buy back the ~0.55 token-law cost PLUS 0.10 over (b) — more
  than any transfer in the run has ever bought at this dose
  (189's 25% interleave bought 0.06). The screen's product is
  the sequential dose curve and the phasing-vs-dose adjudication,
  not a pass.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).

Phase 1 (code pretrain): the 169(c) flags on the code corpus
(`data/code-py/train.txt`, the 175 path) at the UNION vocab (1207
chars — the 188 mixed build's vocab), 200 steps at seq-64 / 50
steps at seq-256, batch 8, lr 5e-3, 102,400 code chars/leg. The
union vocab is REQUIRED, not optional: phase 2 must init from
phase 1's weights (`--init-from`, the 166 mechanism — weights only,
fresh optimizer moments), and a code-vocab-only phase-1 build
(224 chars, 1,064,111 params) cannot transfer its embedding/head
rows into a WikiText-vocab phase-2 build. Both phases use the
identical build (1,190,918 params, the 188 (c) count); the impl
agent reuses the 190 union-vocab forcing flag (verify it exists,
do not re-derive it). The 54 code-only chars' embeddings train in
phase 1; the WikiText-only chars' embeddings stay at init through
phase 1 and train in phase 2 — recorded, not hidden.

Phase 2 (WikiText fine-tune): `--init-from` the phase-1 checkpoint
(same seed — phase-2 seed s inits from phase-1 seed s, never
cross-seed), WikiText only, 600 steps at seq-64 / 150 steps at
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
seq-256 at FULL tokens, and 190's phase-1 at half tokens 5.2584 /
6.6348 — phase 1 at quarter tokens will land worse still; record
the number, do not anchor on it).

Router check (166 deviation (c), flagged prominently): the
pretrained router may chunk coarsely at fine-tune start (166's
probe showed superchunks 1.75 at probe scale vs 52.75 from
scratch, near the disconnected state 1.00; at screen scale it
stayed connected, 4.25 / 3.9 in 166 and the 190 fine-tune legs
ran clean). The impl's grad probe must show the fine-tune router
connected (superchunks > 1.5 at probe scale) and the screen
summary must report chunk stats for the phase-2 legs. If a
phase-2 leg's router disconnects (superchunks → ~1), the verdict
is DEFERRED (confounded by a router failure), not killed. Note
for the probe: this phase 1 trains on half 190's code tokens, so
the router's coarse-chunking tendency at fine-tune start may be
stronger than 190's — measure it, do not assume 190's numbers.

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
- (c) 169(c) curriculum, short code phase: phase 1 code-only (200 steps
  seq-64 / 50 steps seq-256, union vocab) → phase 2 WikiText-only
  (600 steps seq-64 / 150 steps seq-256, `--init-from` phase-1
  checkpoint, fresh moments) (primary): 409,600 chars/leg total,
  102,400 of them code — the same total token budget as 190's (c),
  only the split differs (25/75 instead of 50/50). Tests whether
  the sequential transfer gain survives at half the code dose, and
  whether phasing or dose drives 190's advantage.
- (d) 169(c), WikiText-only, 307,200 chars (the token-matched control):
  600 steps at seq-64 / 150 steps at seq-256, batch 8 — exactly the
  WikiText tokens (c)'s phase 2 sees. The (c)-vs-(d) gap is the
  cross-domain sequential transfer value at 25% code, measured
  instead of estimated — the same comparison 190 made at 50%.
  Expected from 189's measurement: 6.1922 seq-64 / 6.8990 seq-256
  (±0.10 — 189's values are the anchor here, since this arm IS
  189's (d), re-measured in-screen). Token-cost yardstick (b)−(d):
  −0.2499 seq-64 / −0.5511 seq-256, measured by 189 — the screen
  reports the re-measured yardstick against it as a sanity check.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — computed, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops. (d) must reproduce 189's (d)
  (6.1922 / 6.8990) within ±0.10 — it is the same arm, re-measured.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

Decisive quantity: the (c)-vs-(d) seq-256 gap ((d) minus (c), ppl,
positive = (c) beats (d)), two-seed mean, per-seed gaps alongside.
Cross-screen comparators, all measured the same way: 190's gap
0.9322 @ 50% sequential; 188's gap 0.5236 @ 50% interleave; 189's
gap 0.0566 @ 25% interleave (unpaired) and 189-paired's +0.0259 @
25% interleave (paired).

- PASS: (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both bars
  (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: this branch is
  essentially impossible (see "Why this, why now") — it would need
  the 102,400 code chars to buy back the ~0.55 token-law cost PLUS
  0.10 over (b). The screen's product is the dose × phasing
  adjudication, not a pass.
- LOCATED FINDING (phasing dominates dose): (c) beats (d) by ≥ 0.80
  at seq-256 — the 25% code phase keeps ~all of 190's 0.9322 gain
  (within 0.13). The gain is about the concentrated phase, not the
  code token count. Record the sequential dose curve (0.9322 @ 50%,
  X @ 25%) and the implication: a still shorter code phase may
  keep working, and the curriculum's value is in the ordering.
- LOCATED FINDING (dose scales the curriculum gain): (c) beats (d)
  by 0.40–0.80 at seq-256 — partial retention. The gain scales
  with the code phase, but the sequential form still beats the
  interleave form at the same dose (189's 0.0566) by a wide margin.
  Record the dose curve; phasing and dose both matter.
- LOCATED FINDING (sequential ≈ interleave at 25%): (c) beats (d)
  by 0.15–0.40 at seq-256 — sequential still beats interleave at
  25% (0.0566/0.0259) but far below 190's 0.9322. The 190 advantage
  was mostly a 50%-dose phenomenon; phasing's edge shrinks with
  dose. Record the dose curve; no shorter-phase follow-up is owed
  (the curve is falling fast enough that a 10% phase is not worth
  measuring).
- LOCATED FINDING (sequential transfer, long-range): (c) beats (d)
  by ≥ 0.10 at seq-256 AND the bucket profile shows the
  late-bucket concentration (buckets 3–4 CE improves relative to
  bucket 2 by ≥ 0.03 nats, the 176 signature, reused) — code
  pretrain teaches durable long-range structure that survives the
  WikiText phase, in short-phase form. This REVIVES the mechanism
  claim 188's and 190's uniform profiles both failed. Record the
  gap and the bucket profile exactly. Fires alongside whichever
  dose branch above applies.
- LOCATED FINDING (practical mixture): (c) beats (b) by ≥ 0.10 at
  either screen with ≤ 0.05 give-back at the other but fails a bar —
  the short-phase curriculum helps at matched total tokens without
  passing. Record which screen(s) it holds at.
- KILLED: (c) ties (d) (< 0.05) at both screens — the 25%
  sequential code phase adds nothing beyond its tokens; the
  curriculum dose axis closes at 25% (the interleave dose axis
  already closed at 25% in 189-paired). If (c) LOSES to (d) at
  either screen by > 0.05, the short code phase actively hurts
  (the 181 shape, sequential form) — record that instead of a tie.
- INCONCLUSIVE: the decisive (c)-vs-(d) gap lands in the 0.05–0.15
  band at seq-256; no third seed (156/158 precedent). If the
  decisive gap is smaller than the seed spread, the paired
  re-screen (171-paired precedent, common-init pairing) is the
  resolution, not a third seed.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail, including (d) vs 189's (d) ±0.10;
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
189's measured −0.2499 / −0.5511 (±0.15 band — a measurement the
screen cannot explain, record and defer, do not verdict on a broken
yardstick).

## What 166/175/188/189/190 just measured (why this is not a repeat)

- 190 curriculum: same two-phase shape, 50/50 split, gap 0.9322.
  This screen changes ONLY the split (25/75) — the dose × phasing
  interaction 190's follow-up section pre-registered.
- 189 dose (interleave): same 25% code fraction, different ordering.
  The (c)-vs-(d) gaps are the comparable quantities (0.0566 /
  +0.0259 for interleave, X for curriculum) — this screen IS the
  interleave-vs-sequence measurement at the 25% dose, completing
  the 2×2 (dose {25%, 50%} × phasing {interleave, sequential}).
- 189-paired: the 25% interleave gap is measured (+0.0259) but not
  callable (SE 0.0325 misses the 0.03 call threshold by 0.0025) —
  no further re-test of the interleave dose is owed. This screen
  does not re-test it; it measures the sequential cell of the 2×2.
- 166 transfer: sequential pretrain→fine-tune, SAME domain
  (WikiText→WikiText), cross-length, 37% efficiency. This is
  sequential pretrain→fine-tune, CROSS-domain (code→WikiText),
  same length — the transfer being measured is different in kind
  (content, not length), as 190 established.
- 175 code ordering: evaluated text-trained models ON code. This
  trains on code and evaluates ON text, as 188/189/190 did, in
  phases rather than interleaved.
- 155 repetition: same-domain duplication. Code is new information
  with new structure, not duplicated text — the 188 distinction
  stands in this phasing too.
- 181 state carryover: raw recurrent state carried across window
  boundaries actively hurt at seq-64. This candidate carries no
  state anywhere — the phases are joined by weights (`--init-from`),
  not by state. A weights transfer is not a state carry.

## NOT-included list

- No 50/50 interleave re-test (188 measured it) and no 25%
  interleave re-test (189/189-paired closed it) — the interleave
  column of the 2×2 is done.
- No reverse curriculum (WikiText phase first, code phase last):
  the eval is on WikiText, so a code phase last would hurt WikiText
  val directly — the only sensible order is code first. Not a
  missing arm, a wrong arm.
- No block-alternating curriculum (e.g. 4 blocks of code/WikiText):
  that is interleaving at coarser granularity and confounds phase
  with interleave — the clean contrast is pure sequential vs pure
  interleave, which is what 188/190 measured.
- No second code phase after the WikiText phase (code→WT→code):
  same objection as the reverse curriculum — the final phase must
  be WikiText for a WikiText eval.
- No 10% code phase in this screen: if the 25% gap lands in the
  0.40–0.80 band (dose scales), a 10% follow-up is owed ONLY if
  the curve suggests it could beat (b) — at a 0.55 token-law cost
  the arithmetic says it cannot, so no 10% follow-up is
  pre-registered here (the 189 concave branch's 10% follow-up was
  for the interleave form, which is closed).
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
- No dose variation inside this candidate beyond the single 25/75
  split: mixing a second split into this screen would confound the
  dose curve. The 50% point is 190's, already measured.

## Implementation

No new model code expected: phase 1 is the 169(c) build on the code
corpus with the union vocab (the 190 union-vocab forcing flag —
verify it exists, do not re-derive it); phase 2 is `--init-from`
(the 166 mechanism — weights only, fresh moments, `--save-final`
on the phase-1 checkpoint, mutually exclusive with `--resume`) +
the 172 bucket reporting on every phase-2 leg (already in
`train_hnet_charlm.py` — verify it is present on both phases' paths,
do not re-derive it). New flags: none expected (`--init-from` /
`--save-final` already exist from 166; the union-vocab flag already
exists from 190). Trainer: `train_hnet_charlm.py` + CLI pass-through,
result-JSON fields (`lm_corpus`, `mix_code_frac`, `val_bucket_ce`,
`code_valid_ce`, `val_at_100`, plus phase-1 code val on the phase-1
legs). Gate: `scripts/leak-check.py` with the exact screen-script
flags for every arm — and the gate ALSO runs on the touched trainer
(156/158 precedent). Probe: `probe_191_grad.py` modeled on
`probe_190_grad.py` — (b) reproduces 169(c); phase-1/phase-2 param
counts both 1,190,918; weight-equality max abs diff 0.0 across
`--init-from`; loss continuity diff 0.0; fresh moments; fine-tune
loss falls in 5 steps (166: 6.648 → 4.030); fine-tune router
connected (superchunks > 1.5 at probe scale); phase-1 code smoke
reproduces 190's (c)-phase1 smoke at the union vocab (instance
value 14.5397 — see the smoke note below); gate-off / loop-off
ablations as in 169; leak gates PASS, leaky controls FAIL. LR probe:
none (see NOT-included list). If phase 2 diverges at 5e-3, stop and
diagnose; do not re-probe endlessly (186 KILLED-branch precedent).

**SMOKE NOTE (190 lesson, Dec 8 ~15:16 EST): the (c)-phase1 smoke
is NOT a new measurement — the build, corpus, and vocab are
identical to 190's phase 1 (only the phase length differs, and a
30-step smoke does not see the phase length). Assert the 190
re-based window 14.49–14.59 (instance value 14.5397 ± 0.05), do
not re-derive the window from a single local measurement.**

**SUMMARY-BUG WARNING (186 + 190 lessons — read before writing the
screen script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key —
`None:.4f` raises TypeError and the wrapper writes a FAILED marker
on a clean batch. The run-190-screen.sh summary crashed at
`{_v100:.4f}` because the 100-step seq-256 legs record
`val_at_100=None`. In THIS screen the phase-1 seq-256 legs are
50 steps — below the eval interval, so `val_at_100` is None on
those legs by construction. Rule: NEVER format a diagnostic that
can be None on a subset of legs — guard every formatted diagnostic
with a default (e.g. `f"{x:.4f}" if x is not None else "n/a"`) or
skip the field for legs whose step count is below the eval
interval. Use `test_eval_loss`, never `test_perplexity`. Audit the
summary block against the actual JSON keys before the script is
marked done.**

**SMOKE-ASSERT WARNING (188 lesson, Dec 8 ~11:02 EST — read before
writing the screen script): run-188-screen.sh used `set -uo pipefail`
with NO `-e`, so a failed smoke assert did not abort the batch — the
assert fired and the batch ran on. A smoke assert that cannot stop
the batch is a comment, not a gate. run-191-screen.sh must make smoke
asserts fatal (`set -e` or an explicit exit after the assert).**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): the mixed-loader file(s) / vocab-override file,
`train_hnet_charlm.py`, `leak-check.py`, `probe_191_grad.py`,
`run-191-screen.sh`, `screen-protocol.sh`. The screen agent
md5-verifies the full sync list on the instance before launch.

### Implementation notes (Q-impl-191 — left for the impl agent)

## Screen

`scripts/cpu-screen/run-191-screen.sh` (modeled on
run-190-screen.sh, standard AWS CPU-instance fire-and-forget path):
control smoke30 (comp101 perblock, must reproduce 14.2867), H-Net
smoke30 (must reproduce 13.9129), leak gates for all four arms must
PASS, leaky controls must FAIL, grad probe + weight-equality +
router-connected check + phase-1 code smoke (assert 14.49–14.59,
the 190 re-based window), (b)/(c)-phase1/(d) smoke30s (gate
diagnostics present, step-cost bound 3.0× vs the (a) smoke — the
169 precedent), then Screen A (seq-64: (a)/(b) 800 steps, (c) phase 1
200 steps on code + phase 2 600 steps on WikiText, (d) 600 steps) +
Screen B (seq-256: (a)/(b) 200 steps, (c) phase 1 50 steps on code
+ phase 2 150 steps on WikiText, (d) 150 steps), arms
(a)/(b)/(c)/(d), seeds 0 + 1, `--eval-every 100` (the val@100
signature for the §4 speed check — note the phase-1 seq-256 legs
are 50 steps, so no val@100 fires on those legs; the summary must
guard the None, see the warning above), protocol-v2 tokens-matched
for (a)/(b) (409,600 chars/leg); (c) total 409,600 chars/leg
(102,400 code + 307,200 WikiText); (d) 307,200 chars/leg (the
protocol-v2 assert runs for (a)/(b) ONLY; (c)'s split and (d)'s
token budget are asserted separately in the script, and the
deviation is flagged in the script header so no later reader "fixes"
it back). 25 result files (5 smokes + 20 legs: (a) 4, (b) 4, (c)
phase-1 4 + phase-2 4, (d) 4). Expected ~2h / ~$1.30–1.80 on the CPU
instance (the phase-1 legs are code-eval diagnostics; the phase-2
legs are verdict-bearing). GATED on Q-impl-191 being driver-verified
DONE (170 precedent). Launch goes through the standard fire-and-forget
launcher (the Dec 8 singleton guard is in the launch path — the
driver watches for the "singleton check" line on this screen's
launch, per the Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if the phasing-dominates
branch fires (gap ≥ 0.80), the next question is whether the code
phase can be shorter still — but the arithmetic argues against
measuring a 10% phase (the token-law cost at 90% WikiText tokens is
~0.2, and a 10% code phase would need to buy back ~0.3 over (b) to
matter; the 25% point already bounds the curve). If the gap lands
0.40–0.80, the dose curve is the product and no follow-up is owed
until a new axis opens. If (c) ties (d), the curriculum dose axis
closes at 25% alongside the interleave dose axis, and the live lead
stays 190's 50% curriculum (0.9322) as the best-known phasing, with
192's self-rewrite phase as the remaining open question on that
stack.

## Sources

- Candidate 190 screen (Dec 8): LOCATED FINDING (sequential
  transfer, uniform + sequential beats interleave) — decisive
  (c)−(d) seq-256 gap 0.9322 vs 188's 0.5236 (+0.4086) at matched
  50/50 split; phase-1 code val 5.2584 / 6.6348; (d) 6.7972 /
  7.7921. Full spec + impl notes:
  `candidates/190-code-curriculum-wikitext.md`. Its follow-up
  section pre-registers this screen ("whether the code phase can
  be SHORTER (a 25% code phase — the dose and phasing questions
  combined, only after each is measured alone)").
- Candidate 189 screen (Dec 8): INCONCLUSIVE, grey zone —
  decisive gap 0.0566 (per-seed 0.0016 / 0.1116, spread 0.110);
  dose curve 0.5236 @ 50% / 0.0566 @ 25%; (d) 6.1922 / 6.8990;
  yardstick (b)−(d) −0.2499 / −0.5511. Full spec:
  `candidates/189-mixed-corpus-dose-25.md`.
- Candidate 189-paired screen (Dec 8): INCONCLUSIVE (tie
  unresolved) — paired gap +0.0259, per-seed −0.0065 / +0.0584,
  paired SE 0.0325 ppl misses the 0.03 call threshold by 0.0025;
  instrument tightened 1.69×. No further re-test owed. Full spec:
  `candidates/189-paired-rescreen.md`.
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
  in "What 166/175/188/189/190 just measured".

## Verdict (filled by the driver after the screen)

## Result
