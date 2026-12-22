# Candidate 189 — Mixed-corpus dose: 25% code / 75% WikiText, evaluated on WikiText

> Design batch 189, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (189 dose, 190 curriculum) — see
> candidates/189-design-report.md for why the second hypothesis
> survives scrutiny this time. Big-idea round continues (Thomas,
> Dec 7): whole new architectures, not tweaks — and the one axis with
> unmeasured ground under it is still the data domain, not another
> architecture piece (175: "The data domain is the only axis with
> unmeasured ground under it"; 188 located it, this batch measures its
> shape).

## Name

Mixed-corpus training on the 169(c) stack at a 25% code dose: three
quarters of the training tokens drawn from WikiText, one quarter from
Python code, evaluated on WikiText — does the transfer gain 188
measured scale linearly with the code fraction, saturate early, or
need the full 50% dose?

## Core mechanism (in plain words)

188 measured one point on a curve: at 50% code, the mixed model beats
the half-WikiText-token control by 0.5236 ppl at seq-256. That single
point cannot say what the curve looks like — and the shape of the
curve is the whole practical question. If the gain is linear in the
code fraction, a 25% dose buys ~0.26 and no dose ever beats full
WikiText training, because the token cost of displaced WikiText
outruns the gain at every dose (the arithmetic is in "Why this, why
now"). If the gain saturates early — a small code dose teaches most
of what code has to teach — then 25% keeps most of the 0.52 while
paying roughly a third of the token cost, and a still smaller dose
might beat full WikiText outright. One screen at 25% separates those
two worlds: the (c)-vs-(d) gap at 25% is either ~0.26 (linear), ~0.40
or more (concave), or ~0 (threshold).

## Why this, why now

- 188's numbers, stated exactly: (c) 50/50 beats (d) half-token
  control by 0.5236 at seq-256 (per-seed 0.4873 / 0.5598, both seeds
  agree) but loses to (b) full WikiText by 0.9206; the token-cost
  yardstick (b)−(d) is −1.4442 at seq-256 and −0.8548 at seq-64.
  The 0.52 buys back only ~36% of the 1.44 token cost. The question
  188 left open, in its own follow-up line, is whether a smaller
  code fraction keeps the gain while paying less of the cost. This
  candidate is that question, measured at the one dose that can
  answer it.
- The dose-response arithmetic, worked out before the screen from
  188's own measurements (DEEP-FORMULATIONS §1, token law
  α ≈ 0.22–0.28, L(N) = L∞ + C·N^-α). The token cost of displacing
  a fraction f of WikiText tokens is C·N^-α·((1−f)^-α − 1). From
  188's measured cost at f = 0.5 (1.4442 at seq-256):
  C·N^-α = 1.4442 / (2^α − 1) ≈ 7.63, and the predicted cost at
  f = 0.25 is 7.63 × (0.75^-α − 1) ≈ 0.57 — robust to α across
  0.22–0.28 (0.568–0.571). At seq-64 the same arithmetic from
  0.8548 gives ≈ 0.34. So the 25% dose costs ~0.57 ppl at seq-256
  against a linear-gain prediction of 0.52 × (0.25/0.50) = 0.26.
  Linear gain vs cost: 0.26 gained, 0.57 paid — net −0.31 vs (b).
  Concave gain (keeps ≥ 0.40): net −0.17 vs (b) — still loses, but
  the trajectory points at a winning smaller dose (at f = 0.10 the
  cost is ≈ 0.20, so a concave gain of ~0.40 would net +0.20 vs
  (b), PASS territory). And the first-order ratio settles the
  linear world completely: gain ≈ 1.04·f, cost ≈ 1.91·f, ratio
  ≈ 0.54 < 1 at every f — if linear, no dose ever wins. The 25%
  point is the adjudicator for the whole mixture axis, not just a
  second data point.
- Why 25% and not 10%: at 10% the linear prediction is 0.10,
  sitting exactly on the run's 0.10 verdict threshold and inside
  seed noise — unresolvable. At 25% the three branches (linear
  ~0.26, concave ≥ 0.40, threshold ~0) are separated by ≥ 0.14,
  resolvable with two seeds (188's per-seed gaps spread 0.073, so
  the two-seed mean SE is ~0.03–0.04). 25% is the smallest dose
  whose branches separate; 10% is the follow-up if concave fires.
- Why this is NOT a 50/50 re-test: the fraction is the variable.
  188 fixed f = 0.5 and measured the gain at that point; this
  screen fixes f = 0.25 with its own matched control (d) at 75%
  WikiText tokens, so the comparison is (c)-vs-(d) at 25% against
  (c)-vs-(d) at 50% — a dose curve, not a repeat. The (d) arm is
  new (75% tokens, never measured) and the token-law yardstick is
  re-measured at the new dose, not assumed from 188.
- The seq-64 half is a second, cheaper question the same screen
  answers for free: 188's transfer did NOT hold at seq-64 ((c)
  lost to (d) by 0.0695, seeds disagreeing). If the 25% arm's
  (c)-vs-(d) gap flips positive at seq-64, the transfer is
  dose-dependent there too — a smaller dose holds at short context
  where 50% didn't. Recorded as a secondary observation, not a
  verdict branch.
- Honest expectation, stated before the screen: a PASS is
  essentially impossible. Even the concave branch nets −0.17 vs
  (b) at seq-256, and PASS needs (c) to beat (b) by ≥ 0.10 at
  both screens. The screen's product is the dose-response shape —
  the number that decides whether any mixture can ever win. A
  concave LOCATED FINDING is the realistic good outcome; a linear
  finding closes the mixture axis as a practical question with a
  measurement instead of an assumption.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`)
+ the 188 mixed-corpus loader (`--lm-data mixed
--mix-code-frac 0.25 --code-cross-eval`), no new model code expected.
The impl agent verifies the (b) smoke reproduces the
driver-verified 169(c) values before adding anything (the 169
precedent), and verifies the frac=0.25 loader draws 2 code rows per
8-row batch (n_code = round(8 × 0.25) = 2) — recorded in the grad
probe, same discipline as 188's frac=0 bit-identity check.

The mixed corpus is the 188 data path, unchanged: union vocabulary
1207 chars (WikiText 1153 + code 224, overlap 170, code-only 54),
step-seeded batching (PROTOCOL-174 §2 — same step draws the same
mixed batch across leg seeds and across arms that share the mixture),
mixture fraction fixed per leg (0.25 for arm (c)), not annealed and
not scheduled — a schedule would confound the dose question with a
curriculum question (190 tests phasing separately).

Fairness checks (the 140/146 pattern, inherited from 188): with the
mixture fraction set to 0 the mixed trainer must reproduce (b)
bit-identically; with fraction set to 1 it must reproduce a
code-only build's smoke. If frac=0 does not reproduce (b), the mixed
loader changed the training path somewhere and the impl reports
back before the screen.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the bucket profile is recorded for the
dose comparison (188's gain was uniform; if the 25% gain
concentrates late, that is a new mechanism observation, not the
verdict). Secondary cross-eval (recorded, not verdict-bearing):
arms (c) and (d) are also evaluated on code valid at both sequence
lengths, against 188's anchors ((c) code_valid_ce 1.7583/1.7668 at
seq-256 vs (d)'s 4.8817/5.0441 — the 25% model should land between
them).

Causality: the corpus change touches no model computation — no new
flag that alters the forward pass, no cross-time pooling, no
normalisation change. The leak gate still runs with the exact
screen-script flags for every arm; the leaky controls must FAIL (the
gate is not blind). The gate runs on the mixed trainer too (touched
trainer, 156/158 precedent).

## Arms

- (a) matched H-Net, WikiText-only, full tokens (control, re-measured
  in this screen; anchors 6.2737 seq-64 / 6.9980 seq-256, ±0.10).
- (b) 169(c) replication, WikiText-only, full tokens (the best config;
  anchors 5.9423 seq-64 / 6.3479 seq-256, ±0.10). The (c)-vs-(b) gap is
  the practical mixture question at this dose.
- (c) 169(c) + mixed corpus, 25% code / 75% WikiText, full total tokens
  (primary): 409,600 chars/leg, 307,200 of them WikiText. Tests the
  dose-response shape: linear (~0.26), concave (≥ 0.40), or
  threshold (~0).
- (d) 169(c), WikiText-only, 75% tokens (the dose-matched control):
  600 steps at seq-64 / 150 steps at seq-256, batch 8 — 307,200
  chars/leg, exactly the WikiText tokens (c) sees. The (c)-vs-(d) gap
  is the transfer gain at 25% dose, measured instead of estimated.
  Schedule note (173 correction, flagged prominently): (d)'s cosine LR
  and tau schedules scale with its own total steps (T_max = 600/150),
  so (d) is a fully-decayed final model like (b)/(c) at their own
  T_max — final evals are comparable, mid-run evals across T_max are
  not, and no verdict reads a mid-run (d) number. Token-law
  prediction for the (b)−(d) yardstick: ≈ 0.34 at seq-64 /
  ≈ 0.57 at seq-256 (worked out above from 188's measured 0.8548 /
  1.4442); the screen reports the measured yardstick against this
  prediction as a sanity check on the token law itself, not as an
  anchor.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — computed, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops. (d) has no fixed anchor — its
  numbers are new measurements; the screen reports the (b)−(d) gap
  against the token-law prediction (≈ 0.34 / ≈ 0.57) as a sanity
  check, not as an anchor.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

- PASS: (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both bars
  (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: this branch is
  essentially impossible (see "Why this, why now") — it would need
  a gain above 188's 50% gain at half the dose, i.e. a non-monotone
  dose-response. The screen's product is the dose-response shape,
  not a pass.
- LOCATED FINDING (dose-response, concave): (c) beats (d) by ≥ 0.40
  at seq-256 — keeps ≥ ~75% of 188's 0.5236 at half the dose. The
  transfer gain saturates early; record the dose curve (0.5236 @
  50%, X @ 25%) and the implication: a still smaller dose may win
  vs (b) (at f = 0.10 the token cost is ≈ 0.20, so a concave gain
  near 0.40 would net ≈ +0.20 vs (b)). Follow-up owed: a 10%
  dose screen, not a GPU proof.
- LOCATED FINDING (dose-response, linear): (c) beats (d) by 0.15–
  0.40 at seq-256 — consistent with the linear prediction (0.26).
  The mixture axis closes as a practical question: gain/cost ≈
  0.54 < 1 at every dose (first-order arithmetic in "Why this,
  why now"), so no dose beats full WikiText training. Record the
  dose curve and the ratio; no smaller-dose follow-up is owed.
- LOCATED FINDING (practical mixture): (c) beats (b) by ≥ 0.10 at
  either screen with ≤ 0.05 give-back at the other but fails a bar —
  the mixture helps at matched total tokens without passing. Record
  which screen(s) it holds at.
- KILLED: (c) ties (d) (< 0.05) at both screens — 25% code adds
  nothing beyond its tokens; the dose-response is a threshold (the
  gain needs the 50% dose) or 188's gain was a dose artifact. If
  (c) LOSES to (d) at either screen by > 0.05, code data at 25%
  actively hurts — record that instead of a tie. Either way the
  mixture axis closes for WikiText val.
- INCONCLUSIVE: the decisive (c)-vs-(d) gap lands in the 0.05–0.15
  band at seq-256; no third seed (156/158 precedent). The band is
  widened from the usual 0.05–0.10 because the linear prediction
  itself carries ±0.05 measurement uncertainty from 188's
  per-seed spread (0.4873 / 0.5598). If the decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed.

Secondary observation (recorded, not verdict-bearing): if the
(c)-vs-(d) gap at seq-64 is ≥ 0.10 positive while 188's was −0.0695,
the transfer holds at short context at the smaller dose — a
dose-dependent seq-64 effect, worth one line in the verdict.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail; frac=0 does not reproduce (b)
bit-identically; the frac=0.25 batch-composition check fails (not
2 code rows per 8-row batch); the leaky control passes the gate
(blind gate); step cost > 3.0× the (a) smoke (operational bound —
the 163/183 lesson: if the instance re-measure contradicts the
bound by > 10%, re-base the bound from the instance measurement,
do not kill on the estimate); an arm diverges at the control lr at
smoke scale (see Implementation — no lr re-probe; diagnose, do not
re-probe endlessly); the (b)−(d) gap lands wildly outside the
token-law sanity band (predicted ≈ 0.34 / ≈ 0.57; operational band
0.0–1.0 seq-64 / 0.2–1.0 seq-256 — a measurement the screen cannot
explain, record and defer, do not verdict on a broken yardstick).

## What 188 just measured (why this is not a repeat)

- 188 measured ONE dose (50/50) and located a transfer gap with a
  narrowed mechanism ("code data helps", uniform buckets, long-
  sequence-only). This screen measures a SECOND dose (25/75) with
  its own matched control — the dose-response shape is the claim,
  and one point cannot make a shape.
- 166 transfer: sequential pretrain→fine-tune, same domain, 37%
  efficiency. This is interleaved cross-domain training at a new
  dose — a different claim with a different falsifier (the (d)
  75%-token control, not a fine-tune trajectory). 190 tests the
  sequential form separately; the two screens must not be conflated.
- 155 repetition: same-domain duplication. Code is new information
  with new structure, not duplicated text — the 188 distinction
  stands at this dose too.
- 175 code ordering: evaluated text-trained models ON code. This
  trains on code (+text) and evaluates ON text, as 188 did, at a
  new fraction.

## NOT-included list

- No 50/50 re-test: 188 measured it; re-running it is a repeat.
- No 10% dose in this screen: the linear prediction (0.10) sits on
  the verdict threshold and inside seed noise — unresolvable as a
  primary arm. 10% is the follow-up if concave fires, not a
  parallel arm.
- No 75% code dose: the token cost explodes in the wrong direction
  (cost at f = 0.75 is ≈ 1.9× the 50% cost by the same token-law
  arithmetic) while the gain can only saturate — if 25% is
  concave the follow-up goes DOWN in dose, not up.
- No mixer swap: the HGRN2/vector mixers in 169(c) stay exactly as
  they are. The corpus changes; the model does not.
- No router change (151 closed), no global-stage change (149 closed),
  no decoder change (163/169 closed as a lever on this base).
- No optimiser change: AdamW, same betas, same weight decay, same
  cosine schedule, same lr 5e-3 as (a)/(b). No lr probe — the arms run
  at the control lr, because the claim is about the *data*, not about
  a new lr optimum (140/146 precedent: added paths run at the control
  lr). The (d) arm's schedule scales with its own step count by
  construction (T_max = steps) — that is the protocol's own rule, not
  a new lr choice, and it is flagged in Arms.
- No normalization change (186 closed), no copy head (184), no bidir
  (185), no VQ (183), no state carry-over (181), no aux loss (134),
  no MoE (138), no hyper-connections (125/146/152/157), no chunkwise
  TTT (148), no learned state reset (139), no ACT (137), no focal
  loss (136), no multi-horizon aux (134), no looped transformer
  (144/159).
- No mixture-fraction sweep in one screen: only 25/75 is tested
  against 188's 50/50. A sweep would halve the signal per arm and
  needs the arms this screen already carries; the dose curve is
  built one point per screen, as 188 did.
- No sequential-transfer arm in THIS candidate: that is 190's claim
  (code pretrain → WikiText fine-tune), tested separately so the
  dose question and the phasing question do not confound each other.

## Implementation

One data-path change, no new model code expected: the 188 mixed-corpus
loader (`--lm-data mixed`, `prototypes/torch_lab/train.py`
`MixedCharLM`, `--mix-code-frac` flag) at frac 0.25, plus the 172
bucket reporting on every leg (already in `train_hnet_charlm.py` —
verify it is present on the mixed path, do not re-derive it), plus
the code-valid cross-eval for (c)/(d) (188 impl notes). New flags:
none expected — the impl agent records if any are needed. Wiring:
the mixed loader feeds the existing `CharLM.batch` discipline (fresh
generator per call, seeded by step only — PROTOCOL-174 §2). Trainer:
`train_hnet_charlm.py` + CLI pass-through, result-JSON fields
(`lm_corpus`, `mix_code_frac`, `val_bucket_ce`, `code_valid_ce` for
the cross-eval, `val_at_100`). Gate: `scripts/leak-check.py` with the
exact screen-script flags for every arm — and the gate ALSO runs on
the mixed trainer (touched trainer, 156/158 precedent). Probe:
`probe_189_grad.py` modeled on `probe_188_grad.py` — (b) reproduces
169(c), frac=0 bit-identical to (b), frac=0.25 batch composition
(2 code rows / 6 WikiText rows per 8-row batch, same step → same
batch across leg seeds), frac=1 reproduces the code-only build's
smoke, gate-off / loop-off ablations as in 169, leak gates PASS,
leaky controls FAIL. LR probe: none (see NOT-included list). If a
(c) smoke diverges at 5e-3, stop and diagnose; do not re-probe
endlessly (186 KILLED-branch precedent).

**SUMMARY-BUG WARNING (186 lesson — read before writing the screen
script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key on the
instance files — `None:.4f` raises TypeError, the summary exits 1, and
the wrapper writes a FAILED marker on an otherwise clean batch (51/51
clean streak broken on a print bug). Do NOT copy that line into
run-189-screen.sh — use `test_eval_loss` or drop the field. Audit the
summary block against the actual JSON keys before the script is
marked done.**

**SMOKE-ASSERT WARNING (188 lesson, Dec 8 ~11:02 EST — read before
writing the screen script): run-188-screen.sh used `set -uo pipefail`
with NO `-e`, so a failed smoke assert did not abort the batch — the
assert fired and the batch ran on. A smoke assert that cannot stop
the batch is a comment, not a gate. run-189-screen.sh must make smoke
asserts fatal (`set -e` or an explicit exit after the assert).**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): the mixed-loader file(s), `train_hnet_charlm.py`,
`leak-check.py`, `probe_189_grad.py`, `run-189-screen.sh`,
`screen-protocol.sh`. The screen agent md5-verifies the full sync
list on the instance before launch.

### Implementation notes (Q-impl-189 — left for the impl agent)

Q-impl-189 DONE, Dec 8, 2026 (local only). Full progress record:
`logs/impl-189.md`. No new model code: the 188 mixed loader is
already frac-generic, so frac 0.25 is a flag value, not a code
change — the probe, gates, and smokes below are the verification.
Files: `prototypes/torch_lab/probe_189_grad.py` (new),
`scripts/cpu-screen/run-189-screen.sh` (new, 711 lines). No changes
to `train.py`, `train_hnet_charlm.py`, `tasks.py`, or
`leak-check.py`.

- Grad probe (`logs/probe-189-grad.log`, exit 0): (b) reproduces
  169(c) (params 1,183,952; 5-step loss 11.392 → 6.609); frac=0
  bit-identical to (b) (init logit diff 0.000e+00, 5-step loss
  agrees to < 1e-9); frac=1 reproduces the code-only build
  (params 1,064,111; 5-step loss 10.608 → 5.750); mixed (c) at
  frac 0.25 params 1,190,918 (= 1,183,952 + 54 × 129), bounds
  [0.0, 0.18, 0.36, 0.54], loop-off ablation bit-identical to its
  base, second decoder pass contributes to every pass-1 decoder
  block's gradient, 5-step loss 10.500 → 6.773 (NEW — no prior
  25% mixed number), superchunks 44.38; batch discipline holds
  (same step → same batch, rows 0–5 WikiText / 6–7 code — the
  spec's n_code = round(8 × 0.25) = 2 check); cross-eval drop
  rule correct both ways ((c) 0.0 dropped, (b) 0.0250).
- Leak gates PASS 0.000e+00 all four arms (logs `leak-189-*.log`,
  (c) at vocab 1207). Leaky controls FAIL, gate not blind: (b)
  8.692, (c) 9.289 (vocab 1207), (d) 8.692, (c)+hgrn2-leaky 12.19
  — identical to 188's values, as expected (the model is
  unchanged; frac does not touch the gate).
- Smoke30s (3 threads, `results/cpu-screen-189-*-smoke30.json`):
  ctrl 14.2867 exact, H-Net ctrl 13.9129 exact (0.475 s/step),
  (b) 12.9701 (inside the 12.94–13.03 window), (c) frac 0.25
  **14.7083** NEW (window 14.66–14.76 in the script;
  code_valid_ce 3.0256, dropped 0.0; buckets [2.7402, 2.6001,
  2.7351, 2.6782]; vecgate_l2 [0.9591, 0.9848], rank 2.5839),
  (d) 12.9701 = (b) exactly (code_valid_ce 4.6746, dropped
  0.0250). frac=0 smoke 12.9701 = (b) exactly; frac=1 smoke
  14.4691 = the 175 (d) code smoke exactly
  (`results/verify-189-frac0/fac1-smoke30.json`).
- Step-cost bound: (c) 1.064 s/step / H-Net control 0.475 s/step
  = **2.24×** < 3.0×. If the instance re-measure contradicts the
  bound by > 10%, re-base from the instance measurement
  (163/183 lesson).
- Screen script verified: `bash -n` clean; summary runs end-to-end
  on a synthetic 21-file fixture (exit 0, 59 lines — concave
  branch +0.45 exercised, yardstick sane, secondary observation
  fired; broken-yardstick variant prints BOTH STOP/DEFER lines);
  (d) 75%-token budget assert passes at exactly 307,200 chars and
  fails on a tampered leg; the (c) smoke assert is FATAL under
  `set -euo pipefail` (bad value 16.5 aborts exit 1, good value
  14.7083 passes) — the 188 smoke-assert bug is fixed, with the
  leaky-control `|| true` and run_189h `|| rc=$?` exceptions
  documented as deviation (7) in the script header. No
  `test_perplexity` formatting in the script body (186 lesson).

Deviations (numbered, full text in `logs/impl-189.md`):
1. (b) smoke at default threads is 12.9701 this round, not the
   driver-verified 12.9853 (0.0152 below, inside the window;
   probe 5-step exact reproduction is the bit-level evidence —
   thread noise, recorded not chased).
2. No trainer/loader/gate code changed for 189 (188 loader
   already frac-generic); only the probe and screen script are
   new. The script's SYNC list still names the full 188 set.
3. (c) smoke 14.7083 is a NEW measurement at the new dose
   (between (b) 12.9701 and 188's 50% (c) 16.0887).
4. (d) 75%-token arm asserted separately from the protocol-v2
   assert (spec-directed).
5. Summary uses `test_eval_loss`, never `test_perplexity`.
6. Smoke asserts are fatal (`set -euo pipefail`) — the 188 fix.
7. COLLECT WARNING (187 lesson): the five local smokes share
   the instance filenames (`cpu-screen-189-*-smoke30.json`), so
   the driver must FORCE-COPY the instance smokes over them at
   collect time — collect skips existing files, and the local
   values (ctrl 14.2867, hnet 13.9129, (b) 12.9701, (c) 14.7083,
   (d) 12.9701) must not be counted as instance values.

No STOP condition hit. Screen unblocked for Q-screen-189 once
driver-verified DONE.

## Screen

`scripts/cpu-screen/run-189-screen.sh` (modeled on
run-188-screen.sh, standard AWS CPU-instance fire-and-forget path):
control smoke30 (comp101 perblock, must reproduce 14.2867), H-Net
smoke30 (must reproduce 13.9129), leak gates for all four arms must
PASS, leaky controls must FAIL, grad probe + frac=0 bit-identity +
frac=0.25 batch-composition check + frac=1 sanity, (b)/(c)/(d)
smoke30s (gate diagnostics present, step-cost bound 3.0× vs the (a)
smoke — the 169 precedent), then Screen A (seq-64, 800 steps for
(a)/(b)/(c), 600 steps for (d)) + Screen B (seq-256, 200 steps for
(a)/(b)/(c), 150 steps for (d)), arms (a)/(b)/(c)/(d), seeds 0 + 1,
`--eval-every 100` (the val@100 signature for the §4 speed check),
protocol-v2 tokens-matched for (a)/(b)/(c) (409,600 chars/leg) and
75%-tokens for (d) (307,200 chars/leg — the protocol-v2 assert runs
for (a)/(b)/(c) ONLY; (d)'s token budget is asserted separately in
the script, and the deviation is flagged in the script header so no
later reader "fixes" it back). 21 result files (5 smokes + 16 legs).
Expected ~1.8h / ~$1.20–1.70 on the CPU instance (the (d) legs are
three-quarter length). GATED on Q-impl-189 being driver-verified
DONE (170 precedent). Launch goes through the standard
fire-and-forget launcher (the Dec 8 singleton guard is in the launch
path — the driver watches for the "singleton check" line on this
screen's launch, per the Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if the concave branch
locates, the 10% dose screen is the next question (predicted token
cost ≈ 0.20, concave gain ≈ 0.40 → net ≈ +0.20 vs (b), PASS
territory). If the linear branch locates, the mixture axis closes
as a practical question — no smaller-dose follow-up is owed. If (c)
ties (d), the data-mixture axis closes for WikiText val. 190
(curriculum) is a separate candidate in this batch, not a follow-up
to this screen.

## Sources

- Candidate 188 screen (Dec 8): mixed-corpus 50/50 LOCATED FINDING
  (transfer gap, mechanism narrowed) — (c) beats (d) by 0.5236 at
  seq-256, uniform buckets, does not hold at seq-64, loses to (b)
  by 0.92 at both screens; token-cost yardstick (b)−(d) −0.8548 /
  −1.4442. Full spec + impl notes:
  `candidates/188-mixed-corpus-wikitext-code.md`.
- Candidate 175 screen (Dec 6): code-domain ordering KILLED as a
  direction, secondary LOCATED FINDING — (d) 169(c) on code beats
  (b) comp101 by 0.3616 / 0.4281 and (a) by 0.1756 / 0.6781; code
  bars 3.9976 / 5.0822. Corpus path `data/code-py/{train,valid,
  test}.txt`, `--lm-data code`, union vocab 224.
- Candidate 169 screen (Dec 5): 168(d) + deep decoder — LOCATED
  FINDING at seq-256 ((c) 6.3479 beats (b) 6.4645 by 0.1166 and (d)
  6.4568 by 0.1089, no give-back at seq-64). Best seq-64 config
  (5.9423, tied with 163(c)).
- Candidate 166 screen + protocol decision (Dec 4): transfer 37%
  efficient same-domain; protocol v2 tokens-matched (800/200 steps,
  409,600 chars/leg).
- DEEP-FORMULATIONS.md §1 (token law, α ≈ 0.22–0.28), §5 (wall
  decomposition), §6 (bar for any future mechanism).
- Candidate 187 screen (Dec 8): KILLED, retrieval axis closed in
  both positions; RF29 gain does not stack with the depth stack.

## Verdict (filled by the driver after the screen)
