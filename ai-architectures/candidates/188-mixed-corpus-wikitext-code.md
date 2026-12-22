# Candidate 188 — Mixed-corpus training: WikiText + code, evaluated on WikiText

> Design batch 188, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> SINGLE candidate this round — no second hypothesis survived scrutiny
> (see "Why only one candidate" below). Big-idea round continues
> (Thomas, Dec 7): whole new architectures, not tweaks — and the one
> axis with unmeasured ground under it is the data domain, not another
> architecture piece (175: "The data domain is the only axis with
> unmeasured ground under it").

## Name

Mixed-corpus training on the 169(c) stack: half the training tokens
drawn from Python code, half from WikiText, evaluated on WikiText — does
code data teach the recurrent state long-range structure that transfers
into WikiText val?

## Core mechanism (in plain words)

Every screen in this run trains on one corpus and evaluates on the same
corpus. The one genuinely open axis is what the model trains ON: 175
showed the WikiText-best stack transfers to code (169(c) beats comp101 on
code by 0.43 at seq-256 and beats matched H-Net on code by 0.68) — the
stack's representations are domain-general, and code is the domain where
its advantage is largest. Code is also the only corpus in the run with
long-range exact dependencies at high density: an identifier defined at
one end of a file is used hundreds of characters later, brackets nest
exactly, and getting the next character right often requires holding an
exact fact from far back. WikiText prose almost never demands that. This
candidate trains the best config on a 50/50 mix of WikiText and code and
asks whether the code half teaches the state to hold exact long-range
information that WikiText val can then use — the transfer direction 175
measured in reverse (175: stack trained on text, evaluated on code; this:
stack trained on text+code, evaluated on text).

## Why this, why now

- The run's own evidence says the seq-256 win lives in long-range
  structure, and code is the densest source of it the run owns.
  DEEP-FORMULATIONS §5: CE improves steeply to ~16 chars of context,
  slowly to ~128, then flat — effective horizon ≈ 100 chars — and the
  late-position penalty (bucket 2 → 3, +0.060–0.083 nats over half the
  positions at seq-64) is the largest realistic wall piece left
  (0.05–0.09). The mechanism that would fix it is a state that holds
  exact information over 100+ characters. No architecture in the run
  has built that state (retrieval closed 184/187, state carryover
  killed 181, bounds capped at ~0.08–0.10). Code data is the one
  untested way to *teach* it: the training signal itself rewards
  holding exact long-range facts, because code punishes forgetting them
  (a wrong identifier is a wrong character, measurably).
- 175's transfer finding is the grounding, stated exactly: (d) 169(c)
  on code beats (b) comp101 by 0.3616 at seq-64 and 0.4281 at seq-256,
  and beats (a) matched H-Net on code by 0.1756 / 0.6781. The stack
  already wins on code without ever training on it — so the stack's
  machinery can *use* code structure. The open question is whether
  training on code *adds* to WikiText val, and the screen is designed
  to separate that from the token cost of the mixture (see the (d) arm).
- DEEP-FORMULATIONS §6 sets the bar for any future mechanism: lower L∞,
  raise α, or attack an unmeasured wall piece > 0.13. This candidate
  claims criterion 2 (raise α): if code data teaches the state long-range
  structure faster, the mixed model learns the long-context part of
  WikiText val faster — asymptotically faster learning of the part of
  the loss the wall is made of — rather than a speed advantage on the
  already-mastered short range. The bucket profile is the falsifier for
  that claim (see Verdict): a transfer gain must concentrate in the
  late buckets at seq-256; a uniform gain is a speed effect, not
  long-range learning.
- The risk is named in advance, and it is the 166 token law: at matched
  total tokens the mixed arm sees HALF the WikiText tokens of (b), and
  the token law (§1, α ≈ 0.22–0.28) prices that at roughly 0.5–0.9 ppl
  at seq-64. Code data has to buy back more than the displaced WikiText
  tokens cost. That is why the screen carries arm (d) — a WikiText-only
  half-token control that measures the token cost directly instead of
  estimating it from the power law. If (c) beats (d), code data is worth
  more than nothing at matched WikiText tokens; if (c) beats (b), it is
  worth more than WikiText tokens. Both comparisons are pre-registered;
  neither is left to post-hoc reading.
- Why this is NOT 166 (read before calling it a repeat): 166 tested
  *sequential* transfer — pretrain on seq-256, fine-tune on seq-64, same
  domain — and measured 37% efficiency. This candidate *interleaves*
  two domains inside one leg, so the code signal is present throughout
  training rather than front-loaded and then forgotten; and the transfer
  is cross-domain (code → text), not cross-length. Interleaving is not
  the same claim as pretrain→fine-tune with the phases shuffled — the
  172 spec's own NOT-included list made that point about mixed-length
  training, and it applies in reverse here: the mixed leg is a
  different claim from 166's sequential transfer, with a different
  falsifier (the (d) half-token control, not a fine-tune trajectory).
- Why this is NOT 155 (repetition): 155 duplicated WikiText sentences
  inside WikiText training — same-domain duplication, and the probe
  never moved because the model already copies at ~0.19. Code is new
  *information* with new structure (exact long-range dependencies),
  not duplicated text. If code data is inert the screen will show it
  the same way 155 did ((c) ≈ (d)), and the data-mixture axis closes
  with it.
- Why this is NOT 175: 175 evaluated text-trained models on code. This
  trains on code (+text) and evaluates on text. The direction is
  reversed, the training corpus changes, and the verdict is about
  WikiText val — the run's actual bar — not about a code-domain
  ordering.
- Honest expectation, stated before the screen: a PASS is unlikely.
  The token halving alone costs ~0.5–0.9 ppl at seq-64 by the token law,
  so (c) beating (b) at both screens AND passing the 5.7737 bar would
  need code data to buy back ~1 ppl — more than any single lever in the
  run has ever bought at one screen. The screen's product is the
  (c)-vs-(d) transfer gap and the bucket profile: does code data teach
  long-range structure that transfers, and where in the sequence does
  it land? A LOCATED FINDING on the transfer branch is the realistic
  good outcome; a kill closes the data-mixture axis for WikiText val
  with a measurement instead of an assumption.

## Why only one candidate (no second candidate this round)

The 167/187 precedent: a single-candidate batch when no second hypothesis
survives scrutiny. The ideas considered and rejected, with reasons:

- 186(c) embed-only nGPT normalization on the 169(c) stack: 186(c) is a
  data point, not a located finding — it beats matched H-Net by 0.172
  at seq-256 but fails the bar by 0.328 and LOSES at seq-64 by 0.465.
  Stacking it on 169(c) would carry that seq-64 loss into the best
  config, and the honest expectation is a seq-64 give-back that kills
  the composition. The 150 composition lesson (tie-or-barely-beat)
  against the 169 stacking lesson (located findings stack at seq-256)
  does not adjudicate here because 186(c) is not a located finding.
  Not designed.
- Top-down feedback (global-stage summary conditioning the fine
  encoder): the one architecturally untested shape — H-Net is strictly
  bottom-up, and the fine encoder never sees the global summary. But
  the evidence cuts against it twice over: 135 showed the top stage's
  output is barely read even where it IS available (stage2 read share
  0.02–0.05), and 165 showed information is not the constraint at the
  decoder (fine reps buy ≤ 0.027). A path that would most likely be
  unread (130 lesson: read mass without an ablation gap is decoration)
  with no new discriminator beyond "it might be read here" is not a
  hypothesis under the Dec 3 principle. Not designed.
- Learned upsampler (per-position modulation of the upsampled chunk
  rep): 165 closed the decoder-information question on both placements
  (decoder input and head). A learned upsample is a third placement of
  the same closed claim. Not designed.
- Soft chunking (continuous router weights instead of hard STE
  boundaries): a router variant, and the router axis is closed (151:
  features engage, chunking moves, val goes the wrong way; 126:
  boundaries 95% bigram-predictable). Softening the decision the router
  already makes correctly buys nothing the measurements point to. Not
  designed.
- Label smoothing / EMA / dropout / schedule-shape changes: training
  interventions with the 0-for-4 record (155 repetition/LongCE inert,
  134 aux dilution, 136 focal loss, 176 position weighting) and no run
  evidence for a ≥ 0.10 gain. Not designed.
- Content-selected sparse attention (deep-research Idea 10): ranked
  "very thin for quality" in its own report — parity-at-lower-cost, not
  a quality improvement — and it sits in the global stage, which 149
  showed is unread (tower read gap ~0.000). Not designed.
- 169(c) Kaggle proof leg (d=128/1500, bar 3.713): not a candidate —
  it is a proof of an existing config, and the 163(c) proof just failed
  (two-seed mean 3.8167 vs bar 3.713, Dec 7). Whether to proof 169(c)
  is a driver/Thomas decision, not a design; noted here so it is not
  lost: the stacked config has never been proof-tested, and 163(c)'s
  failure says screen-scale located findings do not transfer
  automatically. No proof row is queued by this design.
- Distillation from the proof-scale H-Net, BPE/subword unit, diffusion
  LM, MoE at proof scale, distance curriculum, bigram router features,
  t+2 head as training signal: all rejected with the same reasons as
  187 (teacher checkpoint not available locally; protocol project, not
  a candidate; metric mismatch; scale claim, not screen-scale; premise
  killed by 155/151/134). Not re-proposed.
- Position-gated mixer: needs the paired 172 re-run first (the
  172-paired rescreen is spec'd and queued in this batch; the mixer is
  designed only if the positional branch fires).

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1`) + `--hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2` + `--hnet-dec-loop-unshared`
(175 impl notes §Implementation, flag combinations — the impl agent
verifies the (b) smoke reproduces the driver-verified 169(c) values
before adding anything, the 169 precedent).

The mixed corpus is a NEW data path, not a new model: a `--lm-data
mixed` corpus (or equivalent flag — the impl agent names it) that draws
half its training batches from WikiText (`data/wikitext-103`, the
existing train split) and half from Python code (`data/code-py/train.txt`,
the 175 path — 9,095,534 chars, file-level split, union vocab 224), at
matched total tokens per leg (409,600 chars). Requirements, stated as
the spec (the impl agent implements and records the exact form):

- Union vocabulary: the mixed trainer uses the union of the WikiText
  vocab (1153 chars) and the code vocab (224 chars). The impl agent
  records the union size and the overlap, and records how code chars
  outside the WikiText vocab are handled (they must NOT be silently
  dropped — the 175 notes say code's 127 non-ASCII chars live mostly
  in docstrings/comments, a small fraction of chars, but the handling
  must be explicit and recorded).
- Step-seeded batching (PROTOCOL-174 §2): the same step must draw the
  same mixed batch across leg seeds and across arms that share the
  mixture (the mixed loader draws from a fresh generator per call,
  seeded by step only — the same discipline as `CharLM.batch`). The
  mixture fraction is fixed per leg (0.5 for arm (c)), not annealed and
  not scheduled — a schedule would confound the mixture question with
  a curriculum question.
- Fairness check (the 140/146 pattern): with the mixture fraction set
  to 0 the mixed trainer must reproduce (b) bit-identically (same
  batches, same vocab path, same loss). With fraction set to 1 it must
  reproduce a code-only build's smoke (sanity, not an anchor). If
  frac=0 does not reproduce (b), the mixed loader changed the training
  path somewhere and the impl reports back before the screen.
- Eval is on WikiText valid throughout (the run's bar), with the 172
  bucket reporting (four position buckets, same eval batches as the
  screen val) on every leg — the bucket profile is the mechanism's
  falsifier, so it is mandatory, not optional.
- Secondary cross-eval (recorded, not verdict-bearing): arms (c) and
  (d) are also evaluated on code valid at both sequence lengths, and
  the numbers are reported against 175's anchors (169(c)-on-code 4.3220
  seq-64 / 4.9041 seq-256). (c) trained with the union vocab evaluates
  on code directly; (d) trained with the WikiText vocab needs the
  impl's recorded handling for code chars outside it (same wrinkle as
  the training side — the impl agent records the choice; if a clean
  cross-eval is impossible for (d), report that and eval (c) only).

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
  the practical mixture question.
- (c) 169(c) + mixed corpus, 50/50 WikiText/code, full total tokens
  (primary): 409,600 chars/leg, 204,800 of them WikiText. Tests whether
  code data teaches long-range structure that transfers into WikiText
  val.
- (d) 169(c), WikiText-only, HALF tokens (the token-halving control):
  400 steps at seq-64 / 100 steps at seq-256, batch 8 — 204,800
  chars/leg, exactly the WikiText tokens (c) sees. The (c)-vs-(d) gap
  is the transfer question, measured instead of estimated: same
  WikiText tokens, (c) adds code tokens + the steps spent on them.
  Schedule note (173 correction, flagged prominently): (d)'s cosine LR
  and tau schedules scale with its own total steps (T_max = 400/100),
  so (d) is a fully-decayed final model like (b)/(c) at their own
  T_max — final evals are comparable, mid-run evals across T_max are
  not, and no verdict reads a mid-run (d) number.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — computed, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops. (d) has no fixed anchor — its
  numbers are new measurements; the screen reports the (b)−(d) gap
  against the token-law prediction (~0.5–0.9 ppl at seq-64, §1
  α ≈ 0.22–0.28, L∞ ∈ [1.0, 1.2]) as a sanity check on the token law
  itself, not as an anchor.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

- PASS: (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both bars
  (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: this branch is
  unlikely to fire (see "Why this, why now") — the screen's product
  is the transfer finding, not a pass.
- LOCATED FINDING (transfer): (c) beats (d) by ≥ 0.10 at seq-256 AND
  the bucket profile shows the late-bucket concentration (buckets 3–4
  CE improves relative to bucket 2 by ≥ 0.03 nats, the 176 signature,
  reused) — code data adds value at matched WikiText tokens AND the
  gain lands where long-range structure lives. Record the measured
  (c)-vs-(d) gaps at both screens and the bucket profile exactly. A
  transfer gap without the bucket concentration is still a located
  finding on the gap, but the mechanism claim narrows to "code data
  helps" rather than "code data teaches long-range structure" — record
  which.
- LOCATED FINDING (practical mixture): (c) beats (b) by ≥ 0.10 at
  either screen with ≤ 0.05 give-back at the other but fails a bar —
  the mixture helps at matched total tokens without passing. Record
  which screen(s) it holds at.
- KILLED: (c) ties (d) (< 0.05) at both screens — code data adds
  nothing beyond its tokens; the data-mixture axis closes for WikiText
  val. If (c) LOSES to (d) at either screen by > 0.05, code data
  actively hurts (the 181 shape) — record that instead of a tie.
- INCONCLUSIVE: the decisive (c)-vs-(d) gap lands in the 0.05–0.10
  band at seq-256; no third seed (156/158 precedent). If the decisive
  gap is smaller than the seed spread, the paired re-screen
  (171-paired precedent, common-init pairing) is the resolution, not
  a third seed.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail; frac=0 does not reproduce (b)
bit-identically; the leaky control passes the gate (blind gate); step
cost > 3.0× the (a) smoke (operational bound — the 163/183 lesson: if
the instance re-measure contradicts the bound by > 10%, re-base the
bound from the instance measurement, do not kill on the estimate); an
arm diverges at the control lr at smoke scale (see Implementation — no
lr re-probe; diagnose, do not re-probe endlessly); the (b)−(d) gap
lands wildly outside the token-law sanity band (a measurement the
screen cannot explain — record and defer, do not verdict on a broken
yardstick).

## What 175/177/178/181 just killed (why this is not a repeat)

- 175 code ordering: evaluated text-trained models ON code. This
  trains on code (+text) and evaluates ON text. Reversed direction,
  different training corpus, verdict on WikiText val.
- 177 scope-exit decay / 178 content partition: code-domain
  *mechanisms* (a decay trigger, a state split) that died against
  their random controls — the interventions were inert, not
  mis-targeted. This candidate adds no mechanism; it changes the
  training data. A data question cannot be answered by a mechanism
  screen, in either direction.
- 181 state carryover: raw recurrent state carried across window
  boundaries actively hurt at seq-64. This candidate carries no state
  anywhere — the mixed loader changes what the model reads, not what
  it remembers across windows.
- 166 transfer: sequential pretrain→fine-tune, same domain, 37%
  efficiency. This is interleaved cross-domain training, a different
  claim with a different falsifier (the (d) half-token control).
- 155 repetition: same-domain duplication. Code is new information
  with new structure, not duplicated text.

## NOT-included list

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
- No mixture-fraction sweep: only 50/50 is tested. A 25/75 dose arm
  would halve the signal and the token cost together and needs a
  fifth arm; if (c) locates, the dose-response is the follow-up, not
  a parallel arm.
- No sequential-transfer arm (code pretrain → WikiText fine-tune):
  that is 166's shape cross-domain, and 166 already measured
  sequential transfer at 37% efficiency same-domain. Interleaving is
  the untested form; sequencing is the tested form.

## Implementation

One new data path, no new model code expected: a mixed-corpus loader
(`--lm-data mixed` or equivalent, the impl agent names it) in the
trainer path (`prototypes/torch_lab/train.py` / `train_hnet_charlm.py`
— the impl agent records exactly which files change), plus the
frac=0/frac=1 fairness checks, plus the 172 bucket reporting on every
leg (already in `train_hnet_charlm.py` — verify it is present on the
mixed path, do not re-derive it), plus the code-valid cross-eval for
(c)/(d). New flags: the mixed-corpus flag + a mixture-fraction flag
(default 0.5, with 0 and 1 as the fairness settings). No new module
unless the impl finds the loader cannot live in the existing files —
recorded as a deviation if so. Wiring: the mixed loader feeds the
existing `CharLM.batch` discipline (fresh generator per call, seeded by
step only — PROTOCOL-174 §2). Trainer: `train_hnet_charlm.py` + CLI
pass-through, result-JSON fields (`lm_corpus`, `mix_code_frac`,
`val_bucket_ce`, `code_valid_ce` for the cross-eval, `val_at_100`).
Gate: `scripts/leak-check.py` with the exact screen-script flags for
every arm — and the gate ALSO runs on the mixed trainer (touched
trainer, 156/158 precedent). Probe: `probe_188_grad.py` modeled on
`probe_169_grad.py` / `probe_175_grad.py` — (b) reproduces 169(c),
frac=0 bit-identical to (b), frac=1 reproduces the code-only build's
smoke, mixed batches differ across steps and agree across leg seeds at
the same step, gate-off / loop-off ablations as in 169, leak gates
PASS, leaky controls FAIL. LR probe: none (see NOT-included list). If
a (c) smoke diverges at 5e-3, stop and diagnose; do not re-probe
endlessly (186 KILLED-branch precedent).

**SUMMARY-BUG WARNING (186 lesson — read before writing the screen
script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key on the
instance files — `None:.4f` raises TypeError, the summary exits 1, and
the wrapper writes a FAILED marker on an otherwise clean batch (51/51
clean streak broken on a print bug). Do NOT copy that line into
run-188-screen.sh — use `test_eval_loss` or drop the field. Audit the
summary block against the actual JSON keys before the script is
marked done.**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): the mixed-loader file(s), `train_hnet_charlm.py`,
`leak-check.py`, `probe_188_grad.py`, `run-188-screen.sh`,
`screen-protocol.sh`. The screen agent md5-verifies the full sync
list on the instance before launch.

## Screen

`scripts/cpu-screen/run-188-screen.sh` (modeled on
run-169-screen.sh, standard AWS CPU-instance fire-and-forget path):
control smoke30 (comp101 perblock, must reproduce 14.2867), H-Net
smoke30 (must reproduce 13.9129), leak gates for all four arms must
PASS, leaky controls must FAIL, grad probe + frac=0 bit-identity +
frac=1 sanity, (b)/(c)/(d) smoke30s (gate diagnostics present, step-cost
bound 3.0× vs the (a) smoke — the 169 precedent), then Screen A
(seq-64, 800 steps for (a)/(b)/(c), 400 steps for (d)) + Screen B
(seq-256, 200 steps for (a)/(b)/(c), 100 steps for (d)), arms
(a)/(b)/(c)/(d), seeds 0 + 1, `--eval-every 100` (the val@100 signature
for the §4 speed check), protocol-v2 tokens-matched for (a)/(b)/(c)
(409,600 chars/leg) and half-tokens for (d) (204,800 chars/leg — the
protocol-v2 assert runs for (a)/(b)/(c) ONLY; (d)'s token budget is
asserted separately in the script, and the deviation is flagged in the
script header so no later reader "fixes" it back). 21 result files
(5 smokes + 16 legs). Expected ~1.8h / ~$1.20–1.70 on the CPU instance
(the (d) legs are half-length). GATED on Q-impl-188 being
driver-verified DONE (170 precedent). Launch goes through the standard
fire-and-forget launcher (the Dec 8 singleton guard is in the launch
path — the driver watches for the "singleton check" line on this
screen's launch, per the Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if the transfer branch
locates, the dose-response (25/75 mix) and the 169(c) Kaggle proof leg
are the next questions — the proof leg is a driver/Thomas decision,
not a design (see "Why only one candidate"). If (c) ties (d), the
data-mixture axis closes for WikiText val. The position-gated mixer
stays gated on the 172-paired rescreen, not on this candidate.

## Sources

- Candidate 175 screen (Dec 6): code-domain ordering KILLED as a
  direction, secondary LOCATED FINDING — (d) 169(c) on code beats (b)
  comp101 by 0.3616 / 0.4281 and (a) by 0.1756 / 0.6781; code bars
  3.9976 / 5.0822. Corpus path `data/code-py/{train,valid,test}.txt`,
  `--lm-data code`, union vocab 224. Full spec + impl notes:
  `candidates/175-code-domain-ordering.md`.
- Candidate 169 screen (Dec 5): 168(d) + deep decoder — LOCATED
  FINDING at seq-256 ((c) 6.3479 beats (b) 6.4645 by 0.1166 and (d)
  6.4568 by 0.1089, no give-back at seq-64). Best seq-64 config
  (5.9423, tied with 163(c)). Flags: see 175 impl notes.
- Candidate 166 screen + protocol decision (Dec 4): transfer 37%
  efficient same-domain; protocol v2 tokens-matched (800/200 steps,
  409,600 chars/leg).
- DEEP-FORMULATIONS.md §1 (token law, α ≈ 0.22–0.28), §5 (wall
  decomposition: cold-start realistic 0.02–0.04, late-position
  realistic 0.05–0.09, sum 0.07–0.13 < 0.169), §6 (bar for any future
  mechanism: lower L∞, raise α, or attack an unmeasured wall piece
  > 0.13).
- Candidate 187 screen (Dec 8): KILLED, retrieval axis closed in both
  positions; the trigger for the paired 172 re-run queued alongside
  this candidate.

## Verdict (filled by the driver after the screen)
