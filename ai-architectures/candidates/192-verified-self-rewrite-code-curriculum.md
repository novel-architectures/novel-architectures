# Candidate 192 — Verified self-rewrite on code, inserted into the 190 curriculum

> Design batch 191, Dec 8, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (191 short phase, 192 self-rewrite) — see
> candidates/191-design-report.md for why the second hypothesis
> survives scrutiny this time. Big-idea round continues (Thomas,
> Dec 7): whole new architectures, not tweaks — and the live lead is
> still the data domain, not another architecture piece (190 located
> the sequential transfer gap; this batch measures whether a verified
> self-rewrite phase adds to it).

## Name

Verified self-rewrite on code, as a middle phase in the 190
curriculum: code pretrain → train on the model's own verified code
generations → WikiText fine-tune. Does the Terminal-RSI recipe's
biggest contributor (supervised fine-tuning on the model's own
verified outputs) add transfer over the plain code curriculum?

## Core mechanism (in plain words)

Terminal-RSI's headline (+34.8 points on Terminal-Bench 2.1) is
mostly its least novel piece: RSR-1 — supervised fine-tuning on the
model's own verified outputs — gave the largest single gain (+18.40
points), more than half the total, while the final RL phase added
exactly 0.00 on that suite and direct PPO from base made it worse.
The paper has no ablations, so which of its inventions did the work
is unproven — but the one piece that translates to our pipeline
without RL machinery is the self-rewrite loop, and it is genuinely
new to our run: our pipeline has never trained on self-generated
data. The translation is: after the code pretrain (190's phase 1),
have the phase-1 model generate code continuations, keep only the
ones that pass a verifier (valid Python syntax — the compile check
is the screen-scale stand-in for Terminal-RSI's protected verifier),
train on those verified self-generations as a middle phase, then
fine-tune on WikiText as in 190. If the model's own verified code
consolidates the code skill in a form that transfers better than raw
code — because it is in-distribution for the model, already
"solvable" by it, and stripped of the training distribution's
hardest tail — the (c)-vs-(d) gap should exceed 190's 0.9322. If
the self-generations are just memorized train code in a new coat,
the phase adds nothing and the gap reproduces 190's — and the
overlap diagnostic says which it was.

## Why this, why now

- The assessment (`research/terminal-rsi-assessment-2026-12-08.md`,
  read in full Dec 8) ranks this first of three transferable ideas
  and explicitly says: "Worth one screen: candidate 1, verified
  self-rewrite on code, first. It is the paper's biggest actual
  contributor, the only piece that translates to our pipeline
  without RL machinery, genuinely new to our run, and cheap to
  test on CPU in the code domain." The other two ideas are held
  (candidate 2, boundary-weighted loss, is probably a re-skin of
  176's killed position-weighted loss; candidate 3, warm-start
  across scale, is a proof-protocol question, not a screen). This
  candidate is the assessment's candidate 1, placed on the 190
  curriculum stack so its value is measured against the live lead
  (0.9322) instead of against a code-domain eval nobody in the
  run optimises.
- The counter-evidence is named first, because it is strong, and
  it comes from our own run, not from scepticism about the paper.
  First, 155: repetition is inert — repeating train data (even
  with LongCE) moved neither the copy probe nor the val, and the
  matched H-Net baseline already copies rare tokens at ~0.19. If
  the phase-1 model's generations are mostly memorized train
  continuations, phase 1.5 IS repetition, and the 155 verdict
  predicts a null. Second, 133: the copy channel copied frequent
  tokens (0.32–0.41) and was worse than unigram on rare ones
  (0.012–0.026 vs 0.0999) — the model already re-says the
  frequent-token distribution; self-generations drawn from it will
  skew frequent, not teach the rare structure the transfer would
  need. Third, the paper itself: no ablations, checkpoint selection
  on the test benchmarks, three eval runs, no independent seeds —
  the RSR-1 gain is measured honestly within the paper but its
  attribution to self-rewrite (rather than to "more SFT on easy
  in-distribution data") is unproven. The honest prior for this
  screen is a null — the gap reproduces 190's 0.9322 — and the
  screen is worth running anyway, because the three diagnostics
  below make even a null a decision: they say whether the
  self-rewrite phase was verified, novel, or memorized.
- The falsifier differs from 190's in the direction that matters:
  190's verdict read the gap AND the bucket profile. This screen
  reads the gap against 190's gap (the cross-screen comparison is
  the adjudication — same (b)/(d) anchors, same WikiText tokens
  in (c), same real-code tokens in (c)) AND three mechanism
  diagnostics that separate the explanations for a null: the
  verifier pass rate (does the filter do any work?), the verbatim
  overlap (are the generations memorized train code?), and the
  self-code val (are the generations in-distribution/easy for the
  phase-1 model?). A null with high overlap is the 155 shape
  (repetition, inert) and closes the self-rewrite line; a null
  with low overlap and a working filter is a genuine negative for
  the RSR claim at screen scale; a gap above 190's is a located
  finding either way. Per Thomas's Dec 3 principle, a screen that
  only says "does nothing" is a wasted test — this one cannot,
  because the diagnostics name the reason.
- Honest expectation, stated before the screen: a PASS is
  essentially impossible. (c) sees the same 204,800 WikiText
  tokens as 190's (c) and would need the self-rewrite phase to buy
  back ~1 ppl over (b) — more than any transfer in the run has
  ever bought. The screen's product is the marginal value of the
  self-rewrite phase over the 190 curriculum (gap minus 0.9322),
  not a pass.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).

Phase 1 (code pretrain): IDENTICAL to 190's phase 1 — the 169(c)
flags on the code corpus (`data/code-py/train.txt`, the 175 path)
at the UNION vocab (1207 chars), 400 steps at seq-64 / 100 steps
at seq-256, batch 8, lr 5e-3, 204,800 code chars/leg. The union
vocab is REQUIRED, not optional: phases 1.5 and 2 must init from
phase 1's weights (`--init-from`, the 166 mechanism — weights only,
fresh optimizer moments), and a code-vocab-only build cannot
transfer its embedding/head rows. All three (c) phases use the
identical build (1,190,918 params, the 188 (c) count); the impl
agent reuses the 190 union-vocab forcing flag (verify it exists,
do not re-derive it).

Generation step (between phase 1 and phase 1.5, run in-screen on
the instance, deterministic per leg seed): load the phase-1
checkpoint for that leg (seq + seed); sample continuations of
code prefixes drawn from TRAIN code only (`data/code-py/train.txt`
— never valid or test, so no valid/test leakage by construction);
temperature 0.8 sampling, seeded by the leg seed (same leg seed →
same generated corpus — the generation is reproducible, not a
fresh draw on re-run); prompt = first 32 chars of a train-code
window, continuation length 256 chars; collect 204,800 chars of
KEPT continuations per leg. The verifier: a continuation is kept
only if it parses as valid Python (`ast.parse` / `compile()` —
the screen-scale stand-in for Terminal-RSI's protected verifier;
a syntax check, not a unit test, because arbitrary code
completions have no unit tests to run — recorded as the known
weakening of the paper's verifier, not hidden). Dropped
continuations are replaced by fresh samples until the 204,800-char
quota is met; the generation step writes a per-leg sidecar JSON
(`gen-192-{seq}-seed{0,1}.json`) recording: prompts drawn, kept /
dropped counts (the verifier pass rate), the verbatim-overlap
fraction (share of generated 32-char n-grams present in train
code — the memorization diagnostic), and the self-code val (the
phase-1 model evaluated on the kept generations — the
in-distribution diagnostic; expected well below the real-code val
if the generations are easy/in-distribution for the model). The
kept generations are written to a per-leg corpus file and trained
on like a corpus in phase 1.5.

Phase 1.5 (verified self-rewrite): `--init-from` the phase-1
checkpoint (same seed — never cross-seed), train on the kept
self-generated corpus for that leg, 400 steps at seq-64 / 100 steps
at seq-256, batch 8, lr 5e-3, fresh optimizer moments, cosine LR
and tau schedules with T_max = phase-1.5 steps, union vocab
(self-generated code is over the union vocab by construction —
every generated char is in-vocab). `--save-final` writes the
phase-1.5 checkpoint per seed.

Phase 2 (WikiText fine-tune): `--init-from` the phase-1.5
checkpoint (same seed), WikiText only, 400 steps at seq-64 / 100
steps at seq-256, batch 8, lr 5e-3, fresh optimizer moments,
cosine LR and tau schedules with T_max = phase-2 steps (the 166
precedent). `--save-final` writes the phase-1 checkpoint per seed
(166's mechanism); the phase-1.5 checkpoint is saved the same way.

Eval is on WikiText valid throughout the verdict legs (the run's
bar), with the 172 bucket reporting (four position buckets, same
eval batches as the screen val) on every phase-2 leg — the bucket
profile is the mechanism's falsifier, so it is mandatory, not
optional. Phase-1 legs are evaluated on code valid (diagnostic,
against 175's anchors 4.3220 / 4.9041 at full tokens and 190's
phase-1 5.2584 / 6.6348 at half tokens — record the number, do not
anchor on it; phase 1 here IS 190's phase 1, so it should
reproduce 5.2584 / 6.6348 within ±0.10, and a failure there stops
the screen). Phase-1.5 legs are evaluated on code valid
(diagnostic — the self-trained model on real code; if it is worse
than the phase-1 code val, the self-rewrite phase un-taught real
code, which predicts the transfer direction).

Router check (166 deviation (c), flagged prominently): the
pretrained router may chunk coarsely at fine-tune start (166's
probe showed superchunks 1.75 at probe scale vs 52.75 from
scratch, near the disconnected state 1.00; at screen scale it
stayed connected, 4.25 / 3.9 in 166 and the 190 fine-tune legs
ran clean). The chain here has TWO fine-tune starts (phase 1.5
from phase 1, phase 2 from phase 1.5). The impl's grad probe must
show the router connected (superchunks > 1.5 at probe scale) at
BOTH links, and the screen summary must report chunk stats for
the phase-1.5 and phase-2 legs. If any leg's router disconnects
(superchunks → ~1), the verdict is DEFERRED (confounded by a
router failure), not killed.

Causality: no model code changes — the three phases are the same
build on different corpora, joined only by `--init-from`, plus one
new generator script (sampling + verifier, no training code). The
leak gate still runs with the exact screen-script flags for every
arm; the leaky controls must FAIL (the gate is not blind). The gate
runs on the touched trainer (156/158 precedent). No cross-time
pooling anywhere in the design. The generator reads TRAIN code
only and the generated corpus derives from train data only — no
valid/test information enters any phase; the gate's leaky controls
still run on the phase-1.5 build because the corpus is new (a new
corpus is a new gate surface, not a free pass).

## Arms

- (a) matched H-Net, WikiText-only, full tokens (control, re-measured
  in this screen; anchors 6.2737 seq-64 / 6.9980 seq-256, ±0.10).
- (b) 169(c) replication, WikiText-only, full tokens (the best config;
  anchors 5.9423 seq-64 / 6.3479 seq-256, ±0.10). The (c)-vs-(b) gap is
  the practical curriculum question.
- (c) 169(c) curriculum + verified self-rewrite: phase 1 code-only
  (400 steps seq-64 / 100 steps seq-256, union vocab) → generation
  step (sample + verify, 204,800 kept chars per leg) → phase 1.5
  verified self-generated code (400 steps seq-64 / 100 steps
  seq-256, `--init-from` phase-1 checkpoint, fresh moments) →
  phase 2 WikiText-only (400 steps seq-64 / 100 steps seq-256,
  `--init-from` phase-1.5 checkpoint, fresh moments) (primary):
  614,400 chars/leg total (204,800 real code + 204,800 verified
  self-code + 204,800 WikiText) — the extra 204,800 chars over
  190's (c) are SELF-GENERATED, so the cost is compute, not data.
  Tests whether a verified self-rewrite phase adds transfer over
  the plain code curriculum at the same real-code and WikiText
  tokens.
- (d) 169(c), WikiText-only, HALF tokens (the token-matched control):
  400 steps at seq-64 / 100 steps at seq-256, batch 8 — 204,800
  chars/leg, exactly the WikiText tokens (c)'s phase 2 sees. The
  (c)-vs-(d) gap is the transfer value of the code phases (real +
  self-rewrite) against the half-token control. Expected from 190's
  measurement: 6.7972 seq-64 / 7.7921 seq-256 (±0.10 — 190's values
  are the anchor here, since this arm IS 190's (d), re-measured
  in-screen). Token-cost yardstick (b)−(d): −0.8548 seq-64 /
  −1.4442 seq-256, measured by 188/190 — the screen reports the
  re-measured yardstick against it as a sanity check.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean) − 0.5
  (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean) −
  0.5 (6.4980 expected — computed, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and 6.9980
  (seq-256) within ±0.10 and (b) must reproduce 5.9423 / 6.3479
  within ±0.10, or the screen stops. (d) must reproduce 190's (d)
  (6.7972 / 7.7921) within ±0.10 — it is the same arm, re-measured.
  Phase-1 code val must reproduce 190's phase-1 (5.2584 / 6.6348)
  within ±0.10 — phase 1 here IS 190's phase 1.
- Config to beat: 163(c) 6.3043 seq-256 / 169(c) 5.9423 seq-64 — the
  best measured config at either screen.

## Verdict

Decisive quantity: the (c)-vs-(d) seq-256 gap ((d) minus (c), ppl,
positive = (c) beats (d)), two-seed mean, per-seed gaps alongside.
Cross-screen comparator: 190's gap 0.9322 @ 50% sequential (same
(b)/(d) anchors, same WikiText tokens in (c), same real-code tokens
in (c) — the ONLY difference is the added self-rewrite phase). The
marginal value of the self-rewrite phase is gap minus 0.9322.

- PASS: (c) beats (b) by ≥ 0.10 at BOTH screens AND passes both bars
  (seq-64 ≤ 5.7737, seq-256 ≤ 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: this branch is
  essentially impossible (see "Why this, why now") — it would need
  the self-rewrite phase to buy back ~1 ppl over (b). The screen's
  product is the marginal value of the self-rewrite phase, not a
  pass.
- LOCATED FINDING (self-rewrite adds transfer): (c) beats (d) by
  ≥ 1.03 at seq-256 — the gap exceeds 190's 0.9322 by ≥ 0.10.
  The verified self-rewrite phase adds transfer over the plain
  code curriculum. Record the gap, the marginal value (gap −
  0.9322), the bucket profile, and the three mechanism diagnostics
  (pass rate, overlap, self-code val).
- LOCATED FINDING (self-rewrite, no added transfer): (c) beats (d)
  by 0.83–1.03 at seq-256 — within ±0.10 of 190's 0.9322, and ≥
  0.10 over (d). The 190 finding reproduces with an extra phase;
  the self-rewrite phase adds nothing. Record the gap and the
  diagnostics — the overlap fraction says whether this is the 155
  shape (memorized repetition) or a genuine negative for the RSR
  claim.
- LOCATED FINDING (self-rewrite, long-range): (c) beats (d) by
  ≥ 1.03 at seq-256 AND the bucket profile shows the
  late-bucket concentration (buckets 3–4 CE improves relative to
  bucket 2 by ≥ 0.03 nats, the 176 signature, reused) — code
  pretrain + self-rewrite teaches durable long-range structure
  that survives the WikiText phase. This REVIVES the mechanism
  claim 188's and 190's uniform profiles both failed, in
  self-rewrite form. Record the gap and the bucket profile exactly.
  Fires alongside the adds-transfer branch.
- LOCATED FINDING (self-rewrite dilutes transfer): (c) beats (d)
  by 0.10–0.83 at seq-256 — the transfer survives but is weaker
  than 190's by > 0.10. The self-rewrite phase dilutes the code
  skill (trains on the model's own errors / memorized code and
  partially forgets real code structure). Record the gap, the
  dilution (0.9322 − gap), and the phase-1.5 code val — if the
  phase-1.5 legs are worse than phase 1 on real code val, the
  dilution is measured, not inferred.
- LOCATED FINDING (practical mixture): (c) beats (b) by ≥ 0.10 at
  either screen with ≤ 0.05 give-back at the other but fails a bar —
  the curriculum + self-rewrite helps at matched WikiText tokens
  without passing. Record which screen(s) it holds at.
- KILLED: (c) ties (d) (< 0.05) at both screens — the self-rewrite
  phase destroys the transfer (or the chain forgets the code skill
  across two `--init-from` links); the self-rewrite line closes at
  screen scale. If (c) LOSES to (d) at either screen by > 0.05,
  the self-rewrite phase actively hurts (the 181 shape, two-link
  form) — record that instead of a tie.
- INCONCLUSIVE: the decisive (c)-vs-(d) gap lands in the 0.05–0.10
  band at seq-256; no third seed (156/158 precedent). If the
  decisive gap is smaller than the seed spread, the paired
  re-screen (171-paired precedent, common-init pairing) is the
  resolution, not a third seed.

Mechanism diagnostics (mandatory, report — they are the screen's
product on a null, not optional colour):
- Verifier pass rate (kept / drawn, per leg seed, from the
  generation sidecars): if > 0.95, the filter is vacuous and the
  phase is plain self-distillation, not verified self-rewrite —
  a null then does not test the RSR claim, and the verdict records
  that. If 0.5–0.9, the filter does work.
- Verbatim overlap (share of generated 32-char n-grams present in
  train code, per leg seed): if > 0.8, phase 1.5 is mostly
  memorized train code — the 155 repetition shape, and a null is
  attributable to repetition, not to self-rewrite failing. If
  < 0.5, the generations are novel and a null is a genuine
  negative for the RSR claim at screen scale.
- Self-code val (phase-1 model evaluated on the kept generations,
  per leg seed): if well below the real-code val (190's phase-1
  5.2584 / 6.6348), the generations are in-distribution/easy —
  the phase consolidates rather than teaches. Record both numbers.

Falsification list (screen stops, verdict deferred, not killed):
(a) replication anchors fail, including (d) vs 190's (d) ±0.10 and
phase-1 code val vs 190's phase-1 ±0.10; the three (c) phases'
param counts differ (all must be 1,190,918 — the union-vocab
build); `--init-from` weight-equality fails at EITHER link (max
abs diff > 0 between the phase-1 checkpoint and the phase-1.5
init, or between the phase-1.5 checkpoint and the phase-2 init —
166's check, applied twice); a router disconnects at either
fine-tune start (superchunks → ~1 in a phase-1.5 or phase-2 leg —
166 deviation (c)); the leaky control passes the gate (blind
gate); the generation step draws a prompt from valid or test
(the generation sidecar must record the source split per prompt
batch — train only; a valid/test prompt is a leak, screen stops);
step cost > 3.0× the (a) smoke (operational bound — the 163/183
lesson: if the instance re-measure contradicts the bound by >
10%, re-base the bound from the instance measurement, do not kill
on the estimate; the generation step's wall-clock is reported
separately and does not count toward the per-step bound); phase
1.5 or phase 2 diverges at the control lr at smoke scale (see
Implementation — no lr re-probe; diagnose, do not re-probe
endlessly); the (b)−(d) yardstick lands wildly outside 188/190's
measured −0.8548 / −1.4442 (±0.15 band — a measurement the screen
cannot explain, record and defer, do not verdict on a broken
yardstick).

## What 155/166/175/188/190 just measured (why this is not a repeat)

- 190 curriculum: the same three-phase shape minus the middle
  phase — (c) 6.3505 / 6.8599, gap 0.9322. This screen changes
  ONLY the addition of the verified self-rewrite phase; the
  cross-screen gap comparison is the adjudication.
- 155 repetition: same-domain duplication, inert (copy probe flat,
  val flat). Self-generated code is NOT duplicated train data — it
  is new text sampled from the model — but the overlap diagnostic
  is what proves the distinction in this screen rather than
  asserting it. If overlap is high, 155's verdict covers this
  screen too, and the verdict says so.
- 133 copy channel: architecture, not data — a gate that copies
  frequent tokens. This candidate changes no architecture; the
  copy behaviour is a diagnostic context (the model's generations
  will skew frequent, which the overlap + self-code-val
  diagnostics measure), not the mechanism.
- 166 transfer: sequential pretrain→fine-tune, SAME domain, 37%
  efficient. This screen adds a second `--init-from` link in the
  chain — the probe verifies the two-link chain's invariants
  (weight-equality, loss continuity, fresh moments, router
  connected) the way 166 verified one link.
- 175 code ordering: evaluated text-trained models ON code. This
  trains on code (real + self-generated) and evaluates ON text,
  as 188/189/190 did.
- Terminal-RSI assessment (`research/terminal-rsi-assessment-
  2026-12-08.md` §3): candidate 1 is the screen; candidates 2
  (boundary-weighted loss — probably a re-skin of killed 176) and
  3 (warm-start across scale — a proof-protocol question) are
  explicitly held, not queued. The assessment's verdict section
  is the authority for what transfers and what does not.

## NOT-included list

- No RL phase (Terminal-RSI's RPR): the paper's own numbers say
  the final RL phase added 0.00 on TB 2.1 and direct PPO from base
  made it worse; our run has no critic, no verifier-driven reward,
  and no RL machinery. The RSR half is the transferable piece;
  the RPR half is not a screen-scale candidate.
- No TB-GAE / boundary-weighted loss (assessment candidate 2):
  probably a re-skin of 176's killed position-weighted loss, and
  the paper gives no isolated evidence TB-GAE itself helps (no
  ablation). Held, not queued — revisit only if this screen shows
  the paper's ideas have legs.
- No warm-start across scale (assessment candidate 3): a
  proof-protocol question (matched from-scratch control needed),
  not a screen. Held.
- No unit-test verifier: arbitrary code completions have no unit
  tests to run. The compile check is the screen-scale verifier,
  recorded as the known weakening — the assessment's "syntax check
  + tiny unit tests" is syntax check only here. A stronger verifier
  (e.g. executing generated functions against held-out asserts)
  is a follow-up only if this screen's pass rate shows the syntax
  filter is vacuous (> 0.95).
- No reverse curriculum (WikiText phase first, code phase last)
  and no code phase after the WikiText phase: the eval is on
  WikiText, so the final phase must be WikiText.
- No block-alternating curriculum: that is interleaving at coarser
  granularity and confounds phase with interleave.
- No mixer swap: the HGRN2/vector mixers in 169(c) stay exactly as
  they are. The corpus changes (one phase is self-generated); the
  model does not.
- No router change (151 closed), no global-stage change (149 closed),
  no decoder change (163/169 closed as a lever on this base).
- No optimiser change: AdamW, same betas, same weight decay, same
  cosine schedule, same lr 5e-3 as (a)/(b) in all three phases. No
  lr probe — the arms run at the control lr, because the claim is
  about the *data*, not about a new lr optimum (140/146
  precedent). Each phase's schedule scales with its own step count
  by construction (T_max = phase steps).
- No normalization change (186 closed), no copy head (184), no bidir
  (185), no VQ (183), no state carry-over (181), no aux loss (134),
  no MoE (138), no hyper-connections (125/146/152/157), no chunkwise
  TTT (148), no learned state reset (139), no ACT (137), no focal
  loss (136), no multi-horizon aux (134), no looped transformer
  (144/159).
- No dose variation inside this candidate: the real-code and
  WikiText totals are fixed at 190's (204,800 each) so the ONLY
  change from 190 is the added self-rewrite phase. The dose
  question is 191's claim; mixing dose and self-rewrite in one
  screen would confound both.

## Implementation

One new piece (the generator) + reuse of the 190 chain: phase 1 is
the 169(c) build on the code corpus with the union vocab (the 190
union-vocab forcing flag — verify it exists, do not re-derive it);
phase 1.5 and phase 2 are `--init-from` (the 166 mechanism —
weights only, fresh moments, `--save-final` on the phase-1 and
phase-1.5 checkpoints, mutually exclusive with `--resume`) + the
172 bucket reporting on every phase-2 leg (already in
`train_hnet_charlm.py` — verify it is present on all three phases'
paths, do not re-derive it). New flags: none expected for the
trainer (`--init-from` / `--save-final` already exist from 166;
the union-vocab flag already exists from 190). New script:
`scripts/generate-192-self-code.py` (or reuse an existing sampling
path in `train_hnet_charlm.py` if one exists — the impl agent
checks first and does not build a second sampler): loads a
phase-1 checkpoint with the 169(c) flags, samples continuations
(temperature 0.8, seeded by the leg seed, prompts = first 32 chars
of train-code windows from `data/code-py/train.txt` ONLY),
verifies each continuation with `ast.parse` / `compile()`, keeps
only the passing ones until 204,800 chars are collected, writes
the per-leg corpus file + the sidecar JSON (prompts drawn, kept /
dropped, pass rate, verbatim-overlap fraction vs train code,
self-code val of the phase-1 model on the kept generations).
Trainer: `train_hnet_charlm.py` + CLI pass-through, result-JSON
fields (`lm_corpus`, `mix_code_frac`, `val_bucket_ce`,
`code_valid_ce`, `val_at_100`, plus phase-1 code val on the
phase-1 legs and phase-1.5 code val on the phase-1.5 legs).
Gate: `scripts/leak-check.py` with the exact screen-script flags
for every arm INCLUDING the phase-1.5 build (new corpus, new gate
surface) — and the gate ALSO runs on the touched trainer (156/158
precedent). Probe: `probe_192_grad.py` modeled on
`probe_190_grad.py` + `probe_166_grad.py` — (b) reproduces 169(c);
all three (c) phases' param counts 1,190,918; weight-equality max
abs diff 0.0 across `--init-from` at BOTH links; loss continuity
diff 0.0 at both links; fresh moments at both links; fine-tune
loss falls in 5 steps at both links (166: 6.648 → 4.030); router
connected at both fine-tune starts (superchunks > 1.5 at probe
scale); phase-1 code smoke reproduces 190's (c)-phase1 smoke
(instance value 14.5397, assert the 190 re-based window
14.49–14.59); phase-1.5 code smoke is a NEW measurement (record,
do not assert — 172-paired precedent); generator smoke test at
probe scale (a small generation run that produces a kept corpus,
pass rate + overlap + self-code val all recorded, prompts
train-only); gate-off / loop-off ablations as in 169; leak gates
PASS, leaky controls FAIL. LR probe: none (see NOT-included list).
If phase 1.5 or phase 2 diverges at 5e-3, stop and diagnose; do
not re-probe endlessly (186 KILLED-branch precedent).

**GENERATION-THROUGHPUT NOTE (for the impl agent, measured at
probe scale, not assumed): sampling 204,800 chars × 4 legs
(2 seq × 2 seeds) is autoregressive and is the only new
wall-clock in this screen. Measure the throughput at probe scale
(batched prompts — batch 32 — is the expected shape; a single
prompt stream will be far too slow) and record chars/sec + the
projected generation time in the candidate file. If the projection
exceeds ~30 min total, the impl agent says so before the screen
is marked done — the screen script budgets generation explicitly
and the driver does not launch a batch whose generation step is
unmeasured. The generation wall-clock is reported separately from
the per-step training cost bound.**

**SMOKE NOTE (190 lesson, Dec 8 ~15:16 EST): the (c)-phase1 smoke
is NOT a new measurement — the build, corpus, and vocab are
identical to 190's phase 1. Assert the 190 re-based window
14.49–14.59 (instance value 14.5397 ± 0.05). The (c)-phase1.5
smoke IS new (self-generated corpus): record it, do not assert
it (172-paired precedent).**

**SUMMARY-BUG WARNING (186 + 190 lessons — read before writing the
screen script): the run-186-screen.sh summary formats
`d.get('test_perplexity'):.4f`, but result JSONs carry
`test_eval_loss` / `test_accuracy` and NO `test_perplexity` key —
`None:.4f` raises TypeError and the wrapper writes a FAILED marker
on a clean batch. The run-190-screen.sh summary crashed at
`{_v100:.4f}` because the 100-step seq-256 legs record
`val_at_100=None`. In THIS screen the phase-1 and phase-1.5
seq-256 legs are 100 steps — the step-100 eval IS the final eval,
so `val_at_100` is None on those legs by construction (the same
shape as 190). Rule: NEVER format a diagnostic that can be None
on a subset of legs — guard every formatted diagnostic with a
default (e.g. `f"{x:.4f}" if x is not None else "n/a"`) or skip
the field for legs whose step count equals the eval interval. Use
`test_eval_loss`, never `test_perplexity`. The summary ALSO reports
the three mechanism diagnostics from the generation sidecars (pass
rate, overlap, self-code val) — read them from the sidecar JSONs,
never from a formatted leg field. Audit the summary block against
the actual JSON keys before the script is marked done.**

**SMOKE-ASSERT WARNING (188 lesson, Dec 8 ~11:02 EST — read before
writing the screen script): run-188-screen.sh used `set -uo
pipefail` with NO `-e`, so a failed smoke assert did not abort the
batch — the assert fired and the batch ran on. A smoke assert that
cannot stop the batch is a comment, not a gate.
run-192-screen.sh must make smoke asserts fatal (`set -e` or an
explicit exit after the assert).**

Sync list must name EVERY file the impl touches (181 lesson — the
hand-maintained sync set is still the most common launch failure
mode): the mixed-loader file(s) / vocab-override file, the
generator script, `train_hnet_charlm.py`, `leak-check.py`,
`probe_192_grad.py`, `run-192-screen.sh`, `screen-protocol.sh`.
The screen agent md5-verifies the full sync list on the instance
before launch.

### Implementation notes (Q-impl-192 — left for the impl agent)

## Screen

`scripts/cpu-screen/run-192-screen.sh` (modeled on
run-190-screen.sh, standard AWS CPU-instance fire-and-forget path):
control smoke30 (comp101 perblock, must reproduce 14.2867), H-Net
smoke30 (must reproduce 13.9129), leak gates for all four arms must
PASS (including the phase-1.5 build on its generated corpus), leaky
controls must FAIL, grad probe + weight-equality at both links +
router-connected check at both links + phase-1 code smoke (assert
14.49–14.59, the 190 re-based window) + generator smoke test,
(b)/(c)-phase1/(c)-phase1.5/(d) smoke30s (gate diagnostics present,
step-cost bound 3.0× vs the (a) smoke — the 169 precedent), then
Screen A (seq-64: (a)/(b) 800 steps, (c) phase 1 400 steps on code
+ generation + phase 1.5 400 steps on verified self-code + phase 2
400 steps on WikiText, (d) 400 steps) + Screen B (seq-256: (a)/(b)
200 steps, (c) phase 1 100 steps on code + generation + phase 1.5
100 steps on verified self-code + phase 2 100 steps on WikiText,
(d) 100 steps), arms (a)/(b)/(c)/(d), seeds 0 + 1, `--eval-every
100` (the val@100 signature for the §4 speed check — note the
phase-1 and phase-1.5 seq-256 legs are 100 steps, so no val@100
fires on those legs; the summary must guard the None, see the
warning above), protocol-v2 tokens-matched for (a)/(b) (409,600
chars/leg); (c) total 614,400 chars/leg (204,800 real code +
204,800 verified self-code + 204,800 WikiText); (d) 204,800
chars/leg (the protocol-v2 assert runs for (a)/(b) ONLY; (c)'s
split and (d)'s token budget are asserted separately in the
script, and the deviation is flagged in the script header so no
later reader "fixes" it back). 29 result files (5 smokes + 24 legs:
(a) 4, (b) 4, (c) phase-1 4 + phase-1.5 4 + phase-2 4, (d) 4) +
4 generation sidecar JSONs (not result files — reported in the
summary, collected with the batch). Expected ~2–2.5h / ~$1.50–2.00
on the CPU instance (the phase-1/1.5 legs are code-eval
diagnostics; the phase-2 legs are verdict-bearing; generation
wall-clock is additional and budgeted from the impl's probe-scale
measurement). GATED on Q-impl-192 being driver-verified DONE (170
precedent). Launch goes through the standard fire-and-forget
launcher (the Dec 8 singleton guard is in the launch path — the
driver watches for the "singleton check" line on this screen's
launch, per the Q-pipeline-singleton-guard close-out).

Follow-up (not a candidate, for the driver): if the adds-transfer
branch fires (gap ≥ 1.03), the next question is whether the
verifier can be strengthened — executing generated functions
against held-out asserts instead of a syntax check — because a
syntax-only filter passing at > 0.95 would mean the current
verifier is vacuous and the gain came from plain self-distillation.
If the gap reproduces 190's (0.83–1.03) with high overlap (> 0.8),
the self-rewrite line closes as the 155 shape (memorized
repetition) and the assessment's candidate 3 (warm-start across
scale) is the remaining Terminal-RSI idea to revisit — as a cheap
matched pair at proof scale, not a screen. If (c) ties (d), the
self-rewrite line closes and the live lead stays 190's 50%
curriculum (0.9322), with 191's short-phase result as the other
open question on that stack.

## Sources

- Terminal-RSI assessment (Dec 8, 2026):
  `research/terminal-rsi-assessment-2026-12-08.md` — full read of
  arXiv 2610.22192v3 (main body + methods). RSR-1 +18.40 points
  on TB 2.1 (largest single gain, plain SFT on verified
  self-outputs); final RPR-2 +0.00 on TB 2.1; direct PPO from base
  −3.39; no ablations; checkpoint selection on test benchmarks;
  candidate 1 (verified self-rewrite on code) ranked first and
  explicitly recommended for one screen; candidates 2 and 3 held.
- Candidate 190 screen (Dec 8): LOCATED FINDING (sequential
  transfer, uniform + sequential beats interleave) — decisive
  (c)−(d) seq-256 gap 0.9322 vs 188's 0.5236 (+0.4086) at matched
  50/50 split; phase-1 code val 5.2584 / 6.6348; (d) 6.7972 /
  7.7921. Full spec + impl notes:
  `candidates/190-code-curriculum-wikitext.md`. This screen adds
  exactly one phase to 190's chain; the cross-screen gap
  comparison is the adjudication.
- Candidate 188 screen (Dec 8): mixed-corpus 50/50 LOCATED FINDING
  (transfer gap, mechanism narrowed) — (c) beats (d) by 0.5236 at
  seq-256, uniform buckets, does not hold at seq-64, loses to (b)
  by 0.92 at both screens; token-cost yardstick (b)−(d) −0.8548 /
  −1.4442; (d) 6.7972 / 7.7921. Full spec + impl notes:
  `candidates/188-mixed-corpus-wikitext-code.md`.
- Candidate 155 screen (Dec 4): recall-eliciting training
  intervention KILLED — repetition inert, copy probe flat
  ((c) 0.1773 vs control 0.1843 at seq-256), LongCE adds nothing
  over repetition alone. The memorization counter-evidence for
  the self-rewrite phase; the overlap diagnostic is what separates
  this screen from 155.
- Candidate 133 screen (Dec 2): dynamic copy channel KILLED —
  gate open, copy-off gaps 0.43/0.77, but rare-token copy accuracy
  0.012–0.026 vs unigram 0.0999. The frequent-token-skew
  counter-evidence for self-generations.
- Candidate 166 screen (Dec 4): seq-256 pretrain → seq-64
  fine-tune, same domain, 37% efficient; `--init-from` (weights
  only, fresh moments), `--save-final`, `--eval-at`; deviation (c)
  — pretrained router chunks coarsely at probe scale (superchunks
  1.75), stays connected at screen scale (4.25 / 3.9). The
  one-link chain this screen extends to two links.
- Candidate 175 screen (Dec 6): code-domain ordering KILLED as a
  direction, secondary LOCATED FINDING — (d) 169(c) on code 4.3220
  / 4.9041 at full tokens. Corpus path
  `data/code-py/{train,valid,test}.txt`, `--lm-data code`.
- Candidate 169 screen (Dec 5): 168(d) + deep decoder — LOCATED
  FINDING at seq-256 ((c) 6.3479 beats (b) 6.4645 by 0.1166 and (d)
  6.4568 by 0.1089, no give-back at seq-64). Best seq-64 config
  (5.9423, tied with 163(c)).
- Candidate 181 screen (Dec 7): cross-window state carry-over
  actively hurts at seq-64 — KILLED. Weights transfer
  (`--init-from`) is not state carry; the distinction is stated
  in "What 155/166/175/188/190 just measured".

## Verdict (filled by the driver after the screen)

## Result
