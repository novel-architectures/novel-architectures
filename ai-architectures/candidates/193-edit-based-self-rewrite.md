# Candidate 193 — Edit-based self-rewrite: one good line at a time, inside real code

> Design batch 193, Dec 8, 2026 (~23:50 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> TWO candidates this round (193 edit-based self-rewrite, 194 length
> curriculum) — see candidates/193-design-report.md for why these two
> survive scrutiny and what was rejected. Big-idea round continues
> (Thomas, Dec 7): whole new shapes, not tweaks — and the live lead is
> still the data domain, not another architecture piece (190/191 closed
> the code dose x phasing 2x2; 192 deferred on a broken generator).

## Name

Edit-based self-rewrite on code, inserted into the 190 curriculum: instead
of asking the phase-1 model to freely generate 256 chars of code (192,
which failed — the model writes trivial fragments that pass the verifier
at 2.2%), ask it to rewrite ONE line at a time inside a real code
fragment, verify each rewritten line by splicing it back into the real
fragment, and train the phase-1.5 step on fragments whose accepted lines
are model-written. Does the model's own verified output add transfer over
the plain 190 curriculum when the model is only ever asked to write one
line in real context?

## Core mechanism (in plain words)

192's generator failed in two measured ways: its generations pass the
tolerant verifier at 2.2% while real code passes at 27%, and its own
generations are far easier than real code (self-code val 2.32 vs real-code
val 5.26) — the model writes trivial fragments. The diagnosis is about
sustained coherence: a 1.2M-param model trained 400 steps cannot hold
256 chars of code together, so a free continuation drifts off the rails
and the parse fails. But the same model might be able to write ONE good
line when the surrounding code is real: the line is short, the prefix is
real code that anchors the syntax, and the suffix (the rest of the real
fragment) constrains what fits. So change the generation unit from a
256-char free continuation to a single line, and change the verification
unit from the continuation alone to the whole fragment with the line
spliced in. The kept corpus is real fragments with model-written lines
accepted wherever they parse — the model never has to sustain coherence,
and the filter stays honest because a bad line breaks the fragment's
parse. This is a genuinely different generator, not a different verifier:
different generation unit, different conditioning, different verification
unit, different corpus construction. The verifier is 192-rework's pinned
tolerant predicate, unchanged.

## Why this, why now

- This is the one direction the 192-rework deferral leaves open, stated
  in its own verdict: "a second rework would need a different generator,
  not a different verifier." The tolerant verifier is fixed (real code
  0.3% -> 27%) and the question is untested, not disproven. An
  edit-based generator is the different generator: it attacks the
  measured failure (the model cannot write 256 coherent chars) at the
  granularity where the model might succeed (one line in real context).
- The throughput failure has a structural fix, not just a hope. The
  192 probe measured 37.63 chars/s on a T4 for a 1.19M-param model —
  roughly 40-300x below what the hardware should do. The cost driver
  is the per-token full-prefix re-encode: this codebase has no KV
  cache, so every generated token re-runs the forward over the whole
  prefix, and the H-Net forward is a Python chunk loop, so the cost
  per step scales with the number of chunks in the prompt. Three
  changes attack that cost structurally: (1) short prompts (~64 chars,
  ~16 chunks) instead of 288-char prompts (~70 chunks) — ~4x cheaper
  per step; (2) ~40 steps per line instead of 256 per continuation —
  ~6x fewer steps per draw; (3) batch 128 independent line-rewrites
  instead of 32 continuations — the per-step overhead amortizes across
  4x more draws. Combined, the raw generation rate should rise ~100x
  before pass-rate differences. The gate measures it; if it does not,
  193 defers with a measurement, exactly as 192 did.
- The dose question is pre-answered by 191, not re-asked: a 10% phase
  is not worth measuring. The edit generator's model-line fraction f
  (the share of corpus chars that are model-written) is the dose of
  self-generated content, and the screen proceeds only if f >= 0.10 —
  that is a gate condition, not a hope. At the expected acceptance
  rate (~0.3, if the model writes one good line in three tries), f is
  ~0.30, comparable to 191's 25% dose, which kept 45% of 190's gain.
- The counter-evidence is named first, because it is strong: the
  192 probe's self-code val (2.32 vs real-code 5.26) says the model's
  generations are trivial even when they are short — the model may
  write trivial LINES too, and a trivial line that parses is still a
  trivial line. The accepted-line self-val diagnostic (below) is the
  instrument that catches this: if accepted lines are trivial, the
  screen nulls with a located reason, not a mystery. And the model's
  line-level ability is genuinely unmeasured: 192 never asked it to
  write one line in real context. The honest prior is a gate failure
  or a null, not a pass — the screen's product is the generator
  question itself.
- Honest expectation, stated before the screen: a PASS is essentially
  impossible. (c) would need the self-code phase to buy back the
  ~0.51 token-law cost vs (b) PLUS 0.10 over it, from a phase that is
  ~30% model-written lines and ~70% real code — and 190's (c) already
  loses to (b) by 0.512 with a pure-real-code phase. The screen's
  product is whether the model's own verified lines add ANY transfer
  over real code (gap vs 190's 0.9322), and whether the model can
  write one good line at all.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).

### The edit generator (this candidate's mechanism — everything else reuses 192)

Source fragments: real code from TRAIN only
(`data/code-py/train.txt` — never valid/test), cut into fragments of
~256 chars at line boundaries (whole lines only, 5-8 lines per
fragment). Seeded by the leg seed (same leg seed -> same fragments ->
same corpus, reproducible). Fragment source split recorded per batch in
the sidecar (train only; a valid/test fragment is a leak, screen
stops — unchanged from 192).

For each fragment, for each line position i (skipping the first and
last lines, which the verifier drops anyway):

1. Prompt = the real lines before line i, line-aligned, ending at a
   newline, ~48-96 chars (2-4 lines; the re-impl pins the exact
   target length, 32-96 chars). The prompt is real code — it anchors
   the syntax.
2. Generate ONE line: temperature 0.8, max ~64 chars, stop at the
   first newline (the re-impl pins the exact cap, 48-80 chars).
   Seeded by leg seed. Batch 128 independent line-rewrites per
   forward batch (the re-impl may raise the batch on GPU if the gate
   measurement shows it helps throughput; the gate's measured
   chars/s is what counts, not the batch size).
3. Splice the generated line into the fragment at position i
   (replacing the real line), then run the pinned tolerant verifier
   on the WHOLE fragment: drop the fragment's first and last lines,
   `textwrap.dedent` the remainder, `ast.parse` / `compile()` must
   succeed, and the triviality guard must hold (>= 48 chars
   non-comment AND at least one line with an assignment, call, or
   keyword — the 192-rework predicate, unchanged; the re-impl reuses
   it, does not re-derive it).
4. If the fragment parses with the generated line, the generated line
   is ACCEPTED (it stays in the fragment). If not, the real line
   stays. Either way the fragment keeps its other lines for their
   own positions — acceptance is per line, independent.

Kept corpus: the fragments after all positions are attempted, written
as RAW text (indentation as generated for accepted lines, as real for
kept real lines; dedent stays verifier-internal only — training on
dedented code would change the indentation distribution vs real code,
192-rework precedent). Quota UNCHANGED: 204,800 chars per leg
(fragment chars, not model-written chars). The phase-1.5 step counts
are unchanged (400 steps seq-64 / 100 steps seq-256), so the (c) arm
still totals 614,400 chars/leg and the 190 comparison stays exact.
Dose is 191's closed question; this screen does not re-ask it — except
through f, the model-line fraction, which is the dose OF SELF-GENERATED
CONTENT and is gated (see below).

Model-line fraction f: the share of kept-corpus chars that are
model-written (accepted lines). Measured per leg, recorded in the
sidecar. Expected ~0.30 at acceptance ~0.3 (each accepted line
replaces a real line of similar length). f < 0.10 -> the screen
DEFERS (dose-too-low, 191's line: a 10% phase is not worth measuring)
— pre-registered gate condition, not a judgement call at screen time.

### Generation hardware — Kaggle GPU, generation step only (unchanged from 192-rework)

- Generation runs on a Kaggle GPU kernel (free tier, T4) — one kernel
  for all four legs, sequential batches inside it. The 4 phase-1
  checkpoints (~5 MB each, the SAME kept 400-step seed-0 checkpoint
  sha a474178205ece857 for the probe; per-leg checkpoints for the
  screen) are uploaded; the 4 kept corpora + sidecars are downloaded.
  Training stays on the AWS CPU instance exactly as specified. Dec 7
  rule: Kaggle first; the AWS GPU instance is the fallback ONLY if
  Kaggle cannot run the generation kernel, and that fallback needs a
  driver call, not an impl-agent improvisation.
- Kaggle quota: generation is ~0.5-1.5 h of GPU time against the
  30 h/week quota (guard limit 42,000 s); the driver checks quota
  before launch as usual.
- The screen script's generation step becomes a Kaggle push + poll +
  download (the re-impl writes it; the CPU instance never generates).
  The phase-1 legs run first on CPU; generation starts once the
  phase-1 checkpoints exist (per-leg dispatch as each phase-1 leg
  completes, or one batch after all four — the re-impl picks the
  simpler shape that the screen script can express reliably).

### Sidecar — 192-rework fields, re-based for the edit generator

Per-leg sidecar JSON keeps: prompts drawn, kept/dropped, pass rate,
verbatim-overlap fraction, self-code val, checkpoint sha, generation
seconds, chars/sec, prompt_source_split=train, the pinned verifier
predicate, `generation_hardware` ("kaggle-gpu" + kernel id). CHANGED
or ADDED for the edit generator:

- `lines_attempted`, `lines_accepted`, `line_acceptance_rate`
  (p_line) — the per-line pass rate, the generator's headline number.
- `model_line_fraction` (f) — share of kept-corpus chars that are
  model-written.
- `accepted_line_overlap` — 32-char n-gram overlap of ACCEPTED
  model lines vs train code (see Diagnostics; the whole-corpus
  overlap is void for this candidate — the corpus is mostly real
  lines by construction).
- `accepted_line_self_val` / `real_line_val` — val of the phase-1
  model on accepted lines vs on the real lines they replaced (see
  Diagnostics).
- `fragment_strict_pass_rate` — share of kept fragments passing
  whole-fragment `ast.parse` (diagnostic only; expect low, fragments
  start/end mid-statement — recorded, not a gate).

## Feasibility gate (pre-registered — measured BEFORE the screen is marked done)

The re-impl agent measures all six gate items and records them in
`logs/impl-193.md`. The driver adjudicates the gate from those
numbers; the screen is marked done ONLY if all six pass. Any failure
-> screen deferred (GENERATION-INFEASIBLE or DOSE-TOO-LOW), verdict
deferred, NOT killed — same as the 192 adjudication.

1. **Device assert (NEW — the 192 probe's unexplained number).**
   In the Kaggle probe kernel, `torch.cuda.is_available()` must be
   True AND the model parameters must actually be on CUDA
   (`next(model.parameters()).is_cuda`), logged with the device
   string. If the model runs on CPU in the kernel, the throughput
   numbers below are CPU numbers and the gate is NOT adjudicated
   from them — the probe is fixed and re-run, not failed. The 192
   probe recorded device "Tesla T4" with 37.63 chars/s and no
   device assert; this gate exists so 193 never has to guess which
   device its throughput was measured on.
2. **Real-line calibration of the pinned verifier** (n >= 300 real
   lines spliced into real fragments, same fragment shape as the
   edit generator): the fragment-with-real-line must parse at a rate
   R in **[0.20, 0.50]** (192-rework gate 1 measured 0.27 for the
   same predicate on continuations; the line-splice variant
   re-measures it — same predicate, different application). Outside
   -> the predicate is mis-pinned for this application; re-pin once,
   re-measure, or defer.
3. **Model-line acceptance rate** from the actual phase-1
   checkpoint (the kept 400-step seed-0 checkpoint, sha
   a474178205ece857; >= 128 line draws, temp 0.8, line-aligned
   prompts, pinned verifier, ON the Kaggle kernel): must be
   **p_line >= 0.10**. Below -> the model cannot write one good line
   in real context either; the generator question closes at line
   granularity and the screen defers.
4. **Drawn throughput** (same Kaggle probe run, batch 128 or the
   re-impl's tuned batch): must be **>= 800 chars/s** (drawn
   model-written chars per second, counting all attempted lines).
5. **Projected total generation** (4 legs, one line draw per line
   position, ~5,120 draws/leg at ~40 chars/draw = ~204,800 drawn
   chars/leg, at measured drawn throughput): must be **<= 60 min
   total**. (Budget re-based from 192-rework: generation runs on GPU
   in parallel with nothing else, 60 min is <= 1/3 of total screen
   wall-clock ~2.5-3.5 h. Note the projection does NOT depend on
   p_line — one draw per line position regardless of acceptance — so
   gates 3 and 5 test different things: acceptance and speed.)
6. **Dose gate — model-line fraction** (same probe run, computed
   from the accepted lines over the attempted fragments): must be
   **f >= 0.10**. Below -> DOSE-TOO-LOW, defer (191's line: a 10%
   phase is not worth measuring). f is expected to track p_line
   closely (each accepted line replaces a real line of similar
   length); if they diverge by > 0.10, record why (e.g. accepted
   lines systematically shorter than real lines) and adjudicate on
   f, the dose that matters.

Screen-script gate (runs at launch, same shape as 192-rework): the
first leg's generation must accept > 0 in 128 draws AND project
<= 60 min total AND reach f >= 0.10 on its first 50 fragments, or the
screen stops GENERATION-INFEASIBLE / DOSE-TOO-LOW.

## Diagnostic bands — re-based on the real-line calibration

The 192-rework bands are re-based from continuations to lines,
anchored on the measured real-line pass rate R (re-impl's number,
expected ~0.27):

- **Filter does work:** p_line in [0.03, R]. Accepted lines pass
  below the real-line rate (the model is worse than real code) but
  well above zero — the filter separates valid from invalid lines.
- **Filter vacuous:** p_line > R + 0.17 (i.e. > ~0.44 if R = 0.27).
  Lines passing MORE than real lines means the filter is not
  discriminating (e.g. the triviality guard failed and comments
  pass, or the predicate is broken). A null under a vacuous filter
  does not test the RSR claim — verdict records that.
- **Filter too strict / lines too broken:** p_line < 0.03. (The gate
  already requires >= 0.10 at re-impl time, so this firing at screen
  time means the screen's lines differ from the probe's — record and
  defer, do not verdict.)
- **Accepted-line overlap (REPLACES 192's whole-corpus overlap):**
  32-char n-gram overlap of ACCEPTED model lines vs train code.
  > 0.8 = the model copies real lines, doesn't write them (the 155
  shape at line granularity — the self-rewrite line closes as
  copying, not generation); < 0.5 = novel lines, genuine negative on
  a null. The WHOLE-CORPUS overlap is void for this candidate — the
  corpus is mostly real lines by construction, so it will be high by
  design, and it must not be read as a 155 signal.
- **Accepted-line self-val (REPLACES 192's self-code val):** val of
  the phase-1 model on accepted lines vs on the real lines they
  replaced. 192's diagnostic was self-code val 2.3235 vs real-code
  val 5.2584 — generations far easier than real code. If accepted
  lines show the same shape (accepted-line val << real-line val by
  > 1.0), the model writes trivial lines even in real context — the
  generator is broken at line granularity too, and a screen null
  reads as a generator null, not a transfer null. If accepted-line
  val is within ~0.5 of real-line val, the accepted lines are
  real-code-difficult, and a screen null is a genuine transfer null.

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) The candidate: code phase (400 steps seq-64 / 100 steps seq-256 on
code, union vocab, 204,800 code chars/leg) -> EDIT self-code phase
(400 steps seq-64 / 100 steps seq-256 on the edit-generated corpus,
204,800 chars/leg, f model-written) -> WikiText phase (400 steps
seq-64 / 100 steps seq-256, 204,800 WikiText chars/leg). Two
`--init-from` links (phase 1 -> phase 1.5 -> phase 2, same seed at
each link, weights only, fresh optimizer moments — the 166 mechanism).
Total 614,400 chars/leg, same as 190/191/192.

(d) WikiText-only control at matched tokens: 204,800 WikiText chars
(400 steps seq-64 / 100 steps seq-256), = 190's (d). Anchors 6.7972 /
7.7921.

Phase-1 code val diagnostic: 190's phase-1 anchors 5.2584 / 6.6348
(half tokens). The (c) phase-1 legs are evaluated on code valid
(diagnostic, not verdict-bearing).

## Bars (protocol v2, computed per screen)

- Seq-64 bar: re-measured (a) seq-64 mean - 0.5. Expected 5.7737
  (from (a) 6.2737).
- Seq-256 bar: re-measured (a) seq-256 mean - 0.5. Expected 6.4980
  (from (a) 6.9980).
- The 6.46 figure in older specs is stale (172 lesson: it came from an
  older (a) mean of 6.96); the script computes 6.4980 from the
  re-measured (a). Do not quote 6.46 as the bar.

## Verdict

Decisive quantity: the (c)-vs-(d) seq-256 gap ((d) minus (c), ppl,
positive = (c) beats (d)), two-seed mean, per-seed gaps alongside.
Cross-screen comparator: 190's gap 0.9322 (plain real-code sequential
curriculum, same tokens, same arms). The marginal value of the edit
self-rewrite phase is gap - 0.9322. The model-line fraction f is
recorded alongside every branch (a gap measured at f = 0.15 is a
different dose than one at f = 0.40 — compare against 191's dose
curve, not in a vacuum).

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both bars
  (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU proof (Kaggle
  first, Dec 7 rule — AWS only if Kaggle cannot run it; d=128, 1500
  steps, bar beat H-Net 3.713). Honest expectation: essentially
  impossible (see "Why this, why now").
- ADDS TRANSFER (located finding): (c)-vs-(d) seq-256 gap >= 1.03 —
  the edit self-rewrite phase adds >= 0.10 over 190's 0.9322. The
  model's own verified lines add transfer over real code. Record f
  and the accepted-line diagnostics; the follow-up is whether the
  verifier can be strengthened (executing generated functions against
  held-out asserts, 192's follow-up, now testable on lines).
- NO ADDED TRANSFER (located finding): gap in 0.83-1.03 — the edit
  phase reproduces 190's gap within 0.10. Self-rewrite adds nothing
  measurable over real code at this dose. If accepted-line overlap
  > 0.8, the line closes as the 155 copy shape; if < 0.5, it closes
  as a genuine transfer null with a working generator.
- DILUTES (located finding): gap in 0.10-0.83 — the edit phase keeps
  some of 190's transfer but less than plain real code. The
  model-written lines actively cost transfer vs real code (the 181
  shape, in data form). Record f: if f is low, the dilution may be a
  dose artifact (too few model lines to matter, too many real lines
  displaced — no, dilution at low f would be strange; record the
  shape honestly either way).
- KILLED: gap < 0.05 at seq-256 — the edit self-rewrite phase adds
  nothing beyond its tokens. The self-rewrite line closes in edit
  form; the remaining Terminal-RSI idea is the assessment's
  candidate 3 (warm-start across scale), gated by the assessment's
  own condition (revisit only if candidate 1 shows the paper's ideas
  have legs — a 193 null does NOT show legs, so candidate 3 stays
  ungated).
- INCONCLUSIVE: gap in 0.05-0.10 at seq-256; no third seed (156/158
  precedent). If the gap is smaller than the seed spread, the paired
  re-screen (171-paired precedent, common-init pairing) is the
  resolution, not a third seed.
- LONG-RANGE (fires alongside whichever gap branch applies):
  (c)-vs-(d) bucket profile shows late-bucket concentration (buckets
  3-4 CE improves relative to bucket 2 by >= 0.03 nats, the 176
  signature) — the edit phase teaches durable long-range structure.
  Three uniform profiles in a row (188, 190, 191) say this will not
  fire; if it does, it revives the mechanism claim.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; (d) vs 190's
(d) ±0.10; phase-1, phase-1.5 and phase-2 param counts differ (all
must be 1,190,918 — the union-vocab build); `--init-from`
weight-equality fails at EITHER link (max abs diff > 0 between the
checkpoint and the next phase's init — 166's check, now at two
links); the fine-tune router disconnects at either link (superchunks
-> ~1 in a phase-2 or phase-1.5 leg — 166 deviation (c)); the leaky
control passes the gate (blind gate); step cost > 3.0x the (a) smoke
(operational bound — the 163/183 lesson: if the instance re-measure
contradicts the bound by > 10%, re-base the bound from the instance
measurement, do not kill on the estimate); phase 2 diverges at the
control lr at smoke scale (no lr re-probe; diagnose, do not re-probe
endlessly); the (b)-(d) yardstick lands wildly outside 189's measured
-0.2499 / -0.5511 (±0.15 band — a measurement the screen cannot
explain, record and defer, do not verdict on a broken yardstick);
the phase-1.5 DATA leak gate fails (> 0.02 sampled 32-grams vs code
valid+test — 192's gate, unchanged); the generation gate in the
screen script fails on the first leg (accept 0 in 128 draws, project
> 60 min, or f < 0.10 on the first 50 fragments — stop
GENERATION-INFEASIBLE / DOSE-TOO-LOW, do not verdict).

## What 190/191/192 just measured (why this is not a repeat)

- 190 measured the sequential curriculum gap (0.9322 @ 50%) with a
  PURE real-code phase. 193's (c) differs from 190's (c) ONLY in the
  middle phase: edited self-code instead of more real code. Same
  tokens, same links, same comparator — the difference IS the
  experiment.
- 191 measured the dose curve for the sequential form (0.4192 @ 25%)
  and set the "10% not worth measuring" line that 193's dose gate
  enforces. 193 does not re-ask dose; it asks whether self-generated
  lines add transfer AT a measured dose f.
- 192 measured the FREE generator's failure (p_gen 0.0219, trivial
  fragments, 37.63 chars/s) and deferred. 193 does not re-propose
  free generation, does not touch the verifier, and does not ask for
  a second rework of 192 — it is a different generator answering the
  same transfer question. If 193's gate fails on p_line, the
  generator question closes at line granularity too, and that IS a
  new measurement (the model cannot write one good line), not a
  repeat of 192's (the model cannot write 256 good chars).
- 155/178/184 (copy/repetition) do not close this: the accepted-line
  overlap diagnostic adjudicates copying at line granularity, and a
  low-overlap null is a genuine transfer null, not a copy null.
- 181 (state carry actively hurts) does not apply: no state is
  carried; the conditioning is the real prefix lines in the prompt,
  which is ordinary autoregressive conditioning, not a carried state.

## NOT-included list

- Free 256-char continuations (192, deferred — not re-proposed).
- A second verifier rework (brief: a second rework needs a different
  generator, not a different verifier — this IS the different
  generator; the verifier is 192-rework's, unchanged).
- Higher temperature / nucleus sampling on the free generator (does
  not fix 256-char coherence; lower temperature reduces diversity
  toward the 155 shape; the failure is sustained coherence, not
  sampling).
- Greedy / temp-0 generation (same reason, plus lower diversity
  pushes overlap up).
- Shorter free continuations, 64 chars (192-rework rejected: worse
  chars/s — prompt overhead per generated char rises — and the kept
  fragment would be dominated by the dropped first/last lines. The
  edit generator's ~40-char line is NOT this option: the line is
  conditioned on real prefix lines and verified by splicing into a
  real fragment, so the kept text is a real fragment with one model
  line, not a 64-char fragment dominated by dropped lines).
- Training on dedented text (changes the indentation distribution vs
  real code — 192-rework precedent; dedent stays verifier-internal).
- Verifying prompt+continuation (the prompt is real code and would
  carry the parse — vacuous by construction).
- A smaller self-code phase (confounds dose with self-rewrite; 191's
  lesson says a small phase is not worth measuring — full 204,800-char
  phase kept, dose gated on f instead).
- AWS GPU for generation instead of Kaggle (held as fallback per the
  Dec 7 Kaggle-first rule; only if Kaggle cannot run it,
  driver-called).
- KILL 192's question (rejected — the transfer question is untested,
  not disproven, and a feasible generator variant exists that
  preserves the exact question).

## Implementation

- Reuse everything verified: the 192 two-link `--init-from` chain,
  probe (`probe_192_grad.py` — re-run, do not re-derive; the (c)
  build is the same union-vocab build), leak gates, smokes,
  `run-192-screen.sh` structure, `--lm-data-file`. The ONLY new code
  is the edit generator (`scripts/generate-193-edit-code.py`) and the
  screen script's generation step.
- Pin the edit-generator parameters in `scripts/generate-193-edit-code.py`:
  fragment length (~256 chars, line boundaries), prompt length
  (32-96 chars, pinned), line cap (48-80 chars, pinned), temperature
  0.8, batch 128 (tunable on GPU per the gate measurement). Reuse the
  192-rework verifier predicate verbatim (import it, do not copy it —
  one predicate, one calibration).
- Measure the gate (all six numbers incl. the device assert) with a
  SMALL Kaggle probe kernel first: device assert + throughput ramp
  (batch 32/128/256) + >= 128 line draws from the kept 400-step
  seed-0 checkpoint + real-line calibration (n >= 300, local, no GPU
  needed). Record in `logs/impl-193.md`. If Kaggle cannot run the
  probe, report back to the driver — do not improvise AWS GPU.
- Rewrite the screen script's generation step as Kaggle push + poll +
  download (the CPU instance never generates); keep the feasibility
  gate inside the script (first-leg generation must accept > 0 in 128
  draws, project <= 60 min, and reach f >= 0.10 on its first 50
  fragments). Keep the summary None-guards (190 lesson),
  `test_eval_loss` never `test_perplexity` (186 lesson), fatal smoke
  asserts (188 lesson). Update the sync list for the Kaggle step
  (181 lesson: kernel script + upload/download helpers are new
  sync-list entries).
- Expected screen cost: training ~2-2.5 h / ~$1.50-2.00 on the CPU
  instance (unchanged from 192) + Kaggle GPU generation ~0.5-1 h
  (free, quota-counted). Generation wall-clock no longer counts
  against CPU-instance time.

## Screen

`scripts/cpu-screen/run-193-screen.sh` (modeled on run-192-screen.sh
as reworked, CPU-instance fire-and-forget path, plus the Kaggle edit-
generation step between the phase-1 legs and the phase-1.5 legs):
control smoke30, H-Net smoke30, leak gates all arms (incl. phase-1.5
build on its edit-generated corpus), leaky controls FAIL, grad probe
+ weight-equality at both links + router-connected at both links +
phase-1 code smoke (14.49-14.59) + generator smoke test (edit
generator: >= 1 accepted line in 32 draws on the probe checkpoint),
(b)/(c)-phase1/(c)-phase1.5/(d) smoke30s, then Screen A (seq-64) +
Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 30 result
files (6 smokes + 24 legs) + 4 generation sidecars. GATED on
Q-impl-193 being driver-verified DONE AND the six-number feasibility
gate passing (device assert, real-line rate in [0.20, 0.50], p_line
>= 0.10, drawn throughput >= 800 chars/s, projected total <= 60 min,
f >= 0.10). Any gate failure -> DEFERRED GENERATION-INFEASIBLE or
DOSE-TOO-LOW, verdict deferred, NOT killed.

Follow-up: if the adds-transfer branch fires (gap >= 1.03), the next
question is whether the verifier can be strengthened (executing
generated functions against held-out asserts); if the gap reproduces
190's with high accepted-line overlap (> 0.8), the self-rewrite line
closes as the 155 shape and the assessment's candidate 3
(warm-start across scale) is the remaining Terminal-RSI idea; if (c)
ties (d), the line closes and the lead stays 190. If the gate fails on
p_line, no second edit-generator variant is owed — the generator
question is closed at every granularity tried (256 chars, one line).

## Sources

- Original 192 spec: `candidates/192-verified-self-rewrite-code-curriculum.md`
  (incl. driver adjudication Dec 8 ~22:15 EST — GENERATION-INFEASIBLE
  as specified, verdict deferred, not killed).
- Rework spec: `candidates/192-rework-verified-self-rewrite.md`
  (tolerant verifier, feasibility gate, driver verdict Dec 8 ~23:45
  EST — DEFERRED GENERATION-INFEASIBLE).
- Impl record: `logs/impl-192.md`; rework impl: `logs/impl-192-rework.md`;
  decisive generation measurement: `logs/gen-192-real-seed0.json`
  (32 drawn, 0 kept, 33.59 chars/s) and
  `logs/gen-192-probe-gate.json` (320 draws, 7 kept, 1,018 kept chars,
  p_gen 0.0219, 37.63 chars/s, projected 16,586.6 min, self-code val
  2.3235 vs real-code val 5.2584, overlap 0.031, device "Tesla T4").
- 190 screen: LOCATED FINDING, gap 0.9322 (LESSONS.md Dec 8).
- 191 screen: dose scales the gain, 0.4192 @ 25% vs 0.9322 @ 50%;
  "a 10% phase is not worth measuring" (LESSONS.md Dec 8).
- Terminal-RSI assessment: `research/terminal-rsi-assessment-2026-12-08.md`
  (candidate 1 = verified self-rewrite; candidate 3 = warm-start
  across scale, gated on candidate 1 showing legs).

## Verdict (filled by the driver after the screen)

## Result
