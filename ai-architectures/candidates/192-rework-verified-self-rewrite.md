# Candidate 192 (rework) — Verified self-rewrite on code, inserted into the 190 curriculum

> Rework spec, Dec 8, 2026 (~22:15 EST). Design agent Q-design-192-rework.
> Local only, no AWS touched, no screen launched. This file REWORKS the
> generation step of `candidates/192-verified-self-rewrite-code-curriculum.md`
> only. Everything else in the original spec — arms, bars, anchors, verdict
> branches, the two-link `--init-from` chain, probe, leak gates, smokes —
> stands unchanged and is incorporated by reference. The original file is
> NOT edited: its driver adjudication (Dec 8 ~22:15 EST) stays intact there.
> Read the original spec first for the full arms/bars/verdict text; this file
> states what changed, why, and the pre-registered feasibility gate.

## Decision

**Rework, not kill.** The chosen variant: tolerant line-aligned verifier
+ full-size self-code phase (204,800 kept chars/leg, unchanged) +
**generation on Kaggle GPU (free tier, T4) for the generation step only**.
Training stays on the AWS CPU instance exactly as specified. The
Terminal-RSI transfer question is preserved exactly: same real-code and
WikiText tokens as 190, same (c)-vs-(d) gap comparator (0.9322), same
arms and bars. Kill 192 only if the re-impl's gate measurement fails
(see "Feasibility gate").

## Why the original generation step is dead (measured, not assumed)

Two independent blockers, both from `logs/impl-192.md` and
`logs/gen-192-real-seed0.json` (re-read from disk by the design agent):

1. **Strict verifier unsatisfiable by construction.** `ast.parse` on a
   256-char free continuation passes ~0.3% of REAL-code fragments
   (n=300) and 0/32 generations from the trained 400-step phase-1
   checkpoint (code val 5.2719 vs anchor 5.2584 — the model is properly
   trained; the verifier, not the model, is the blocker). A free
   continuation starts and ends mid-statement, so strict parsing is
   nearly unsatisfiable. The original spec's diagnostic bands
   (0.5–0.9 = "filter does work") are void: real code itself passes at
   0.3%.
2. **CPU throughput.** Batched generation measures 10.6 chars/s
   (probe, batch 32) to 33.6 chars/s (full checkpoint, batch 32).
   One 204,800-char leg needs 5.4 h at pass rate 1.0 (~1,800 h at the
   measured 0.003 rate); four legs 21.5 h at p=1.0 (~7,200 h at 0.003),
   vs the ~30-min generation budget.

CPU arithmetic kills every CPU variant, not just the original:

| variant | chars/s | pass rate | quota/leg | time/leg | 4 legs |
|---|---|---|---|---|---|
| original (strict, CPU) | 10.6–33.6 | 0.003 measured | 204,800 | ~1,800 h | ~7,200 h |
| tolerant verifier, CPU, full phase | 33.6 (best) | 0.33 (real-code rate, optimistic — generations will be worse) | 204,800 | 5.1 h | 20.4 h |
| tolerant verifier, CPU, quarter phase (51,200) | 33.6 (best) | 0.33 (optimistic) | 51,200 | 1.3 h | 5.1 h |
| tolerant verifier, CPU, tiny phase (12,800) | 33.6 (best) | 0.33 (optimistic) | 12,800 | 19 min | 77 min |

Even the rosiest CPU row (best throughput, generations passing like
real code, quarter phase) needs ~5 h — 10x the budget. The tiny-phase
row fits time but is not a screen: 191 showed dose scales the
curriculum gain sub-linearly (0.9322 @ 50% → 0.4192 @ 25%) and its
lesson is explicit — "a 10% phase is not worth measuring." A tiny
self-code phase would confound dose with self-rewrite and could not
answer the question. So: **CPU generation is infeasible at any phase
size worth measuring. Generation must move to GPU, or 192 dies.**

GPU plausibility (estimate only — the gate measures it): the model is
1.19M params, d=64. One batched forward (batch 32, seq ~288) is
~22 GFLOP; a Kaggle T4 should run it in ~5–20 ms/step eager, i.e.
~1,000–3,000 chars/s, roughly 30–100x the CPU rate. At 1,000 chars/s
and p_gen = 0.15, one 204,800-char leg needs ~1.37M drawn chars ≈
23 min; four legs ≈ 90 min worst case, ~30 min at p_gen = 0.33.
That is the same order as the budget, which is why the gate — not
this estimate — decides.

## The reworked generation step (exact)

### Prompts — line-aligned (changed)

- Prompt = a whole number of complete lines from TRAIN code only
  (`data/code-py/train.txt` — never valid/test), starting at a line
  boundary and ending at a newline, ~48 chars (2–4 lines; the re-impl
  pins the exact target length, 32–64 chars). The old prompt (first 32
  chars of a window, mid-line start) is dropped: it guaranteed the
  continuation began mid-statement.
- Seeded by the leg seed (same leg seed → same prompts → same corpus,
  reproducible). Prompt source split recorded per batch in the sidecar
  (train only; a valid/test prompt is a leak, screen stops — unchanged).

### Continuation — unchanged shape

- 256 chars, temperature 0.8, batch 32 (re-impl may raise the batch on
  GPU if the gate measurement shows it helps throughput; the gate's
  measured chars/s is what counts, not the batch size). Seeded by leg
  seed.

### Verifier — tolerant fragment parse (changed; this is the rework's core)

A continuation is KEPT iff all of the following hold on the
**continuation alone** (never prompt+continuation — the prompt is real
code and would carry the parse, which is vacuous by construction):

1. Drop the continuation's first line (may continue the prompt's last
   statement if it ends with an open bracket/backslash) and its last
   line (partial — cut mid-statement by the 256-char limit).
2. `textwrap.dedent` the remainder, then `ast.parse` / `compile()`
   must succeed.
3. Triviality guard (a verifier that passes comments is not a
   verifier): after stripping blank lines and full-line comments, the
   remainder must be ≥ 48 chars AND contain at least one line with an
   assignment, call, or keyword (`=` or `(` or `:` or a Python keyword
   — the re-impl pins the exact predicate and records it in the
   sidecar).

Measured anchor for this verifier shape (from `logs/impl-192.md`,
n=300/500 real-code fragments): drop-first+last-line + dedent passes
**33% of real code**. The re-impl re-measures the pinned predicate
(including the triviality guard) on real code before anything else;
that measured number replaces 0.33 in the gate below.

Justification for weakening the verifier (measured, not asserted):
the strict verifier measures nothing — real code passes at 0.3%, so
a strict pass/fail cannot separate a good generation from a bad one.
The tolerant verifier measures statement-level syntactic validity,
which is what a 1.2M-param char model can actually produce, and it
still discriminates: it rejects unbalanced parens/brackets, broken
indentation structure, incomplete statements, and garbage tokens.
The weakening vs the paper (unit tests → syntax) was already recorded
in the original spec; this rework weakens syntax-check further
(whole-continuation parse → fragment parse) for the measured reason
above, and the fragment-parse rate on real code (33%) is the
calibration that keeps the filter honest.

### Kept corpus — raw text, not dedented (changed detail)

- The kept fragment is written to the per-leg corpus file as RAW
  generated text (first/last lines dropped, indentation as generated).
  Dedent is a verifier-internal operation only — training on dedented
  code would change the indentation distribution vs real code.
- Quota UNCHANGED: 204,800 kept chars per leg. The phase-1.5 step
  counts are unchanged (400 steps seq-64 / 100 steps seq-256), so the
  (c) arm still totals 614,400 chars/leg and the 190 comparison stays
  exact. Dose is 191's closed question; this screen does not re-ask it.

### Generation hardware — Kaggle GPU, generation step only (changed)

- Generation runs on a Kaggle GPU kernel (free tier, T4) — one kernel
  for all four legs, sequential batches inside it. The 4 phase-1
  checkpoints (~5 MB each) are uploaded; the 4 kept corpora +
  sidecars are downloaded. Training stays on the AWS CPU instance
  exactly as specified. Dec 7 rule: Kaggle first; the AWS GPU
  instance is the fallback ONLY if Kaggle cannot run the generation
  kernel, and that fallback needs a driver call, not an impl-agent
  improvisation.
- Kaggle quota: generation is ~0.5–1.5 h of GPU time against the
  30 h/week quota (guard limit 42,000 s); the driver checks quota
  before launch as usual.
- The screen script's generation step becomes a Kaggle push + poll +
  download (the re-impl writes it; the CPU instance never generates).
  The phase-1 legs run first on CPU; generation starts once the
  phase-1 checkpoints exist (per-leg dispatch as each phase-1 leg
  completes, or one batch after all four — the re-impl picks the
  simpler shape that the screen script can express reliably).

### Sidecar — unchanged fields, one addition

Per-leg sidecar JSON keeps: prompts drawn, kept/dropped, pass rate,
verbatim-overlap fraction (32-char n-grams vs train code), self-code
val (phase-1 model on kept generations), checkpoint sha, generation
seconds, chars/sec, prompt_source_split=train. ADDED: the pinned
verifier predicate (exact code or a one-line description + the
real-code pass rate measured for it) and `generation_hardware`
("kaggle-gpu" + kernel id).

## Feasibility gate (pre-registered — measured BEFORE the screen is marked done)

The re-impl agent measures all four numbers and records them in
`logs/impl-192-rework.md`. The driver adjudicates the gate from
those numbers; the screen is marked done ONLY if all four pass.
Any failure → screen deferred (GENERATION-INFEASIBLE), verdict
deferred, NOT killed — same as the original adjudication.

1. **Real-code pass rate of the pinned verifier** (n ≥ 300 real-code
   fragments, same fragment shape as generations): must be in
   **[0.20, 0.50]** (impl measured 0.33 for the unpinned variant).
   Outside → the predicate is mis-pinned; re-pin once, re-measure,
   or defer.
2. **Generation pass rate from the actual phase-1 checkpoint**
   (the kept 400-step seed-0 checkpoint,
   `checkpoints/verify-192-c-phase1-400step-seed0.pt`, sha
   a474178205ece857; ≥ 32 draws, temp 0.8, line-aligned prompts,
   pinned verifier, ON the Kaggle kernel): must be **≥ 0.08**.
   Below → a leg needs > 2.56M drawn chars; infeasible.
3. **GPU throughput** (same Kaggle probe run, batch 32 or the
   re-impl's tuned batch): must be **≥ 800 chars/s**.
4. **Projected total generation** (4 legs, quota 204,800 kept
   chars/leg, at measured p_gen and measured chars/s): must be
   **≤ 60 min total**. (Budget re-based from the original ~30 min:
   generation now runs on GPU in parallel with nothing else, and
   60 min is ≤ 1/3 of total screen wall-clock ~2.5–3.5 h; the old
   30-min figure assumed CPU generation inside a CPU screen,
   which no longer applies.)

Screen-script gate (runs at launch, same shape as the original):
the first leg's generation must keep > 0 in 32 draws AND project
≤ 60 min total, or the screen stops GENERATION-INFEASIBLE.

## Diagnostic bands — re-based on the real-code calibration

The original bands (0.5–0.9 = "filter does work", > 0.95 = vacuous)
are void and are replaced by bands anchored on the measured
real-code pass rate R (re-impl's number, expected ~0.33):

- **Filter does work:** p_gen in [0.03, R]. Generations pass below
  the real-code rate (the model is worse than real code) but well
  above zero — the filter separates valid from invalid generations.
- **Filter vacuous:** p_gen > R + 0.17 (i.e. > ~0.50 if R = 0.33).
  Generations passing MORE than real code means the filter is not
  discriminating (e.g. the triviality guard failed and comments pass,
  or the predicate is broken). A null under a vacuous filter does not
  test the RSR claim — verdict records that.
- **Filter too strict / generations too broken:** p_gen < 0.03.
  (The gate already requires ≥ 0.08 at re-impl time, so this firing
  at screen time means the screen's generations differ from the
  probe's — record and defer, do not verdict.)
- Overlap and self-code-val diagnostics UNCHANGED: overlap > 0.8 =
  155 repetition shape; < 0.5 = novel generations, genuine negative
  on a null. Self-code val vs 190's phase-1 code val 5.2584 / 6.6348.

## Arms, bars, verdict branches — unchanged

Arms (a)/(b)/(c)/(d), bars (5.7737 / 6.4980), replication anchors
((a) 6.2737/6.9980, (b) 5.9423/6.3479, (d) 6.7972/7.7921, phase-1
code val 5.2584/6.6348, all ±0.10), the decisive (c)-vs-(d) seq-256
gap vs 190's 0.9322, and every verdict branch (PASS / adds-transfer
≥ 1.03 / no-added-transfer 0.83–1.03 / long-range / dilutes 0.10–0.83
/ KILLED < 0.05 / INCONCLUSIVE 0.05–0.10) are exactly as in the
original spec. The marginal value of the self-rewrite phase is still
gap − 0.9322. The honest expectation is still a null's worth of
information, not a pass.

## Falsification list — unchanged except the generation gate

All original falsifiers stand (replication anchors, param counts
1,190,918, weight-equality 0.0 at BOTH links, router-connected at
both fine-tune starts, leaky controls FAIL, train-only prompts,
step-cost bound, yardstick bands, no lr re-probe). Changed: the
generation gate is now the four-number pre-registered gate above
(real-code rate in [0.20, 0.50], p_gen ≥ 0.08 on the real checkpoint,
GPU throughput ≥ 800 chars/s, projected total ≤ 60 min) instead of
the original generator-smoke + 8 h bound. The phase-1.5 DATA leak
gate (< 0.02 sampled 32-grams vs code valid+test) stands unchanged.

## Implementation notes (for Q-impl-192-rework)

- Reuse everything verified: two-link `--init-from` chain, probe
  (`probe_192_grad.py`), leak gates, smokes, `run-192-screen.sh`
  structure, `--lm-data-file`. Rework the generation step only.
- Pin the verifier predicate in `scripts/generate-192-self-code.py`
  (new flags for line-aligned prompts + the tolerant verifier + the
  triviality guard; keep the strict verifier available behind a flag
  for the real-code calibration comparison, do not delete it).
- Measure the gate (all four numbers) with a SMALL Kaggle probe
  kernel first: 32 draws from the kept 400-step seed-0 checkpoint +
  a throughput ramp, using the run's existing Kaggle access. Record
  in `logs/impl-192-rework.md`. If Kaggle cannot run the probe,
  report back to the driver — do not improvise AWS GPU.
- Re-measure the real-code pass rate of the PINNED predicate
  (n ≥ 300) locally — no GPU needed for that.
- Rewrite the screen script's generation step as Kaggle push + poll
  + download; keep the feasibility gate inside the script (first-leg
  generation must keep > 0 in 32 draws and project ≤ 60 min total).
  Keep the summary None-guards (190 lesson), `test_eval_loss` never
  `test_perplexity` (186 lesson), fatal smoke asserts (188 lesson).
- Update the sync list for the Kaggle step (kernel script + upload/
  download helpers are new sync-list entries — 181 lesson).
- Expected screen cost: training ~2–2.5 h / ~$1.50–2.00 on the CPU
  instance (unchanged) + Kaggle GPU generation ~0.5–1 h (free,
  quota-counted). Generation wall-clock no longer counts against
  CPU-instance time.

## Screen

`scripts/cpu-screen/run-192-screen.sh` as reworked (modeled on
run-190-screen.sh, CPU-instance fire-and-forget path, plus the
Kaggle generation step between the phase-1 legs and the phase-1.5
legs): control smoke30, H-Net smoke30, leak gates all arms (incl.
phase-1.5 build on its generated corpus), leaky controls FAIL, grad
probe + weight-equality at both links + router-connected at both
links + phase-1 code smoke (14.49–14.59) + generator smoke test,
(b)/(c)-phase1/(c)-phase1.5/(d) smoke30s, then Screen A (seq-64) +
Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1, 30 result
files (6 smokes + 24 legs) + 4 generation sidecars. GATED on
Q-impl-192-rework being driver-verified DONE AND the four-number
feasibility gate passing (170 precedent).

Follow-up (unchanged from the original spec): if the adds-transfer
branch fires (gap ≥ 1.03), the next question is whether the verifier
can be strengthened (executing generated functions against held-out
asserts); if the gap reproduces 190's with high overlap (> 0.8),
the self-rewrite line closes as the 155 shape and the assessment's
candidate 3 (warm-start across scale) is the remaining Terminal-RSI
idea; if (c) ties (d), the line closes and the lead stays 190.

## Rejected options (and why)

- **Strict verifier kept:** 0/32 generations, 0.3% on real code —
  infeasible by construction, bands void. Rejected on measurement.
- **Tolerant verifier on CPU (any phase size):** rosiest row is
  ~5 h for a quarter phase; a time-fitting tiny phase (< 13k chars)
  is below the dose 191 showed matters. Rejected on arithmetic.
- **Line-aligned generation alone, on CPU:** real-code rate 6–10%
  is better than 0.3% but throughput still binds (hours per leg).
  Kept as part of the chosen variant (prompts are line-aligned),
  rejected as a standalone fix.
- **Smaller self-code phase (51,200 chars) on GPU:** would fit
  time easily, but confounds dose with self-rewrite and 191's
  lesson says a small phase is not worth measuring. Full phase
  kept; the GPU budget covers it.
- **Shorter continuations (64 chars):** worse chars/s (prompt
  overhead per generated char rises: 96 steps for 64 chars vs 288
  for 256) and the kept fragment would be dominated by the dropped
  first/last lines. 256 chars kept.
- **Greedy / temp-0 generation:** no measured pass-rate gain, and
  lower diversity pushes overlap up (the 155 shape). Temp 0.8 kept.
- **Verifying prompt+continuation:** the prompt is real code and
  would carry the parse — vacuous by construction. Rejected.
- **Training on dedented text:** changes the indentation
  distribution vs real code. Dedent stays verifier-internal only.
- **AWS GPU for generation instead of Kaggle:** held as fallback
  per the Dec 7 Kaggle-first rule; only if Kaggle cannot run it,
  driver-called.
- **KILL 192:** rejected — a feasible GPU variant exists that
  preserves the exact transfer question. Kill only if the re-impl
  gate measurement fails (p_gen < 0.08, throughput < 800 chars/s,
  or projection > 60 min).

## Sources

- Original spec: `candidates/192-verified-self-rewrite-code-curriculum.md`
  (incl. driver adjudication Dec 8 ~22:15 EST — GENERATION-INFEASIBLE
  as specified, verdict deferred, not killed).
- Impl record: `logs/impl-192.md`; decisive generation measurement:
  `logs/gen-192-real-seed0.json` (32 drawn, 0 kept, 33.59 chars/s,
  checkpoint sha a474178205ece857).
- 190 screen: LOCATED FINDING, gap 0.9322 (LESSONS.md Dec 8).
- 191 screen: dose scales the gain, 0.4192 @ 25% vs 0.9322 @ 50%;
  "a 10% phase is not worth measuring" (LESSONS.md Dec 8).
- Terminal-RSI assessment: `research/terminal-rsi-assessment-2026-12-08.md`.

## Verdict (filled by the driver after the screen)

## Result
