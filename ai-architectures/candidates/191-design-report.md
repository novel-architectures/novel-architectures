# Design 191 — why two candidates, why each survives

Dec 8, 2026 ~19:20 EST. Design agent, local only. SMALL batch,
deliberately (Thomas, Dec 3): one well thought out experiment beats
a million random tests. TWO candidates this round — and the reason
there are two is that they test two different open questions on the
same live lead, not two guesses at the same question.

## The lead

190 located the transfer gap for the sequential curriculum: code
pretrain → WikiText fine-tune beats the half-token control by 0.9322
at seq-256 (per-seed 0.8787 / 0.9857, both agree), beats the 50/50
interleave (188's 0.5236) by 0.41 at matched split, and — unlike 188
— the transfer holds at both screens ((c) beats (d) by 0.4467 at
seq-64 too). The 189-paired close the same evening settles the dose
axis for the interleave form: 25% code buys ~nothing over the
token-matched control (paired gap +0.0259, tie unresolved, SE
0.0325 misses the 0.03 call threshold by 0.0025, no further re-test
owed) and loses ~0.48 to full WikiText. The mixture axis closes for
WikiText val in practice. What stays open is the curriculum: 190's
gap is the largest transfer number the run has measured, and it has
exactly two unmeasured dimensions — how much code the phase needs,
and whether a self-rewrite phase adds to it.

## Candidate 191 — shorter code phase (25% code / 75% WikiText, sequential)

**The question:** is 190's advantage about the phase (concentration)
or the dose (50% code)? 190 changed two things at once relative to
the interleave baseline — the ordering AND the concentration. The
interleave dose curve is brutally sub-linear (0.5236 @ 50%, 0.0566
@ 25% unpaired, +0.0259 @ 25% paired). If the sequential form at 25%
still buys ~0.9, the gain is the phase; if it collapses to ~0.05
like the interleave's, the gain was the dose.

**Why it survives scrutiny:** this is 190's own pre-registered
follow-up, quoted in its spec — "whether the code phase can be
SHORTER (a 25% code phase — the dose and phasing questions combined,
only after each is measured alone)." Each question has now been
measured alone (dose in interleave form, phasing at 50%), so the
combination is owed, not premature. And it completes the 2×2
(dose {25%, 50%} × phasing {interleave, sequential}) — three cells
are measured, this is the fourth. The cost side is already known
(189's yardstick (b)−(d) −0.2499 / −0.5511 at 75% tokens), so the
screen measures only the gain side. The (d) arm IS 189's (d),
re-measured in-screen (6.1922 / 6.8990), so the decisive gap is
directly comparable across all four cells.

**Why it is not a re-test of a smaller dose:** the closed dose axis
is the interleave dose (188/189/189-paired). This screen measures
the sequential cell at 25% — a different measurement, with a
different prior (190's 0.9322 says the sequential form transfers
far better than the interleave form at the same split; the question
is whether that holds when the split shrinks). The brief's "do NOT
re-test a smaller code dose" is respected: no interleave dose is
re-run, and no 10% phase is pre-registered.

**Honest expectation:** partial retention (gap 0.40–0.80) is the most
likely branch — a concentrated phase should hold up better than a
diluted interleave, but halving the teaching signal halves the
transfer too. A PASS is essentially impossible (the 102,400 code
chars would need to buy back the ~0.55 token-law cost PLUS 0.10
over (b)).

## Candidate 192 — verified self-rewrite on code, inserted into the 190 curriculum

**The question:** does the Terminal-RSI recipe's biggest contributor
add transfer over the plain code curriculum? The assessment
(`research/terminal-rsi-assessment-2026-12-08.md`, read in full)
ranks this first and explicitly recommends one screen: RSR-1 (SFT
on the model's own verified outputs) gave the largest single gain
(+18.40 points on TB 2.1), the final RL phase added exactly 0.00 on
that suite, and the paper has no ablations — so the self-rewrite
loop is the one piece that translates without RL machinery, and it
is genuinely new to our run (our pipeline has never trained on
self-generated data).

**Why it survives scrutiny:** it is placed on the 190 stack, not in
the code domain alone, so its value is measured against the live
lead (0.9322) instead of against a code-domain eval nobody in the
run optimises. The ONLY change from 190 is the added middle phase
(same real-code tokens, same WikiText tokens, same (b)/(d) anchors),
so the cross-screen gap comparison (gap minus 0.9322) is the
adjudication. And the screen cannot produce a content-free null:
three mechanism diagnostics (verifier pass rate, verbatim overlap
vs train code, self-code val) separate the explanations — a null
with high overlap is the 155 repetition shape, a null with low
overlap and a working filter is a genuine negative for the RSR
claim, a gap above 190's is a located finding either way.

**Counter-evidence, stated in the spec:** 155 (repetition inert),
133 (the model re-says frequent tokens; self-generations skew
frequent), and the paper itself (no ablations, checkpoint selection
on test benchmarks). The honest prior is a null — the gap
reproduces 190's 0.9322. The screen is worth running anyway because
the diagnostics make even a null a decision, per Thomas's Dec 3
principle (a screen that only says "does nothing" is a wasted test).

**Known weakening, recorded not hidden:** the verifier is a syntax
check (`ast.parse` / `compile()`), not Terminal-RSI's protected
verifier with unit tests — arbitrary code completions have no unit
tests to run. If the pass rate lands > 0.95 the filter is vacuous
and the phase is plain self-distillation; the verdict records that
and a stronger verifier (executing generated functions against
held-out asserts) becomes the follow-up only then.

## What was considered and rejected

- **A 10% code phase (sequential):** not pre-registered. If 191's
  gap lands 0.40–0.80 the curve is falling fast enough that a 10%
  phase is not worth measuring; the token-law arithmetic says it
  could not beat (b) anyway. Only a phasing-dominates result
  (≥ 0.80) would motivate it, and even then the arithmetic argues
  against it — recorded in 191's follow-up section, not queued.
- **A second fine-tune phase / two-cycle curriculum
  (code→WT→code→WT):** that is interleaving at coarser granularity
  and confounds phase with interleave — the clean contrast is pure
  sequential vs pure interleave, which 188/190 already measured.
  Rejected, with the reason in both specs' NOT-included lists.
- **Reverse curriculum (WikiText first, code last):** the eval is on
  WikiText, so a code phase last would hurt WikiText val directly.
  A wrong arm, not a missing one.
- **Terminal-RSI candidate 2 (boundary-weighted loss / TB-GAE
  translated to supervised learning):** probably a re-skin of 176's
  killed position-weighted loss, and the paper gives no isolated
  evidence TB-GAE itself helps (no ablation). Held per the
  assessment — revisit only if 192 shows the paper's ideas have
  legs.
- **Terminal-RSI candidate 3 (warm-start across scale / critic
  inheritance analogue):** a proof-protocol question (needs a
  matched from-scratch control), not a screen. Held per the
  assessment.
- **A full RL phase (Terminal-RSI's RPR):** the paper's own numbers
  say the final RL phase added 0.00 on TB 2.1 and direct PPO from
  base made it worse; our run has no critic, no verifier-driven
  reward, and no RL machinery. Not a screen-scale candidate.
- **Any architecture change on the 169(c) stack (mixer, router,
  optimiser, normalisation, copy head, bidir, VQ, state carry,
  aux loss, MoE, hyper-connections, chunkwise TTT, learned reset,
  ACT, focal loss, looped transformer, HGRN2 hierarchy, Mesa,
  GDN, bigram embeddings):** all closed axes, listed in both
  specs' NOT-included lists. The corpus changes; the model does
  not. That is the point of this batch — the data domain is the
  axis with unmeasured ground under it (175), and 190 proved it
  moves the number.
- **A 50/50 interleave re-test (188) or 25% interleave re-test
  (189/189-paired):** the interleave column of the 2×2 is done.
  No dose variation inside 192 either (real-code and WikiText
  totals fixed at 190's) — mixing dose and self-rewrite in one
  screen would confound both.

## Files written

- `candidates/191-short-code-phase-curriculum.md` — spec for 191
  (all sections: Name, Core mechanism, Why this why now, Mechanism
  exact, Arms, Bars protocol v2, Verdict with pre-registered
  branches + falsification list, NOT-included list, Implementation,
  Screen, Sources; Verdict section left empty for the driver).
- `candidates/192-verified-self-rewrite-code-curriculum.md` — spec
  for 192 (same structure; includes the generation step with its
  verifier + three mechanism diagnostics, the two-link
  `--init-from` chain, the generation-throughput note for the impl
  agent, and the 190/186 summary-bug warnings).
- `candidates/191-design-report.md` — this file.
- QUEUE.md — four rows appended at the bottom: Q-impl-191,
  Q-screen-191, Q-impl-192, Q-screen-192 (all queued, free).

## What was NOT done (by design — not owed by this task)

- No implementation, no screens launched, no AWS/Kaggle touched,
  no instance started.
- STATE.md, METRICS.md, DRIVER-LOG.md, LESSONS.md untouched.
- No Terminal-RSI candidate 2 or 3 queued (held per the assessment).
