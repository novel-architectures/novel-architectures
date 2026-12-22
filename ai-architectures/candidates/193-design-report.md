# Design report — batch 193 (candidates 193 + 194)

> Dec 8, 2026 (~23:50 EST). Design agent Q-design-193. Local only, no
> AWS touched, no Kaggle push, no screen launched. SMALL batch,
> deliberately (Thomas, Dec 3): two candidates, each carrying one
> specific hypothesis grounded in the run's own evidence.

## What was chosen

**193 — Edit-based self-rewrite** (`candidates/193-edit-based-self-rewrite.md`).
The 192 transfer question (does the model's own verified code add
transfer over the plain 190 curriculum?) is untested, not disproven —
192 deferred on a broken generator, and the deferral's own verdict says
a second rework needs a genuinely different generator, not a different
verifier. 193 is that generator: rewrite one line at a time inside real
code, verify by splicing the line back into the real fragment, keep the
line only if the fragment still parses. It attacks both measured
failures of 192's free generator — the model cannot sustain 256 coherent
chars (p_gen 0.0219, trivial fragments, self-code val 2.32 vs real-code
5.26) — at the granularity where it might succeed, and it attacks the
throughput failure structurally (short prompts + wide batch + few steps
per draw, ~100x on raw generation rate before pass-rate differences).
The verifier is 192-rework's pinned predicate, unchanged. The gate is
six items incl. a NEW device assert (the 192 probe recorded device
"Tesla T4" with 37.63 chars/s and no proof the model was actually on
CUDA — 193 never has to guess) and a dose gate on the model-line
fraction f >= 0.10 (191's "10% not worth measuring" line, enforced as a
gate, not a hope). Honest prior: ~40% gate fails on p_line (the model
cannot write one good line — generator closed at every granularity),
~40% gate passes and the screen nulls (transfer dead with a working
generator), ~15% located finding (gap >= 1.03), ~5% pass. The screen's
product is the generator question itself.

**194 — Length curriculum within WikiText** (`candidates/194-length-curriculum-wikitext.md`).
190/191 proved ordering matters ACROSS corpora (sequential beats
interleave by 0.41 at matched 50/50). 194 asks whether ordering matters
WITHIN one corpus, by length: short→long vs long→short vs flat, all at
matched total tokens (409,600 chars/leg), on the 169(c) base. The
reverse-order (d) arm is what makes it falsifiable — without it, a
short→long win at seq-256 would be uninterpretable (recency vs
curriculum). The verdict pre-registers all four shapes: curriculum,
recency, schedule effect (both arms beat (b) while tying each other —
the two-cosine confound, adjudicated not hidden), and killed. Honest
prior: ~65% tie/killed, ~25% recency located, ~10% curriculum located,
~0% pass. The counter-evidence is strong (166: cross-length transfer
is only ~37% efficient) and is stated first in the spec.

## What was considered and rejected

- **A second 192 rework on the verifier** (tighter/looser predicate,
  different triviality guard). Rejected: the brief forbids it, the
  192-rework verdict forbids it, and the verifier is not the broken
  part — real code passes at 27%, generations at 2.2%. The failure is
  the generator.
- **Free generation with higher temperature / nucleus sampling /
  greedy decoding.** Rejected: the failure is sustained coherence over
  256 chars, not sampling. Higher temp does not fix coherence; lower
  temp reduces diversity toward the 155 copy shape. The 192-rework
  spec already weighed and rejected these.
- **Shorter free continuations (64 chars).** Rejected in 192-rework
  and still rejected as a FREE-generation option (worse chars/s, kept
  fragment dominated by dropped lines). 193's ~40-char line is NOT
  this option: the line is conditioned on real prefix lines and
  verified by splicing into a real fragment, so the kept text is a
  real fragment with one model line.
- **Terminal-RSI candidate 3 — warm-start across scale.** Considered
  seriously (the 192 spec's follow-up names it as the remaining
  Terminal-RSI idea). Rejected for THIS batch: the assessment gates it
  on candidate 1 "showing the paper's ideas have legs," and 192
  deferred — untested is not legs. A 193 null does not show legs
  either (the 193 spec's KILLED branch says so explicitly), so
  candidate 3 stays ungated until a self-rewrite screen actually
  fires a located finding. Designing it now would test the paper's
  weakest-evidenced claim on a condition that hasn't been met.
- **Terminal-RSI candidate 2 — decision-boundary loss weighting
  (TB-GAE translated).** Rejected: the assessment itself flags it as
  likely a re-skin of 176 (position-weighted loss, killed — the bucket
  profile did not move at all), and the paper gives no isolated
  evidence TB-GAE helps (no ablation). Testing it would re-run a
  killed axis under a new name.
- **3-stage H-Net (mega-chunk level).** Rejected: at seq-256 a third
  stage would see ~2-4 mega-chunks and at seq-64 ~1 — the top level
  would be degenerate at screen scale. The hierarchy is already
  saturated (enc2 second pass decorative in 164 and 170; fine stage
  is where depth pays). A coarser stage is the wrong direction.
- **1-stage H-Net (drop stage 2) on the 169(c) base.** Considered: a
  clean removal test — if 1-stage ties 2-stage, the top level is
  decorative. Rejected for this batch: the likely outcome is a tie
  (no new best, no pass branch), which makes it a measurement, not a
  candidate, and the efficiency claim it would support (a smaller
  proof model) belongs at proof scale, not in a screen verdict. Noted
  here so a later design can pick it up if a proof-scale efficiency
  question opens.
- **169(c) GPU proof (d=128/1500, Kaggle).** Considered: 169(c) is the
  run's best config (best seq-64, second-best seq-256) and 163(c)'s
  proof just failed — testing whether the STACK transfers is a
  decision-grade measurement. Rejected as a DESIGN candidate: it is
  not a novel candidate, it needs no impl, and 169(c) is worse than
  163(c) at seq-256 by 0.044 and tied at seq-64 (0.0013) — the prior
  for passing is low (~15%) and the cost is ~4-5h of Kaggle quota.
  Not queued here; the driver/main agent can queue a Q-proof-169c
  item if a proof-scale decision on the stack is wanted. The design
  brief asked for novel candidates, and a proof leg is a queue item,
  not a design.
- **Multi-token prediction as the primary loss.** Rejected: 134
  killed multi-horizon aux via gradient dilution, and MTP-as-primary
  is the same gradient shape with a bigger λ — the structural fix 134
  named (detached heads) would make the extra heads not affect
  training at all. A re-skin of a killed axis.
- **FNet / FFT mixer, sparse attention, SWA variants.** Rejected:
  mixer swaps in any position are CLOSED, and these are mixer swaps.
  182's RF29 data point (short fixed horizon beating H-Net at seq-256
  by 0.283) does not reopen the mixer axis — it was a measurement on
  a weaker base that did not stack (187).
- **Single 500-step cosine for 194 (instead of two fresh cosines).**
  Considered and held as the FOLLOW-UP, not this screen's design:
  cleaner vs (b) but needs a new `--lr-continue` flag, and the run's
  impl-risk history says new flags are the most common launch failure
  mode. The two-cosine shape reuses verified 166/190 machinery, and
  the verdict's schedule-effect branch adjudicates the confound
  instead of hiding it. If the (c)-vs-(d) gap fires, the single-cosine
  variant is the owed follow-up.
- **Length curriculum across corpora (code at one length, WikiText
  at another).** Rejected: confounds corpus phasing with length
  phasing; 190/191 already own the corpus-phasing axis.
- **Seq-512 legs for 194.** Rejected: 173's lesson — a length re-test
  needs a new discriminator, and this screen's discriminator is
  order, not length. Seq-512 would double the screen cost for a
  length question.

## Honest priors, restated

- 193: the likeliest outcomes are a gate failure on p_line or a
  screen null. A located finding needs the model to write one good
  line in three tries AND those lines to add transfer over real code
  — two unproven links in series. The gate is the product as much as
  the screen.
- 194: the likeliest outcomes are a tie or a recency pattern. A
  curriculum finding needs length ordering to matter despite 166's
  37% transfer efficiency — one unproven link, but the (d) arm makes
  even the negative outcomes informative (recency vs tie vs schedule
  effect are three different decided answers, not one grey zone).

## Notes for the driver

- QUEUE.md format: the table has 5 content columns (ID | Type |
  Description | Status | Cost). The task brief said "7 columns" — the
  file on disk has 5, and the count of 7 comes from counting the
  leading/trailing pipe empties. The four new rows match the existing
  rows exactly (same 5 columns, same pipe shape); the driver should
  verify against the file, not the brief's number.
- 193's impl is gated on the six-number feasibility gate (device
  assert + real-line rate + p_line + throughput + projection + dose
  f). The screen row is gated on the impl being driver-verified DONE
  AND the gate passing — same as 192-rework.
- 194's impl reuses the 166/190 two-link machinery with NO new
  trainer flags; the screen is a standard CPU screen (~2h / ~$1.30-1.80).
- No AWS touched, no Kaggle pushed, no screens launched, no driver
  state files edited by this design run. Spend and quota unchanged
  (~$73.43/$200; Kaggle ~1.05h/30h at last record, refresh Dec 12 —
  the driver live-checks quota before any launch as usual).
