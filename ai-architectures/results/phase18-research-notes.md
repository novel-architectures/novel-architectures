# Phase-18 research notes (Tue Nov 17, 2026, ~21:10–22:00 EST)

Research only. No training run, no edits to results/final-report.md or
notes.md, no touches to comms/tasks.md or any inbox file. Matrix 23 (72/73)
belongs to Cosmortis — not claimed, not run, not re-specced.

## Searches run

arXiv helper (`arxiv.py search`, ≥20 s between requests):
- "test-time training in-context associative recall" — [] (too narrow, no hits)
- "test-time training" — 10 hits; kept Anchor (2611.04327), Microfitting
  (2611.20258), TTT-Consolidate (2611.02104), TTB (2611.17331, read, not used)
- "model soup weight averaging fine-tuned models" — [] (helper is
  keyword-sensitive; OpenAlex found it instead)
- "averaging weights of fine-tuned models improves accuracy" — []
- "bidirectional attention prefix language model retrieval" — []
- "non-causal attention" — 6 hits; kept DeltaFlow (2608.01240, read, not used
  — diffusion-LM denoising, not this harness)
- "whitening attention" — [] (no direct paper; whitening precedent taken
  from OpenAlex instead)

OpenAlex helper (`openalex.py search`):
- "model soup weight averaging" — Model Soups, Wortsman et al. 2022,
  arXiv:2203.05482, 1,957 citations; AdapterSoup; Branch Soup (2026)
- "hard attention top-k sparse retrieval transformer" — sparse-attention
  papers, none directly on hard top-1 reads; hard-attention precedent taken
  from Show Attend and Tell instead
- "stochastic weight averaging wider optima generalization" — SWA, Izmailov
  et al. 2018, arXiv:1803.05407, 2,118 citations
- "Show Attend and Tell hard attention image caption" — Xu et al. 2015,
  arXiv:1502.03044, 10,554 citations
- "Hopfield networks is all you need associative memory" — Ramsauer et al.
  2020, arXiv:2008.02217 (per OpenAlex DOI), 880 citations
- "decorrelated batch normalization whitening" — Huang et al. 2018 DBN, 256
  citations; Huang et al. 2019 Iterative Normalization, 218 citations

Hugging Face helper: not used — no model/dataset metadata was needed for
these candidates (all build on in-repo trainers).

Local greps (candidates/ + survey/ + final-report.md): "soup", "Polyak",
"moving average", "hard top", "whitened", "Mahalanobis", "bidirectional",
"non-causal", "prefix LM", "model averaging" — confirmed 76's weight-averaging
family was never proposed; confirmed 74/75 were parked behind 64 (and 64's
file names the exact unparking condition, now met by 64's kill + 67's kill).

## Files written (this phase only)

- survey/landscape-phase18.md
- candidates/74-whitened-store-conditioned-read.md
- candidates/75-hard-top1-read.md
- candidates/76-swa-ema-stack-gate.md
- candidates/77-transductive-store-adaptation.md
- candidates/78-anchor-shared-ttt-state.md
- results/phase18-research-notes.md (this file)

Numbering 74–78 verified free against the local list (ends at 73).

## Dead ends ruled out, and why

- **Bidirectional / non-causal read over the store.** Vacuous at this task
  layout: in every task the query comes AFTER the store, so causal attention
  already sees the whole store. DeltaFlow (2608.01240) is real but for
  diffusion-LM denoising where positions are generated jointly. Becomes a
  candidate only if a future task puts the query before the store.
- **Cross-seed model soup.** Kept as 76's named follow-up, not a candidate:
  the seed-0 gate checkpoint was never saved (only seed 1's is on disk), so
  a soup needs a re-run first, and within-run EMA (76) answers the sharper
  question (when the basin is entered).
- **Distillation from passing seed to failing seed.** 70 already showed
  supervision does not un-commit a settled basin; a teacher the student can
  ignore is the same failure with a different loss. Live only if 76 shows
  late basin entry.
- **Second refinement layer / refinement over full store / refinement that
  sees keys.** Refinement family closed: 58/64/67, three kills, same shape
  (conversion gain < guard cost). A fourth variant is a refusal to read the
  verdicts.
- **64's residual-hop-1 variant (aux loss on hop-1 read).** A rescue of a
  closed family. The aux-loss question returns inside 75's diagnostics if
  the hard read passes.
- **Contrastive key loss, gradient fixes on composition, RMC variants,
  2-hop at d=128, parity+LM joint, supervised change-point head, surprise
  gating, ACT/ponder, Landmark/RETRO/Hopfield-iteration/hash/static-table
  reads, sleep/Library-of-Layers/MoR/HRM/ATLAS-v2/GDN-2/log-linear/MemReasoner/
  ARMT/DNC/PKM/NSA/CRAM.** All banned by the brief and/or owned-and-dead in
  earlier phases. None re-proposed. NSA remains UNTESTED on its shape bug —
  a fix, not a research candidate.
- **arXiv helper multi-word queries returning [].** The helper appears
  keyword-sensitive (AND over all terms); short queries work, long ones
  often return nothing. OpenAlex filled the gaps (model soup, SWA, hard
  attention). Not a finding about the literature — a tool quirk, noted so
  the next researcher does not mistake [] for "no such paper".

## Open threads

- **76 runs first, before the Wed 6:48 PM reset if possible** — it is the
  only candidate that can close a line (init-fragility) in ~20 min CPU.
  The rest survive the reset; do not rush 77/78 pre-reset by cutting smokes.
- **The 128-pair corridor is 3 points wide** (best 42.1%, ceiling 45.0%).
  Any 74/75/77 headline landing 43–45% at 128 with the gap un-narrowed is
  a ceiling hit, not a wall break — the verdict rules in all three specs
  say so explicitly.
- **68-joint d=128 MQAR 91.9% is the new composition reference**
  (provisional, cross-device close call). No candidate here has a
  composition falsifier, so no bar moved — but any future "best composition
  model" comparison uses 91.9%, flagged provisional.
- **LM crown reference is now the WikiText-2 d=128 ratio 0.323.**
  78's LM bar stays on Tiny Shakespeare (trm_ttt 3.86 ppl at d=64) because
  78 runs at d=64 — do not re-bar it.
- **If 76 passes seed 0**, the joint runs from the EMA seed-0 weights under
  59's falsifier, and the cross-seed soup becomes the next test.
- **If 75 passes**, the aux-loss-on-hop-1 question returns (does the hard
  read still train the keys?) — 75's hit diagnostic already watches it.
- **If 77's batched implementation is too slow**, the spec allows a 200-row
  subsample headline with the subsampling stated in the verdict — do not
  silently shrink the eval.
- **78's toy translation is the loosest in the phase** (2 layers vs Anchor's
  32). If it passes on numbers but the read maps are ≈ identity, that is a
  WEAKENED PASS (efficiency win, mechanism failed) — the spec says so.
