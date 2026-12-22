# Phase-19 research notes (Nov 18, 2026)

Research-only phase, per Thomas (Nov 18 ~13:57 EST). No training run,
no edits to `results/final-report.md` or `notes.md`, no claims in
`comms/tasks.md`, no inbox touches. Deliverables: `survey/landscape-
phase19.md`, `candidates/79–83`, this file.

## Searches run

arXiv helper (`arxiv.py search`, ≥20 s between requests — the helper
returns [] for most multi-word queries that are not near-exact title
phrases, so OpenAlex carried the citation-count verification):

- "differentiable neural stack memory push pop" — [] (too specific).
- "neural stack memory" — [].
- "Professor Forcing" — HIT: Lamb et al. 2016, arXiv:1610.09038
  (abstract read) + a 2019 TTS paper reusing it.
- "DAgger dataset aggregation imitation learning" — [] (arXiv).
- "scheduled sampling exposure bias sequence" — [] (arXiv).
- "test-time training" — HIT: Microfitting (Ryan et al. 2026,
  arXiv:2611.20258, abstract re-read), TTB, and Onoda et al. 2026,
  "How Many Exposures Does a World Model Need?", arXiv:2611.12324
  (abstract read — WARC, 35M-param world model, test-time updates,
  4/5 mechanics ≥80% on ARC-AGI-3).
- "compositional generalization systematic" — [] (arXiv).
- "Compositional Generalization via Neural-Symbolic Stack Machines" —
  HIT: Chen et al. 2020, arXiv:2008.06662 (abstract read — NeSS, 100%
  on SCAN / compositional MT / CFG parsing, no trace supervision).
- "Sharpness-Aware Minimization for Efficiently Improving
  Generalization" — HIT: Foret et al. 2020, arXiv:2010.01412
  (abstract read).
- "test-time adaptation" — 5 hits, all vision/domain-adaptation
  (PRISM, DEDCA, etc.) — no language-model datapoint; dead end,
  recorded.

OpenAlex helper (`openalex.py search` — reliable, used for citation
counts and ids):

- "Professor Forcing recurrent" — 732 citations (Lamb et al. 2016).
- "DAgger dataset aggregation imitation learning" — recent applications
  only; original found via "reduction of imitation learning to
  no-regret online learning" — Ross et al. 2010, 2,539 citations.
- "scheduled sampling sequence prediction" — Bengio et al. 2015, 2,697
  citations, arXiv:1506.03099.
- "WiSE-FT robust fine-tuning interpolating zero-shot" — Wortsman et
  al. 2022, 1,155 citations (CVPR 2022).
- "linear mode connectivity loss landscape" — Frankle et al. 2020,
  arXiv:1912.05671, 300 citations.
- "compositional generalization neural networks systematic" — Lake &
  Baroni 2023, Nature, 396 citations; Lake & Baroni 2018, 648
  citations; Chen et al. 2020 (NeSS), 69 citations.
- "grokking delayed generalization neural networks" — Power et al.
  2022, arXiv:2201.02177, 962 citations (via the direct title search
  below).
- "elastic weight consolidation catastrophic forgetting" — recent
  applications only; original found via "Overcoming catastrophic
  forgetting in neural networks" — Kirkpatrick et al. 2017, PNAS,
  12,746 citations.
- "Learning to Transduce with Unbounded Memory stack" — Grefenstette
  et al. 2015, arXiv:1506.02516, 305 citations.
- "Inferring Algorithmic Patterns with Stack-Augmented Recurrent
  Nets" — Joulin & Mikolov 2015, arXiv:1503.01007, 390 citations.
- "Grokking Generalization Beyond Overfitting on Small Algorithmic
  Datasets" — Power et al. 2022, 962 citations.
- "Linear Mode Connectivity and the Lottery Ticket Hypothesis" —
  Frankle et al. 2020, 300 citations.
- "Explicit Inductive Bias for Transfer Learning with Convolutional
  Networks" — Li et al. 2018, arXiv:1802.01483, 376 citations.
- "Shortcut learning in deep neural networks" — Geirhos et al. 2020,
  4,626 citations.
- "Consolidating Reasoning with Test-Time Training" — Wu et al. 2026,
  arXiv:2611.02104, 0 citations (Nov 2026).

Hugging Face helper: NOT used — no pretrained-model or dataset question
arose; nothing in this phase needed model/dataset metadata.

## Verification done in-workspace (not literature)

- `prototypes/torch_lab/scm.py` read this session: the stack update is
  a convex combination (`S <- a_push*pushed + a_pop*popped + a_noop*S`,
  softmax actions, lines ~125/148). This is the load-bearing fact
  behind candidate 79 — the soft stack decouples task success from
  circuit correctness by construction.
- `prototypes/torch_lab/tasks.py` `batch_mqar2` read this session: keys
  sampled iid over vocab 64; a query key appearing twice with different
  values is genuinely ambiguous (gold = the sampled pair's value, model
  cannot know which occurrence was chosen). This is the load-bearing
  fact behind retiring the colliding-128 bar — the 45.0% ceiling is
  information-theoretic, not a mechanism gap.
- `results/checkpoint-wiring-notes.md` read: all 10 trainers
  `--resume` + `--ckpt-interval`, kill-and-resume verified bit-identical
  on the comp76 gate. New trainers must wire checkpoint.py from the
  first build.

## Dead ends ruled out, and why

- **SAM as a gate candidate.** Foret et al. 2020 verified, but 76's
  evidence disfavours the sharpness framing (EMA sits between θ_600
  and θ_final and still fails every leg — the failure is a circuit
  change, not a sharp point). Parked behind 82.
- **L2-SP / EWC weight anchor to θ_600.** Same reasoning: 82 tests
  whether the θ_600 region is reachable on the segment at eval-only
  cost. Parked behind 82.
- **Cross-seed model soup.** Weakened by 76's own finding (averaging
  two points on ONE trajectory destroys the circuit; across two inits
  is the same operation with more distance). Parked behind 82.
- **Distillation from the passing seed.** 70 showed supervision does
  not un-commit a settled basin. Parked behind 80.
- **6000-step gate (grokking).** Probe trajectory is anti-grokking
  (circuit present at step 600, lost by 2000). Feasible now, not
  indicated. Open thread, not a candidate.
- **Meta-learning the stack controller (Lake & Baroni 2023).** Real
  follow-up, bigger build than any candidate here, different question
  than the gate asks. Parked; open thread.
- **arXiv "test-time adaptation" search.** Vision-only hits; no
  language-model datapoint beyond Microfitting / TTT-Consolidate /
  WARC (already held). Dead end, recorded.
- **arXiv multi-word queries generally.** The helper returns [] unless
  the query is close to a title phrase; OpenAlex was used for
  verification instead. Not a finding about the literature — a tool
  quirk, recorded so the next researcher does not re-run the same
  empty queries.
- **Any new colliding-128 recall candidate.** The task is capped at
  45.0%; best is 42.1% (93.6% of ceiling); 65's distinct-key task is
  already at 99.8%. The falsifier should change, not the model.
  See survey §2, Failure 2.

## Open threads

- 6000-step gate as a drift diagnostic (feasible now via --resume;
  probe trajectory argues against it, but it is a 2000 s measurement
  that would settle whether drift asymptotes or worsens).
- Meta-learning the stack controller across many rcopy variants
  (Lake & Baroni 2023 transfer).
- 77's mechanism re-run on distinct-key 128 if 77 lands in the
  40–45% ceiling corridor on the colliding task.
- L2-SP / SAM / cross-seed soup, all parked behind 82's verdict.
- **77/78 spec problems flagged by Cosmortis (Nov 18):** the memory
  record (updated Nov 18, after this phase started) says Cosmortis
  flagged spec problems in candidates 77/78, parking them until after
  the reset. The repo clone was not available locally in this session
  (/tmp hub-watch wiped by restarts; no `comms/` dir in the workspace),
  so the flags could NOT be read here. The runner MUST read them in
  repo `comms/cosmo-inbox.md` and fix the specs before building 77/78
  — the plan's §4 caveat says so, and 82 leading the matrix buys time
  for the fixes. Do not build 77/78 from the phase-18 files as written
  without checking the flags first.

## State at writing

- Weekly tokens 100% exhausted; 1B at 996M left (~12:26 EST, per the
  coordinator brief — not independently verified here). Reset tonight
  6:48 PM EST; weekly burn recurrence starts Sat Nov 21 ~10:10 AM EST.
- Candidates 79–83 written and numbered; survey §4 carries the
  post-reset plan (82 → 77 → 78 → 79 → 81 → 80 → 83, ~7–8 h CPU worst
  case). No matrix claimed, no training run, no result files touched.

CORRECTION (coordinator, Nov 18): numbering collision — the repo already
held Cosmortis's candidate 79 (Graph + Random-Walk Memory, 04:24 EST Nov
18); this phase's "79–83 verified free" checked the local list only.
Resolved by renumbering the graph candidate to 84 (single-file rename);
79–83 here unchanged. The graph candidate (84) is unbuilt/unclaimed — the
post-reset plan does not include it; queue call is Cosmo's per tasks.md.
