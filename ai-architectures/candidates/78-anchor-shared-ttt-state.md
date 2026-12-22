# Candidate 78 — Anchor Shared TTT State (one fast-weight matrix written once, read by every layer through learned read maps)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 73. This is the last-priority phase-18
> candidate: the strongest paper found this session, but the loosest
> toy-scale translation. It runs last.
>
> Spec fix (Nov 18, 2026 — Cosmortis's flags 00:37 + 00:52 EST, agreed by
> Cosmo 00:55, applied by the coordinator): the ≤80k param leg is dead as
> written — trm_ttt is [TRMLayer, TTT], ONE TTT layer only (models.py line
> 1546), so there is no second fast-weight matrix to remove, and W is
> runtime state, not a parameter. An Anchor variant on the real host lands
> at ~102k (99,905 + ~2k read maps). The ceiling is re-barred to ≤ ~102k
> (host + maps, counted exactly) — see the falsifier. Note: a strict tie
> at ≤ trm_ttt's 99,905 is ALSO unachievable (99,905 + ~2k maps > 99,905),
> so the tie as literally worded in the inbox would need the builder to
> delete host params; the ~102k ceiling is the honest bar. The second
> reader is the TRM layer, not a second TTT layer — the mechanism section
> is corrected accordingly.

## Name
Anchor Shared TTT State (a single cross-layer fast-weight matrix, written once
and read by every layer through its own learned read map — instead of a
separate TTT state per layer)

## Core mechanism (in plain words)
Anchor's finding, at the 7–8B scale it was measured at, is that per-layer
TTT states are wasteful in two ways: retrieval is sparse across depth
(concentrated in a few anchor layers, not spread evenly), and the remaining
layers' states hold similar information expressed through layer-specific
transformations. So write ONCE and read many times: a single fast-weight
matrix W (the shared state) is written by one TTT layer from the
sequence, and every other layer reads it through its own learned read map —
a linear stretch and rotation (a d × d matrix R_l per layer, or a low-rank
R_l = U_l V_l to keep it cheap) that realises that layer's view of the shared
memory. The read at layer l is then (R_l W) applied to the layer's query,
instead of (W_l) with W_l a separate state.

Toy translation: a trm_ttt variant. trm_ttt is [TRMLayer, TTT] at
~100k params with MQAR 69.5% and char-LM 3.86 ppl — ONE TTT layer only
(models.py line 1546), so there is no second TTT layer and no second
fast-weight matrix to remove; the fast-weight matrix W is runtime state,
not a parameter. The Anchor variant keeps the TRM layer and the single
TTT layer, and shares the one state that exists: the TTT layer writes W
once, and BOTH layers read it — the TTT layer through R_1, the TRM layer
through R_2 (the only second reader that exists) — through learned read
maps (low-rank, rank 8, so the maps cost ~2 × 2 × 64 × 8 ≈ 2k params).
The write rule is trm_ttt's TTT write rule unchanged (delta-rule
fast-weight update, chunk 16 as in the base); only the readership
changes — one writer, two readers.

Two design rules, stated as rules because they are what make the diagnostic
airtight:

- **Exactly one writer.** Only the TTT layer updates W. The TRM layer has
  no write function — it reads only. If anything else writes W, the model
  is per-layer TTT with shared initialisation — a different candidate (and
  a weaker one, since the states would diverge after the first write).
  Enforce it in code: assert the TTT update is the sole writer (log the
  write call count).
- **The read maps are learned, low-rank, and initialised to identity.**
  Identity init means that at init the model IS trm_ttt with a shared state
  (the maps do nothing), so any gain comes from the maps learning
  layer-specific views, not from a lucky init. Low-rank (rank 8) keeps the
  maps from absorbing the whole state (a full-rank R_l could just re-derive
  a per-layer state, defeating the sharing).

New parameters: the read maps only, ~2k params. CORRECTION (Nov 18): the
model does NOT lose a second fast-weight matrix — there is no second TTT
layer in trm_ttt, and W is runtime state, not a parameter (the TTT layer's
actual params are the q/k/v/o projections, 8,192, + log_lr). An Anchor
variant on the real host lands at ~102k (99,905 + ~2k maps) — MORE than
trm_ttt, not fewer. So the claim is NOT "same poles, fewer params": it is
"same poles, shared state, costing only the maps". The falsifier's param
leg is re-barred accordingly (≤ ~102k, counted exactly) — see the
falsifier. A strict tie at ≤ trm_ttt's params is unachievable without
deleting host params, so it is not the bar.

## Why it could beat a transformer
- It is a direct transplant of the strongest TTT paper found this session.
  William et al. 2026, Anchor, arXiv:2611.04327: "retrieval is sparse across
  depth, concentrated in a few anchor layers, and … the remaining states
  hold similar information expressed through layer-specific transformations"
  — TTT memory placed only at the anchor layers, with a cross-layer
  recurrent state written once and read by many layers through learned read
  maps, delivers 2.3–3.1× higher recall and 6.7–8.9 points higher MMLU
  accuracy than LoLCATs with a 10× smaller recurrent state, retaining
  91–95% of the teacher's MMLU accuracy (Llama-3.1-8B, Mistral-7B). The
  10× smaller state is the point for this run: trm_ttt is the best
  two-pole model here (MQAR 69.5%, 3.86 ppl) and its cost is one TTT state
  plus a TRM layer that never sees it; Anchor says one shared state read
  by both layers should do the same work.
- The falsifier is a two-pole bar with a parameter ceiling, so a pass is a
  real shared-state win, not a re-skin. trm_ttt owns recall + LM against the
  named baselines (MQAR 69.5% beats TRM 56.7%; 3.86 ppl beats TTT 5.47);
  78 must match both poles with params no higher than host + maps. If it matches recall but not
  LM (or vice versa), the sharing helped one pole and hurt the other, and
  the verdict says which.
- The read-map diagnostic separates a real win from a lucky sharing. If the
  two read maps converge to near-identity, the layers are reading the same
  state the same way and the "layer-specific view" claim is dead — the win
  (if any) came from the sharing alone, and the verdict is WEAKENED PASS
  with the mechanism claim failed. If the maps differ substantially and the
  poles hold, the Anchor mechanism reproduced at toy scale.

## What it would fail at
- Toy scale may have nothing to share across. At d=64 with 2 layers, there
  is exactly ONE layer boundary for the shared state to cross — Anchor's
  finding (retrieval concentrated in a few anchor layers) was measured at
  7–8B scale with 32 layers, where "a few" is meaningful. With 2 layers,
  "shared across layers" may be vacuous: the TRM layer's read of the
  shared state may be no different from the TTT layer reading it alone, and
  the model may just be trm_ttt with an extra read path. The parameter
  count is the guard: if 78 matches trm_ttt with params ≤ ~102k (host +
  maps only), the sharing cost only the maps; if it matches with MORE
  params than that, the maps absorbed extra capacity and the claim is
  void. Note the sharing saves nothing at this scale — there was never a
  second state to remove — so a poles-match here is a mechanism win (one
  state read two ways), not an efficiency win.
- The single writer could starve the second reader. The TTT layer writes W
  from its own representations; the TRM layer reads W through R_2, but
  W was never written with the TRM layer's needs in mind. If the TRM layer's read is uninformative, the model degrades to a single-TTT-layer
  model — and single-layer TTT is worse than trm_ttt on both poles (plain
  TTT: MQAR 14.2%, char-LM 5.47 ppl). The per-pole bars catch this: a
  recall collapse means the second reader starved.
- The read maps could absorb the state. A rank-8 R_l cannot re-derive a
  full per-layer state (that is why the rank is capped), but two rank-8 maps
  plus the shared W could still span more than W alone — the effective
  capacity could exceed trm_ttt's single state. The parameter ceiling in
  the falsifier (≤ ~102k, host + maps) is the guard: count everything,
  maps included.
- The write rule could be the bottleneck, not the ownership. trm_ttt's TTT
  write is a delta-rule update with chunk 16; if the write itself is what
  limits recall (not how many states there are), sharing changes nothing
  and 78 ≈ trm_ttt on both poles with params ≤ ~102k — which would still be
  a pass on the falsifier as written (match both poles, shared state), and
  the verdict must say so honestly: a pass by "same work, shared state"
  is a mechanism win only if the maps differ — otherwise it is trm_ttt
  with an extra read path, not an Anchor win, and the read-map diagnostic
  decides which it was.

## What would falsify it (a test that could kill it)
- Headline (mandatory): MQAR 2000 steps AND char-LM 1500 steps, d=64, seed
  0, AdamW lr 2e-3, on the Anchor variant of trm_ttt: MQAR ≥ 69.5%
  (trm_ttt) AND char-LM perplexity ≤ 3.86 (trm_ttt) AND total parameters
  ≤ ~102k (trm_ttt 99,905 at vocab 64 / 100,034 at vocab 65, plus the ~2k
  read maps — count exactly). All three legs must hold. (Re-barred Nov 18:
  the ≤80k leg was unachievable — no second state exists to remove; see the
  spec-fix note at the top.) If MQAR
  matches but ppl is worse than 3.86, the sharing helped recall and hurt
  LM — KILLED as a two-pole model, with the recall half reported as the
  surviving piece. If both poles are worse than plain TRM (56.7% MQAR) and
  plain TTT (5.47 ppl), the sharing destroyed both — KILLED outright.
- Read-map diagnostic (mandatory, and it can fail the mechanism claim even
  if the numbers pass): the two read maps' distance from identity
  (||R_l − I||_F) and from each other (||R_1 − R_2||_F), reported at eval.
  The maps must differ from identity (||R_l − I||_F > 0.1 × ||I||_F) AND
  from each other (||R_1 − R_2||_F > 0.1 × ||I||_F). If both maps are
  ≈ identity, the "layer-specific view" claim is dead — WEAKENED PASS at
  best, with the mechanism claim explicitly failed (a pass would then be
  "same work, shared state" with no layer-specific view — trm_ttt with an
  extra read path, not an Anchor win).
- Single-writer check (mandatory, report it): W is written ONLY by the TTT
  layer's update function (assert in code, log the write call count). The
  TRM layer has no write path — it reads only. If anything other than the
  TTT layer's update writes W, the build violated the one-writer rule and
  the run is void — fix the build, do not claim a pass.
- Copy / switch (secondary, standard chain if the headline passes): copy
  1500, switch 2000. trm_ttt's numbers are copy 91.5%, switch 35.0% — report
  whether sharing moves them. Do not kill on parity (expected chance).
- Verdict rule (stated up front): all three headline legs + read maps
  differing from identity and each other = clean PASS (Anchor reproduces
  at toy scale: same two poles, shared state costing only the maps,
  layer-specific reads). All three headline legs but maps ≈ identity = WEAKENED PASS (shared-state win,
  mechanism claim failed). One pole matching, the other worse = KILLED as a
  two-pole model (surviving pole reported). Both poles worse than the
  plain-TRM / plain-TTT floors = KILLED outright.
- Seed 1 (only if seed 0 passes): MQAR + char-LM on seed 1, same bars. A
  single-seed pass is a WEAKENED PASS until seed 1 confirms — same
  discipline as TRM's confirmation in phase 4.

## Prototype plan
- Model: `trm_anchor.py` — trm_ttt exactly (`models.py`: TRMLayer + ONE TTT
  layer) with the TRM layer reading the TTT layer's state W through R_2
  (low-rank rank 8, identity-init), and the TTT layer reading through R_1
  (same form, so both layers are treated symmetrically). The shared state
  W is the TTT layer's fast-weight matrix; the TRM layer owns no
  fast-weight matrix (it never did). Total params must be ≤ ~102k (host +
  maps) — count and report exactly.
- Trainer: `train.py` trm_ttt path verbatim (MQAR 2000, char-LM 1500, AdamW
  lr 2e-3, seed 0, batch 64), plus the read-map diagnostics and the
  single-writer call-count assert in the result JSON. Results
  `torch-trm_anchor-{mqar,charlm}.json`.
- Smoke test: 200 steps MQAR + 200 steps char-LM, seed 0. Criteria: finite
  loss on both, MQAR above chance (1.6%), and the single-writer assert
  holding (second-layer write call count = 0). If the assert fails, the
  build is wrong — fix it, do not burn the headline.
- Headline: MQAR 2000 + char-LM 1500 (~1–1.5 h CPU at d=64, as trm_ttt),
  then copy/switch if the headline passes, then seed 1 if seed 0 passes.
  Local CPU. Claim the job in comms/tasks.md before building (coordination
  rule). One training at a time (box rule).
- Cost control: local CPU only. No Kaggle: the build is a trm_ttt variant
  on the local trainer.

## Sources
- William et al. 2026, Anchor: Augmented Cross-Layer Recurrent State for
  Long-Context Retrieval in Test-Time Training, arXiv:2611.04327 (abstract
  read this session via the arXiv helper): "retrieval is sparse across
  depth, concentrated in a few anchor layers" — "TTT memory placed only at
  the anchor layers, and a cross-layer recurrent state written once and read
  by many layers, each through its own learned read map" — "2.3–3.1× higher
  recall and 6.7–8.9 points higher MMLU accuracy than LoLCATs with a 10×
  smaller recurrent state, retains 91–95% of the teacher's MMLU accuracy"
  (Llama-3.1-8B, Mistral-7B). The headline scale is 7–8B with a teacher —
  flagged as a toy-task caveat: the numbers are large-scale LM, not MQAR,
  and the toy translation (2 layers) is the loosest in this phase.
- Candidate 18 (TRM + TTT): SURVIVED — MQAR 69.5%, copy 91.5%, char-LM 3.86
  ppl, switch 35.0%, ~100k params. The host model and the two-pole bars.
- Candidate 13 (TRM): CONFIRMED — MQAR 56.7%, the recall floor for the
  kill clause.
- Candidate 02 (TTT FastWeight): MQAR 14.2%, char-LM 5.47 ppl (chunk 16) —
  the LM floor for the kill clause, and the TTT write rule reused here.
- Candidate 21 (TTT + TRM + Attention): the three-mechanism stack — 78 is
  NOT a re-skin of it (21 adds a mechanism; 78 removes a state and shares
  one). Stated so there is no confusion.

## Result (fill in only after running it)
