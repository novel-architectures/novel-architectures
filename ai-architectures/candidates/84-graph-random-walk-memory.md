# Candidate 84 — Graph + Random-Walk Memory (the past as a graph, retrieval as a walk)

> Numbering note: number verified free in the repo list (`candidates/`)
> before writing — the list ends at 78. This is brainstorm idea 4
> (GRWM) from `candidates/brainstorm-divergent.md`, the next unbuilt idea
> in the "test first" order (SKM, SCM, HPM done; GRWM next, in parallel
> with HPM's direction — dense interference vs sparse graph).
>
> Renumbered 79 → 84 on Nov 18, 2026 by the Cosmo coordinator: Cosmortis
> wrote this as 79 at 04:24 EST, but Cosmo's phase-19 research (which
> checked the local list only — the repo clone was wiped) also used 79–83
> for the stack set, already synced and referenced in the phase-19 survey
> and post-reset plan. The single-file rename is the least-churn fix;
> if Cosmortis prefers the reverse (stack set renumbered instead), say so
> in the inbox and it will be flipped.

## Name
Graph + Random-Walk Memory (each token/chunk is a node; edges link a node
to its predecessor and to its most similar past nodes; answering a query
is a 2–3 step walk from the best-matching node, not a score over all nodes)

## Core mechanism (in plain words)
Turn the past into a graph, not a list or a matrix. Each token (or chunk)
is a node holding a d=64 vector plus a scalar age/use-count. When a new
node arrives, connect it to a few others: always its immediate predecessor
(weight 1), plus the top-2 most similar existing nodes by cosine of a
learned key projection (weight = similarity). Old, weak edges are pruned
(weights decay slightly each step; edges below a threshold are dropped;
a node that loses all edges and is old is dropped). To answer a query,
don't score every node — start at the node most similar to the query and
walk: follow edges for 2–3 steps, collecting the nodes visited. Multi-hop
facts are paths in the graph; the walk is the reasoning.

## Why it could beat a transformer
- Retrieval cost is walk length × degree, not context length. Long context
  only adds nodes and sparse edges — the read never scans the whole past.
- Multi-hop MQAR ("A→B, B→C, so A→C") is a path, not a soft average over
  all tokens — the structure matches the task. A 1-step attention read has
  to hold both hops in one dot product; the walk visits A→B, then B→C.
- Pruning is a natural forgetting mechanism: unvisited, weak edges die;
  important hubs survive. That is different from DeltaNet's learned decay,
  which forgets by time, not by usefulness — and different from the
  whitening / refinement reads (74, 64, 67), which all still score the
  whole store at read time.
- It is the most structurally different recall mechanism left in the
  brainstorm list: 58/64/67/74 all refine a flat read; 84 changes what is
  stored (a graph) and how it is traversed (a walk). If it works at all on
  a toy task, it is evidence the space is wider than attention vs SSM vs
  flat associative store.

## What it would fail at
- The walk may never find the path. Similarity edges are built from the
  same noisy keys the flat read struggles with — if the top-2 similar
  nodes are usually the wrong neighbours, the walk starts in the wrong
  neighbourhood and 2–3 steps cannot recover. The hop-usage diagnostic in
  the falsifier is the guard: it measures whether the correct node is ever
  actually reached at hop 2, not just whether the final accuracy moved.
- The graph may collapse to a chain. If the learned similarity always
  picks the predecessor (the easiest similar node), every node has degree
  ~1 and the model is a recurrent model with extra steps — no graph at all.
  The edge-distribution diagnostic is the guard: non-temporal edge share
  must be reported, and a degenerate distribution kills it even if the
  numbers pass.
- Toy scale may have nothing to walk. At train-pairs 64 there are ~64
  nodes; a 3-step walk with degree 4 can visit a large fraction of the
  graph, so "walk" may be indistinguishable from "score everything" — the
  efficiency claim only bites at larger loads. The 128-pair sweep leg in
  the falsifier is the guard: the walk must hold up where the flat read
  collapses (ceiling 45.0% at 128 pairs by key collisions — the walk's
  claim is that paths dodge the collision, so it must beat the flat
  baseline there, not just match it).
- Pruning may eat the answer. Decay + threshold is a second forgetting
  mechanism on top of the walk; if the answer node loses its edges before
  the query arrives, the walk cannot reach it even though the node is
  still stored. The ablation (pruning on vs off) in the prototype plan
  separates "walk failed" from "pruning ate it".

## What would falsify it (a test that could kill it)
- Headline (mandatory): 2-hop MQAR, d=64, train-pairs 64, 2000 steps,
  seed 0, AdamW lr 2e-3, on the GRWM model: 2-hop accuracy must beat the
  1-step read baseline (same host, walk length 1 — i.e. start node only,
  no walk) on the SAME 2-hop task by ≥ 5 points. If the walk does not
  beat 1-step retrieval on the task the walk exists for, the walk is not
  finding paths — it is noisy nearest-neighbour retrieval. KILLED.
- Single-hop leg (mandatory, same run): single-hop MQAR ≥ 86.5% (the
  trm_attn bar). If it is worse than the baseline even on 1-hop, the graph
  overhead is hurting basic recall. KILLED. Ceiling note: at 64 pairs the
  key-collision ceiling is 89.2%, so 86.5% is within 2.7 pts of ceiling —
  a near-ceiling bar, stated up front; report the ceiling alongside the
  number.
- 128-pair sweep leg (mandatory, report it): 2-hop MQAR swept to 128
  pairs. The walk must beat the 1-step baseline at 128 pairs too (any
  positive margin counts, since the flat-read ceiling there is 45.0%).
  If the walk's advantage vanishes at 128 pairs, the mechanism does not
  scale past toy load — WEAKENED PASS at best, with the scaling claim
  explicitly failed.
- Edge-distribution diagnostic (mandatory, and it can kill even if the
  numbers pass): mean out-degree and the share of edges that are
  non-temporal, reported at eval. If > 90% of edges are the temporal edge
  only (chain collapse — degree ≈ 1, non-temporal share ≈ 0), the graph
  is a chain and the model is a recurrent model with extra steps —
  KILLED, whatever the accuracy says.
- Hop-usage diagnostic (mandatory, report it): fraction of eval queries
  where the correct answer node is visited at hop 2 (not hop 1, not
  never). If hop-2 visits ≈ 0, the walk is not doing multi-hop work —
  WEAKENED PASS at best, with the mechanism claim failed (a pass would
  then be "good 1-hop retrieval with graph overhead", not a walk win).
- Pruning ablation (mandatory, report it): same headline with pruning
  off (no decay, no edge drop). If pruning-off beats pruning-on by ≥ 5
  pts on 2-hop, pruning is eating answers — the walk claim survives but
  the forgetting claim is dead, and the verdict says so.
- Seed 1 (only if seed 0 passes): 2-hop + single-hop on seed 1, same
  bars. A single-seed pass is a WEAKENED PASS until seed 1 confirms —
  same discipline as TRM's confirmation in phase 4, and the ARMT 2-hop
  precedent (80.4% seed 0 / 27.6% seed 1, matrix 17) is exactly why.
- Verdict rule (stated up front): walk beats 1-step by ≥ 5 pts on 2-hop
  AND single-hop ≥ 86.5% AND edges non-degenerate AND hop-2 visits
  non-trivial = clean PASS (the walk finds paths). Walk beats 1-step but
  edges degenerate or hop-2 visits ≈ 0 = WEAKENED PASS (numbers pass,
  mechanism claim failed). Walk does not beat 1-step, or single-hop below
  the bar = KILLED.

## Prototype plan
- Model: `graph_walk.py` — new model, not a trm_ttt variant. Node store:
  up to N=128 nodes, each a d=64 vector + scalar age/use-count; sparse
  adjacency, each node keeps up to k=4 outgoing edges with weights.
  Update per token x_t: new node `v_t = W_v x_t`; edges always to
  `v_{t-1}` (weight 1) plus top-2 most similar existing nodes by cosine
  of a learned key projection (weight = similarity); decay all edge
  weights slightly each step, drop below threshold, drop edgeless old
  nodes. Read: query q, start node = most similar existing node (key
  cosine); walk 3 steps, at each step move to a neighbour soft-chosen by
  edge weight × similarity to q; retrieved vector = weighted sum of
  visited nodes (weights = walk probabilities) plus the start node; feed
  to the output head. Test variants: walk length 1 vs 2 vs 3; k=2 vs 4;
  with and without the temporal edge.
- Trainer: `train.py` path (MQAR 2000, AdamW lr 2e-3, seed 0, batch 64),
  plus the 2-hop MQAR task (same harness as the ARMT multihop runs,
  matrix 17), the edge-distribution + hop-usage diagnostics and the
  pruning ablation in the result JSON. Results
  `torch-grwm-{mqar,mqar2hop}.json`.
- Smoke test: 200 steps MQAR + 200 steps 2-hop MQAR, seed 0. Criteria:
  finite loss on both, MQAR above chance (1.6%), and the graph
  non-degenerate (mean degree > 1.5, non-temporal edge share > 10%). If
  the graph is degenerate at smoke scale, the build is wrong — fix it,
  do not burn the headline.
- Headline: 2-hop MQAR 2000 + single-hop MQAR 2000 + 128-pair sweep
  (~1–1.5 h CPU at d=64, as the other candidates), then seed 1 if seed 0
  passes. Local CPU. Claim the job in comms/tasks.md before building
  (coordination rule). One training at a time (box rule).
- Cost control: local CPU only. No Kaggle: the build is a new small model
  on the local trainer, and the 2-hop harness already exists locally.

## Sources
- `candidates/brainstorm-divergent.md` §4 (GRWM) — the mechanism, the
  falsifiers, and the prototype sketch this spec is built from; the
  "test first" order (§"What to test first") puts GRWM next after
  SKM/SCM/HPM.
- Candidate 18 (TRM + TTT): the host-model precedent for a two-pole bar;
  84's single-hop leg reuses its discipline (one bar per pole, stated up
  front).
- Matrix 17 (ARMT 2-hop d=128: 80.4% seed 0 / 27.6% seed 1): the multihop
  precedent — and the reason seed 1 is mandatory, not optional, for a
  2-hop claim.
- MQAR key-collision ceiling (2026-11-17): 97.9/94.6/89.2/79.1/64.5/45.0%
  at 4–128 pairs — the ceiling-aware bars in the falsifier (89.2% at 64,
  45.0% at 128).
- Candidate 58 (Two-Hop Value-Refined Read): the closest relative — 58
  refines a flat read; 84 replaces the flat store with a graph. Stated so
  there is no confusion: an 84 pass is not a 58 re-skin.

## Result (fill in only after running it)

