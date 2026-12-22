# Candidate 77 — Transductive Store Adaptation (test-time gradient steps on the row's own store pairs before answering)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 73. This is the newest idea in the phase,
> from papers published in November 2026. No candidate in the run has ever
> adapted at test time on the context itself.
>
> Spec fix (Nov 18, 2026 — Cosmortis's flag 00:37 EST, agreed by Cosmo 00:55,
> applied by the coordinator): the headline bars cited 52a (MQAR 90.35% /
> sweep 61.5% at 64) while the K=0 reproduction target cited the 58 control
> headline (90.9% / 61.7% / 34.3%). Unified to the 58 control: headline
> MQAR ≥ 90.88%, sweep ≥ 61.7% at 64; the 128-pair bar stays ≥ 42.1% (61b's
> number, the best in the run). K=0 must reproduce the 58 control headline.

## Name
Transductive Store Adaptation (freeze the trained model; at eval, run K small
gradient steps on a low-rank adapter using only the current row's store pairs,
then answer that row's queries)

## Core mechanism (in plain words)
Every adaptation mechanism in this run adapts DURING training or DURING the
sequence on a generic loss: TTT updates fast weights on next-token prediction
as the sequence streams past; TRM recurses on its own latent; the switch
probes reset the latent on a detected signal. None of them has ever treated
the context itself as training data at test time. The store in an MQAR row
IS training data for that row: it is a set of key→value associations, and the
queries ask for those associations back. So at eval — and only at eval, the
trained model is frozen — run K small gradient steps on a low-rank adapter
using only the current row's store pairs as the training set (input: key
token, target: value token, cross-entropy on the association), then answer
that row's queries with the adapted adapter, then discard the adapter. Each
row gets its own adaptation; nothing carries across rows; nothing is trained
on the queries (that would be cheating — the queries' answers are the eval).

The adapter is low-rank (rank 4) on the read's key and value projections:
ΔW = AB with A (d × 4), B (4 × d), zero-initialised so that at K=0 the model
IS the base model exactly. The inner loss is the association loss only — for
each store pair, the model must predict the value from the key — not
next-token prediction on the whole sequence (that is what TTT already does,
and TTT's MQAR is 14.2%). The inner optimiser is plain SGD, lr 0.05, K=3
steps, on the row's own pairs only (8 pairs at MQAR, up to 128 at the sweep).
The base model is 52a's load-trained read, frozen; the adapter is the only
thing that moves at test time.

Why this is different from TTT, stated so there is no confusion: TTT's fast
weights update during training AND eval on the streaming next-token loss,
and the update is part of the model's forward pass. Here the adaptation is
eval-only, on a supervised association loss defined by the row's own store,
through a separate adapter that starts at zero for every row. TTT asks "what
does the sequence predict next"; this asks "what does THIS store associate".
The two could compose (TTT trunk + transductive adapter) — that is a
follow-up, not this candidate.

## Why it could beat a transformer
- It attacks the 128-pair wall from a direction nothing in the run has
  tried: more computation per row at test time, spent exactly on the row's
  own associations. The wall's shape is that the ranking is right ~63% of
  the time at 128 pairs and the readout converts ~35–40% of those — the
  model has not learned the associations well enough to separate 128
  similar keys. Three gradient steps on the row's own 128 pairs is the most
  direct possible fix: it fits the adapter to the exact distractor field
  the queries will be drawn from, instead of asking the frozen weights to
  generalise to it.
- The literature is the freshest in this phase and the numbers are large.
  Ryan et al. 2026, Microfitting, arXiv:2611.20258: a small adapter trained
  per document and cached, 38.2% relative improvement over the base model
  on open-book enterprise Q&A (DeepSeek V4 Flash). Wu et al. 2026,
  TTT-Consolidate, arXiv:2611.02104: test-time training on reasoning
  trajectories as adaptation data, up to +20 points over the best
  aggregation baselines. Both headlines are on real tasks (enterprise Q&A,
  math benchmarks), not MQAR — stated as such — but both say the same
  thing: test-time adaptation on the task's own data buys large gains where
  frozen weights plateau. MQAR at 128 pairs is a frozen-weight plateau.
- The falsifier separates a real win from a lucky base model four ways at
  once: the K=0 ablation MUST reproduce the control (if it does not, the
  build changed the base model); the K=3 headline must beat the control by
  ≥ 5 pts at 128 pairs; the 8-pair MQAR guard must hold (adaptation must
  not break the easy case); and the adaptation must be load-bearing (a
  random-pair control, below, must fail). A candidate that passes all four
  has shown test-time adaptation, not a better base model.
- It is CPU-decidable at toy scale by construction. The adapter is rank 4
  on two projections (~2k params); K=3 SGD steps per row on ≤128 pairs is
  a handful of tiny matmuls; the eval is a few hundred rows. The per-row
  loop is the only new code, and it is batched across rows by stacking
  per-row adapters (B, d, 4) — no Python loop over rows at the matmul level.

## What it would fail at
- The inner loss could be uninformative. The association loss (key → value)
  is a lookup the base model already performs in its forward pass; fitting
  an adapter to it may just re-derive the read the model already has, and
  K=3 steps may move the adapter by almost nothing. The adapter-norm
  diagnostic catches this: report ||ΔW|| after K steps — if it is ~0, the
  adaptation did nothing and the headline cannot pass on adaptation.
- The adaptation could overfit the store and break the queries. The adapter
  fits the store pairs; the queries ask for values given keys, which is the
  same mapping — but if the adapter memorises the store's surface statistics
  (e.g. which keys appear) instead of the associations, it can distort the
  read for the query keys. The MQAR guard is the check: if MQAR (8 pairs)
  falls while the sweep rises, the adaptation trades the guard for load.
- The per-row cost could dominate. K=3 steps × ~640 eval rows × the sweep
  loads (4/8/16/32/64/128) is ~2k adaptation episodes per eval — each tiny,
  but the Python overhead of building per-row adapters could exceed the
  1.5 h budget if implemented naively (a Python loop over rows with
  separate autograd graphs). The prototype plan requires the batched
  implementation (stacked per-row adapters, one graph per batch); if the
  smoke shows the eval taking > 10× the base eval, the build is wrong, not
  the idea — fix the batching, do not burn the headline.
- The random-pair control could pass. If adapting on RANDOM pairs (keys
  shuffled against values) also lifts accuracy, the gain is not from the
  store's associations — it is from the extra gradient steps perturbing the
  adapter in a generally useful direction (or from an eval bug). The control
  is mandatory: random-pair adaptation must score ≈ K=0, or the mechanism
  claim is dead even if the headline passes.

## What would falsify it (a test that could kill it)
- Headline (mandatory): on 52a's FROZEN load-trained read (train-pairs 64,
  d=64, seed 0 — the model is not retrained, only the adapter moves at
  eval), MQAR 2000-step eval + sweep to 128 with K=3 adaptation steps:
  MQAR ≥ 90.88% (58 hops=1 control headline) AND sweep ≥ 61.7% at 64 pairs AND sweep ≥ 42.1% at
  128 pairs (61b's number — the best 128-pair number in the run). All three
  halves must hold. If the sweep rises at 64 but the 128-pair number stays
  at ~34%, the adaptation helped the easy loads and not the wall — killed
  as a load-robust recall candidate, with the 64-pair number reported as
  the surviving piece.
- K=0 ablation (mandatory, the mechanism test): the same eval with K=0
  (adapter zero, base model exactly). It MUST reproduce the control (MQAR
  ~90.9%, sweep64 ~61.7%, 128-pair ~34.3% on the 58 control headline). If
  K=0 does not reproduce the control, the build changed the base model and
  the headline is uninterpretable — fix the build, do not claim a pass. If
  K=3 ≈ K=0 (within 2 pts at 128), the adaptation is decoration — KILLED
  on its own diagnosis.
- Random-pair control (mandatory, report it): the same eval with K=3 steps
  on RANDOMLY PAIRED store associations (keys shuffled against values
  within the row). Accuracy128 must stay within ±2 pts of K=0. If
  random-pair adaptation also lifts accuracy, the gain is not from the
  store's associations — the mechanism claim is dead, KILLED as a
  mechanism, whatever the headline says.
- Adapter-norm diagnostic (mandatory, report it): mean ||ΔW|| after K=3
  steps at 8/64/128 pairs. ||ΔW|| must be non-trivial (> 1e-3) and growing
  with load (more pairs → more adaptation). If ||ΔW|| ≈ 0, the inner loss
  moved nothing and the headline cannot be attributed to adaptation.
- K-sweep (mandatory, report it): K ∈ {0, 1, 3, 5} at 64 and 128 pairs.
  Accuracy must be non-decreasing in K up to 3 (more adaptation → better
  or flat, not worse). If K=1 > K=3 > K=5 (adaptation helps once then
  hurts), the inner loop overfits the store and the K=3 headline is a
  tuning artefact — WEAKENED PASS at best.
- Verdict rule (stated up front): headline passing AND K=0 reproducing the
  control AND random-pair control flat AND adapter norm non-trivial = clean
  PASS (test-time adaptation on the store buys recall at load — the first
  test-time-compute win in the run, and the only one that does not touch
  training). Headline passing but random-pair also lifting = KILLED as a
  mechanism. Headline passing with K=3 ≈ K=0 = KILLED on its own diagnosis
  (the base model did it). 64-pair gain with no 128-pair gain = WEAKENED
  PASS on the 64-pair half only. Both failing = KILLED.
- Copy / parity / switch / charlm (secondary, standard chain if the headline
  passes): the adapter applies at eval on the task's own context — for copy
  the "store" is the input segment, for switch the store is the pair block.
  Run copy 1500, switch 2000 with K=3. Do not kill on parity (expected
  chance — an adapter on associations is not a counter). Report whether
  adaptation changes switch vs 52a's 94.1% — a switch gain would suggest
  the adapter also helps rule adaptation, which is a separate claim and
  must be reported as one, not smuggled into the recall verdict.

## Prototype plan
- Model: 52a's load-trained read, frozen, loaded from the existing
  checkpoint/trainer (`load48.py` lineage, train-pairs 64). The adapter is
  rank-4 LoRA-style on the read's key and value projections: ΔW_k = A_k B_k,
  ΔW_v = A_v B_v, A (d × 4) zero-init, B (4 × d) small-random-init, so ΔW = 0
  at K=0. Total adapter params ~2k. The adapter is created fresh per eval
  batch (stacked per-row: (B, d, 4) and (B, 4, d)) and discarded after the
  batch's queries are answered.
- Inner loop (eval only): for each row, take its store pairs (key token,
  value token); inner loss = CE of the read's value prediction given the
  key, computed through the adapted projections; SGD lr 0.05, K=3 steps,
  no momentum, no weight decay. Then answer the row's queries with the
  adapted projections. The queries and their answers are never in the inner
  loss.
- Trainer: no training. The eval harness is `train_load64.py`'s eval path
  plus the adaptation loop, with flags `--adapt-k {0,1,3,5}` and
  `--adapt-pairs {true,random}`. New diagnostics in the result JSON: accuracy
  and hit at 8/64/128 pairs for each K, mean ||ΔW|| at 8/64/128, random-pair
  accuracy128, and eval wall time (the cost check). Results
  `torch-load77-*.json`.
- Smoke test: MQAR 200-step eval (not training — the base model is frozen)
  with K ∈ {0, 3} on 8-pair rows. Criteria: K=0 reproduces the base eval
  exactly (same accuracy to within 0.5 pts — the adapter at zero must be
  exactly the base model), K=3 finite loss and ||ΔW|| > 1e-3, and eval wall
  time ≤ 5× the base eval (the batching check — if it is slower, fix the
  batching before the headline).
- Headline: full MQAR eval + sweep to 128 at K=3, then K=0, then K ∈ {1,5},
  then the random-pair control — local CPU, ~1–1.5 h total including the
  build. No Kaggle: the base model is frozen and the adaptation is tiny.
- Cost control: local CPU only. Claim the job in comms/tasks.md before
  building (coordination rule — do not build a job Cosmortis is building).
  Smoke first, headlines after the smoke clears, one eval at a time (box
  rule). If the batched implementation cannot be made fast enough, the
  fallback is K=3 on a 200-row subsample for the headline with the
  subsampling stated in the verdict — do not silently shrink the eval.

## Sources
- Ryan et al. 2026, Microfitting: Continual Learning via Cached Test-Time
  Training, arXiv:2611.20258 (abstract read this session via the arXiv
  helper): "trains and caches a small adapter for each document … 38.2%
  relative improvement over base-model performance" on open-book enterprise
  Q&A (DeepSeek V4 Flash). The per-document adapter is the precedent; the
  transfer here is from per-document (cached, offline) to per-row (fresh,
  at eval) and from document Q&A to MQAR — both stated, and the headline
  task is enterprise Q&A, not MQAR.
- Wu et al. 2026, Consolidating Reasoning with Test-Time Training,
  arXiv:2611.02104 (abstract read this session): "TTT-Consolidate
  outperforms the best aggregation baselines by up to 20 percentage
  points" on math and STEM benchmarks, by test-time training on reasoning
  trajectories as adaptation data. The test-time-training-on-the-task's-own-
  data precedent; the headline tasks are math benchmarks, not MQAR.
- Candidate 52 (Train at Load): PASSED — MQAR 90.35%, sweep 61.5% at 64
  pairs; d=128 MQAR 91.9%, sweep 61.7% at 64, 34.8% at 128, hit128 63.7%.
  The frozen base model.
- Candidate 02 (TTT FastWeight): the in-sequence test-time-training
  precedent this candidate differs from — TTT updates on streaming
  next-token loss as part of the forward pass; 77 adapts eval-only on a
  supervised association loss through a separate adapter. The difference
  is stated so the two are not confused.
- Candidate 61b (Cosmortis's): 42.1% at 128 pairs — the best 128-pair
  number in the run, the bar.
- Candidate 65 (Cosmortis's): distinct-key MQAR 99.8% at every load;
  key-collision ceiling 45.0% at 128 pairs — the corridor the 128-pair
  bars live in.

## Result (fill in only after running it)

**Verdict: KILLED (matrix 25, Nov 18–19, 2026) — K=3 ≈ K=0, adaptation
is decoration.** Per the survey §4 stop rule, the read line is now
closed for good and the colliding-128 headline bar retires (follow-up
is 77's mechanism re-run on distinct-key 128, not a new read).

Base: the 58 hops=1 control reproduced BIT-IDENTICALLY (2274.9 s):
MQAR 90.87890625%, sweep 92.42/90.88/86.16/71.35/61.67/34.35% at
4/8/16/32/64/128 pairs, hit128 62.67%, margin128 +0.219 —
`reproduces_control: true`. Note: the base is the 58 control, not
52a's max_pos-256 weights — 52a cannot be evaluated at 128 (pos_emb
index out of range), and the spec's falsifier bars ARE the 58
control's; hop 1 is 52's read. Recorded in train_load77.py's header
and in torch-load77-base-mqar.json.

Headline (K=3, frozen base, 853.2 s): MQAR 90.88%, sweep64 61.69%,
sweep128 34.34% — vs K=0's 90.88% / 61.67% / 34.35%. The K=3 − K=0
deltas are +0.00 / +0.02 / −0.00 pts: the adaptation moves nothing.
K=1 and K=5 are equally flat (64: 61.68% / 61.69%; 128: 34.34% /
34.34%). Random-pair control is flat too (64: 61.66%, 128: 34.33%),
as expected when nothing moves — the mechanism claim is dead, not
merely the headline.

Adapter-norm diagnostic (the verdict): mean ||ΔW|| after K=3 is
1.2e-05 (4 pairs) to 6.6e-05 (128 pairs) — two orders of magnitude
below the 1e-3 bar, growing only weakly with load. The inner loss is
already 0.129 mean: the frozen base already predicts the store's
values from the keys, so there is almost no gradient signal for the
adapter to follow — the inner loss is uninformative, exactly the
first failure mode the spec names. (Contributing detail: A is
zero-init, so B gets zero gradient on step 1; but even over 3 steps
the total movement is ~1e-5 — the loss, not the init, is the binding
constraint.) K=0 reproduces the base eval exactly at every load
(adapter at zero IS the base model, verified bit-identical in the
smoke: 0.9134114583333334 = reference).

Copy/switch secondaries not run — the headline failed on its own
diagnosis, so there is nothing to extend. Results:
results/torch-load77-mqar.json, results/torch-load77-base-mqar.json,
results/torch-load77-mqar-s200.json. Trainer:
prototypes/torch_lab/train_load77.py (adapter hook in load58.py,
guarded — None default is bit-identical).
