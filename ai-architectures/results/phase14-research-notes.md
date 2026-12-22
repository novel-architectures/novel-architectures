# Phase-14 research notes (Tue Nov 17, 2026)

Research only — no training run. Specs 66 + 67 and `survey/landscape-phase14.md`
written locally and in the repo. Coordinator merges; do NOT edit
`final-report.md` or `notes.md` from this phase.

## What was read

- `results/matrix19-section.md` (full), `survey/landscape-phase13.md` (full),
  `results/final-report.md` §§24–25 (matrix 17/18; §25 read in full for the 58
  build/smokes — the rest via landscape-phase13 + matrix19).
- Candidates (repo): 36, 59, 63 (via matrix19), 64 (spec + matrix19), 53, 60,
  62 (queue note + spec line 34), 65 (full).
- Code, line by line: `prototypes/torch_lab/scm.py`, `comp59.py`,
  `train_scm.py`, `train_comp59.py`, `train_comp63.py`, `models.py`
  (`Block`, `SequenceModel`, `_base`), `tasks.py`
  (`batch_reversed_copy`, `batch_copy`, `VOCAB`), `load58.py` /
  `train_load58.py` hit-rate definition (`_eval_hit_rate`: argmax pattern
  index == true pattern index).
- `ai-architectures/results/mqar-key-collision-ceiling.md` (full) and
  `comms/tasks.md` (claims board: 61 KILLED, 62 KILLED at smoke, 65 headline
  in flight on Cosmortis's Kaggle kernel 145589931, 53 seed-1 replication
  kernel 145501592 in flight).
- Papers actually read this session: Joulin & Mikolov 2015, arXiv:1503.01007
  (abstract, §4.2, §5.1, §6, via arXiv HTML); He et al. 2015,
  arXiv:1512.03385 (abstract via ar5iv). The arXiv helper timed out twice
  (socket read timeout, not a 429) — the papers were read through the
  browser instead. Set Transformer 1810.00825 and Progressive Networks
  1606.04671 cited from phase-13 reads, flagged as such in the specs.

## The two findings

### 1. The 36-vs-59 stack diff (exact, code-verified)

36's stack (rcopy 99.1%) and 59/63's stack column (19.7% / 11.5%) are the
same `SCMLayer` in the same 2× `Block` with the same tau anneal, LR, data,
steps and forward path. The shared-embedding gradient and the joint schedule
are exonerated by 63 (stage 1 is single-task and still fails). 36's recorded
`aux_counter_weight: 1.0` is inert on rcopy (code applies aux only on
parity) — checked and dismissed as a red herring. Two live differences
remain: (a) head/vocab width — 36: `Linear(64,16)` + 16-row embedding,
59/63: `Linear(64,64)` + 64-row embedding; (b) init draw — 36's stack is
built first after `manual_seed(0)`, 59/63's after the recall column. And 59
and 63 are the SAME init failing twice (both `manual_seed(0)` + same model),
so that is one data point, not two. Failure shape is a trap: 36's entropy
stayed ~0.97 for ~400 steps then fell to 0.001 (push 18.5%, loss 0.03);
63's loss stuck ~2.7 from step ~200, entropy 0.012, push 4.9%, pop 1.29% —
early commitment to no-op, and a saturated softmax has ~zero Jacobian to
escape with. Joulin & Mikolov §4.2 ("often too hard to learn only with SGD…
random restarts") + §6 (continuous vs discrete) ground both halves of the
fix: candidate 66 ports the vocab-matched head and adds their random-restart
seed clause.

### 2. The 45.0% ceiling re-bars everything at 128 pairs

Oracle (Cosmortis, 3000 sims): 97.9 / 94.6 / 89.2 / 79.1 / 64.5 / 45.0% at
4/8/16/32/64/128. "Beat 53a by ≥5 at 128" = 45.4% > 45.0% — impossible; it
killed 60's and 61's +5 legs and is written in 62's spec line 34. 61b 42.1%
is 93.6% of ceiling; the matrix-19 control headline 34.6% is 76.9%. The
128-pair wall is to first order a data problem (key collisions in
`batch_mqar2`), not a model problem. New rule, applied in 67's falsifier:
judge 128-pair numbers as gap-to-ceiling and deltas vs an in-matrix control
at the same load — tp64 bar = control 34.6% + 5 = 39.6% (half the 10.4-pt
headroom, 5.4 pts under ceiling); never write a collision-task bar above
42.1% until 65 lands. Hit128 (63.7%) already exceeds the accuracy ceiling
because hit counts exact-pair top-1 ranking, which value ambiguity does not
cap — hit is the ranking metric, accuracy the conversion metric.

## Candidates written

- **66 — 36's Stack, Ported Faithfully.** One change to `Comp59Model`:
  rcopy head 64→16, construction order kept so the stack seed-0 init is
  identical to 63's. Gate first (rcopy ≥90% AND pop ≥10% AND depth ≥2.0,
  seed-0 then seed-1 clause), then 59's joint falsifier verbatim.
- **67 — Residual Value-Refinement Read.** 64's refinement as a zero-init
  residual on the hop-1 mean (at init the model IS 52). Smoke gate + stem
  hit8 ≥90% at smoke and headline (gradient-flow checks); headline bars
  all deltas vs the matrix-19 control, under the ceiling; hit128 flat
  ±2 pts; refine-off ablation must recover control.

## Numbering

Repo list ended at 65 (Cosmortis's); 66/67 verified free before writing.
65 is NOT duplicated — it is the task-side probe, 67 is the model-side
answer on the collision task, and the specs say so.

## Matrix-20 plan (in landscape-phase14.md §4)

Order 66 → 67, local CPU, seed 0, lr 2e-3, one at a time. Cost ~2–2.5 h
CPU total. 66's gate (~10 min) decides the composition line; 67's
matrix-19 control headline stands, re-run only if its residual-off smoke
control deviates >5 pts. Filler if time remains: WikiText-2 d=128 secondary
probe (still open from matrix 19). Pacing: ~70% now, target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.

## Open items / flags for the coordinator

- 65's headline may land mid-matrix-20: a ceiling confirmation corroborates
  67's bars; a refutation means re-thinking them before 67's headline runs
  (runner should not re-bar on the fly).
- arXiv helper timed out twice this session (socket read, not 429) — papers
  were read via browser instead; if the helper stays broken, note it for
  phase 15.
- 60's Result section still says "53a's 40.4% remains the run's best
  128-pair number" — stale since 61b landed 42.1%; worth a one-line
  correction in the final report, not a research item.
