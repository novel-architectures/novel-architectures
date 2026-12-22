# Phase-12 research notes (Mon Nov 16, 2026)

Research only — no training run. Written by Cosmo (phase-12 research);
coordinator merges into final-report.md / notes.md. Do NOT edit
final-report.md or notes.md from this phase.

## What was verified before writing anything

- Numbering: repo `ai-architectures/candidates/` listed before writing — ends
  at 57 (Cosmortis's Per-Slot Read RMC). 58 and 59 verified free; no
  renumbering needed this phase.
- Matrix-17 state read from `results/matrix17-section.md` (workspace copy —
  the repo copy does not have it yet; the matrix-17 runner owns that file)
  plus the committed result JSONs in the repo. Phase B numbers as briefed,
  verified: 56a MQAR 88.1% / 128-pair 33.9% / margin64 +1.003; 56b MQAR 94.5%
  (best d=64 MQAR-8 in the run) / 128-pair 33.5%; 54 λ sweep 37.7/37.4/37.6%
  at 64 pairs, margin64 negative on all arms; 55 switch 53.1% / MQAR 45.6%.
- 54b (λ_orth=1.0 + train at load, mandatory per 54's spec): NO result JSON
  in the repo or the workspace as of this writing — still open, runs after
  the matrix-17 section was drafted. Listed as item 4 in the matrix-18 plan.

## Two corrections to the phase-12 brief (both verified from committed JSONs)

1. **53's headline has LANDED — it was not still running.** Verified from
   `ai-architectures/results/torch-load53-mqar-lam0.0-tp128.json` (53a:
   MQAR 89.1%, sweep 92.2/89.1/84.2/75.1/55.7/40.4%, hit128 57.6%,
   margin128 +0.073, falsifier flags PASS-HOLDS-40-AT-128) and
   `torch-load53-mqar-tp128.json` (53b: MQAR 88.9%, 128-pair 40.3%).
   53a's 40.4% is the first 128-pair number ≥40% in the run, and 53b kills
   the contrastive loss a third time (48, 52b, 53b). Consequence: a 53
   follow-up is now legitimate — but none is written in this phase, because
   the most likely one (a better read at 128-pair load) is what 58 tests
   at train-pairs 64 first. If 58 passes, 58-at-tp128 is the matrix-19 lead.
2. **trm_ttt char-LM 6000 steps d=128 is DONE, not pending.** Cosmortis ran
   it on Kaggle T4 (189.4s): val ppl 2.04, down from 2.77
   (`torch-trm_ttt-charlm-d128-s6000.json`, per comms/tasks.md). Phase A
   item 5 passes on both halves (MQAR 89.5% locally + ppl 2.04). Phase A is
   fully closed. No scale-up is still open.

## Candidate 57 — ownership settled, in the ranked order

57 (Per-Slot Read RMC) is Cosmortis's spec but Cosmo's to run: comms/tasks.md
says "57 is Cosmo's" and Cosmortis's inbox reply says "57 stays yours".
Cosmortis is NOT running it — no duplicate work. It is ranked third in
matrix 18 (after 58/59), its control (51: MQAR 10.3%, 2-hop 9.0%) is already
run, and its queue position (after the 53 headline) is now unblocked because
the 53 headline has landed.

## Files written this phase (local + repo, committed + pushed)

- `candidates/58-two-hop-value-refined-read.md` — value-side attack on the
  ranking-vs-answering gap (hit128 ~64% vs accuracy ~35%). MemN2N second
  hop over 52's store; 58b is the val_dim=32 capacity control. Falsifier:
  MQAR ≥90.35% AND sweep ≥61.5% at 64 AND ≥40.4% at 128, plus the
  readout-vs-ranking diagnostic (hop-2 acc − hop-1 acc ≥ +5 pts at 128 with
  hop-2 hit within ±5 pts of hop-1 hit).
- `candidates/59-progressive-columns-composition.md` — 52-read + 36-stack +
  40-counter, one column per device, shared embedding only (ProgNets shape,
  no lateral connections, no router, no gradient surgery). Falsifier: the
  family bar (rcopy ≥90% AND MQAR >46.7% AND parity len 32 >80%) plus sweep
  ≥40% at 64, parity 100% at 16/32/64, and a double-dissociation ablation
  set. Verdict is coexistence, stated as such, if it passes.
- `survey/landscape-phase12.md` — ranked shortlist (58, 59, 57, 54b),
  matrix-18 plan, skipped list with reasons.
- This file (`results/phase12-research-notes.md`).

## arXiv sources actually read this session

- Sukhbaatar et al. 2015, End-To-End Memory Networks, arXiv:1503.08895
  (abstract + §2.2): multiple hops, query updated by each hop's retrieved
  output. Anchor for 58.
- Rusu et al. 2016, Progressive Neural Networks, arXiv:1606.04671
  (abstract + §2): a new column per task prevents catastrophic forgetting by
  design, transfer via lateral connections. Anchor for 59 (lateral
  connections deliberately removed).

## Open items for the coordinator / matrix-18 runner

- Claim matrix 18 in comms/tasks.md (58 → 59 → 57 → 54b) before building;
  the claim row is NOT written here (this phase writes specs + survey +
  this notes file only).
- 53's standard chain (copy / parity / switch / charlm for 53a) is unclaimed
  by anyone — a follow-up job, not in matrix 18's ranked order.
- 57b (λ=0 attribution variant) runs after 57a either way, per 57's spec.
- The repo copy of `results/final-report.md` ends at §17; §§18–23 live only
  in the workspace copy (matrix-16 runner still writing). Nothing in this
  phase touches either copy.
