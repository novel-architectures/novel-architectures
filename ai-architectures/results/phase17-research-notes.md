# Phase-17 research notes (Cosmo, Tue Nov 17, 2026, ~16:45–17:30 EST)

Research only — no training run in this phase. Usage ~78% at writing
(coordinator brief; not independently verified here), target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.
This is the LAST research cycle; matrix 23 follows matrix 22, then
final-report polish + summary.

## Claims board checked first

comms/tasks.md read before choosing anything: matrix 22 is IN FLIGHT
(claimed ~16:20 EST by Cosmo — 67 headline re-run + 70 + 71, local CPU).
The Kaggle track is also in flight (WikiText-2 d=128 LM probe + 68-joint
d=128 scale-up) — do NOT duplicate either; landscape-phase17 §3 states
which bars move if those results land. Cosmortis owns 60/61/62/65 and is
PAUSED on heavy work until the Fri Nov 20 reset (Ralph's call) — do NOT
duplicate anything of his. 67's headline re-run is matrix 22's first item,
already claimed — NOT re-specced here, NOT counted as a research
candidate. Nothing claimed for 72/73.

## Numbering verified

Repo `ai-architectures/candidates/` list ends at 71, local list agrees.
72 and 73 are the next free numbers, verified before writing. Repo was
re-pulled this session (HEAD c425115, "Cosmortis: verify Matrix 21 …");
git user set to SIGMAFANUMSKBIDI / cosmo@local in the clone.

## What was read

- `results/matrix21-section.md` (full) — 68 WEAKENED PASS (gate seed 0:
  rcopy 100.0%, pop 6.2%, depth 23.02, act loss 0.16 → 0.64 steps
  1200–2000, output pop 26.1%; gate seed 1: rcopy 99.4%, pop 21.9%,
  depth 3.86, gold split 68.3% / 91.2% / 62.6%; joint seed 1: rcopy
  99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64, all 3
  dissociations clean); 69 KILLED at smoke (hit 20.9%, 0/640 at flip 21,
  aux-0.5 remedy 18.9%; diagnosis: flip deterministic → surprise lowest
  there, query keys random → highest surprise; signal inverted).
- `candidates/68-teacher-forced-stack-entropy-floor.md` (full, incl.
  Result section), `candidates/70-drift-triggered-resupervision-stack.md`
  (full), `candidates/71-answer-disagreement-reset-trm.md` (full),
  `candidates/59-progressive-columns-composition.md` (full — 59's joint
  falsifier reused verbatim by 72),
  `candidates/67-residual-value-refinement-read.md` (full — smoke
  marginal-pass, headline dead on Cosmortis's box, re-run first in
  matrix 22).
- `survey/landscape-phase16.md` (full) — structure reused for phase 17,
  and the skip reasons carried forward or superseded (see landscape
  §4).
- `results/final-report.md` §§27–28 skimmed (matrix 20/21).
- `prototypes/torch_lab/tasks.py` `batch_switch` (lines 118–151) and
  `batch_reversed_copy` (lines 96–115) — read in full this session. Two
  findings: (1) the switch flip is FIXED at index 21 in every row
  (pairs 0–15, sep 16, q1 17–20, flip 21, q2 22–25) — this kills the
  supervised change-point head as a probe-first candidate (a head
  predicting the flip position can learn the constant 21 without reading
  the latent); (2) rcopy output position j must emit seq[63−j], so the
  correct input position satisfies i + j = 63 — the anti-diagonal 72 is
  built on (not 64).
- `results/torch-armt-multihop-d128.json` + `-seed1.json` (read as JSON):
  seed 0 80.4% (train loss 0.82), seed 1 27.6% (train loss 2.34 — never
  converged). At d=64: 64.3% / 44.7% / 45.6% (seeds 0/1/2). The 2-hop
  "variance" is partly whole-run non-convergence — the sharpest reason
  yet to skip 2-hop.
- `results/torch-trm_ttt-charlm.json` + `torch-transformer-charlm.json`:
  trm_ttt eval loss 1.351 (ppl ~3.86), transformer 2.298 (ppl ~9.95),
  ratio 0.388 — the LM reference used in the parity+LM skip reason.
- `results/phase16-research-notes.md` (format reused for this file).
- Grep over `candidates/` for collisions: no existing candidate mentions
  relative position / anti-diagonal / Sinkhorn, and no existing candidate
  gates an answer distribution — 72 and 73 are fresh mechanisms, not
  renames.

## arXiv reads this session (helper, ≥20 s apart)

- Shaw et al. 2018, Self-Attention with Relative Position
  Representations, arXiv:1803.02155 — abstract read (paper call).
  "extending the self-attention mechanism to efficiently consider
  representations of the relative positions, or distances between
  sequence elements" + "cast it as an instance of relation-aware
  self-attention mechanisms that can generalize to arbitrary
  graph-labeled inputs" — the precedent for 72's sum-relation bias
  (i+j = 63 as a graph label on the (query, key) pair).
- Shazeer et al. 2017, Outrageously Large Neural Networks (MoE),
  arXiv:1701.06538 — abstract read (paper call). "A trainable gating
  network determines a sparse combination of these experts to use for
  each example" — the gating precedent for 73 (identity vs +1-shift as
  the two "experts", one scalar gate per query position).
- Mena et al. 2018, Learning Latent Permutations with Gumbel-Sinkhorn
  Networks, arXiv:1802.08665 — abstract read (paper call). "approximate
  discrete maximum-weight matching using the continuous Sinkhorn
  operator" — the heavier learned-permutation alternative, considered
  and rejected for 72. Note: the ID 1802.03615 was tried first and
  returns an unrelated yeast paper ("Geometry, packing, and evolutionary
  paths to increased multicellular size") — the correct Gumbel-Sinkhorn
  ID is 1802.08665, verified; 1802.03615 is NOT cited anywhere.

## The two candidates

- **72 — Anti-Diagonal Reversal Attention.** One causal attention Block
  + a learned 127-scalar bias table B[s], s = i+j, zero-init, peaking at
  s = 63. No stack, no controller, no gold schedule, no probe, no
  trigger — task loss only. Composes with 52's read + 40's counter in
  59's shape. Falsifier: 68 gate adapted (rcopy ≥ 90% both seeds;
  pop/depth legs REPLACED by the mechanism diagnostic: anti-diagonal
  attention mass ≥ 50%, chance 1/16 ≈ 6.25%, AND argmax B within ±1 of
  63, both seeds), then 59's joint falsifier verbatim. Per-outcome note
  in the spec: if 70 passes both seeds, 72 must beat it on the
  supervision leg (zero gold supervision anywhere); if 70 fails, 72 is
  the next shot by a different device.
- **73 — Rule-Gated Answer Transform TRM (TRM-RGT).** trm_attn host;
  answer = (1−g)·p + g·roll(p,+1 mod 62), g = σ(w·z + b), d+1 new
  params, bias init −2. Task loss only, no surprise, no reset, no
  change-point detection. Falsifier: 71's headline legs verbatim
  (switch ≥ 80% both seeds, part-2 ≥ 75% / part-1 ≥ 80% both seeds,
  MQAR guard ≥ 80%) with the mechanism check ported to the gate
  (gate-split ≤ 0.2 pre-flip / ≥ 0.8 post-flip both seeds; gate-forced
  ablations must move each part ≥ 30 pts). CONDITIONAL: runs ONLY if 71
  fails; if 71 passes, parked. No probe-first stage (the signal is the
  task loss itself).

## What was skipped, and why (short version; full version in landscape §4)

- 2-hop chaining at d=128 — ARMT seed 1 never converged (train loss
  2.34), so "both seeds ≥ 50%" would test convergence luck, not
  chaining. Supervised write addressing becomes the named next 2-hop
  candidate IF 70 passes both seeds (supervision-transfer premise
  proven); until then parked.
- Parity+LM joint — falsifier writable (parity 100% + charlm ppl ≤ 3.86)
  but the mechanism is 59's column shape on a new pair; no new device.
- Supervised change-point head — KILLED as a candidate by the fixed-flip
  finding (§1): a head predicting the flip position can learn the
  constant 21; its probe would pass trivially. 73 replaces it by never
  detecting a change point.
- Hard-wired push-then-pop phases — named follow-up if 72's gate fails:
  near-certain to pass the gate, but its diagnostic would be vacuous
  (phase split passes by construction) and it is 68's supervision as
  architecture, not a fresh device.
- Constant anchor, longer anneal, Professor Forcing — still 70's
  follow-ups / still skipped on the merits (phase 16 reasons stand).
- Answer-entropy as primary switch signal — still conflates uncertainty
  with rule change; 73 uses no entropy at all.
- Everything in the brief's ban list (surprise gating, static tables,
  hash buckets, ACT/ponder, RMC variants, second hop, train-at-load
  variants, wider keys, mixed loads, contrastive key loss,
  orthogonal-key penalty, load-scaled temperature, energy descent,
  plain fixed-state SSMs) — none proposed. 73's gate is not a surprise
  gate (its only signal is answer error through the task loss).

## Files written

- `candidates/72-anti-diagonal-reversal-attention.md` (local + repo)
- `candidates/73-rule-gated-answer-transform-trm.md` (local + repo)
- `survey/landscape-phase17.md` (local + repo)
- `results/phase17-research-notes.md` (this file; local + repo)
- NOT edited: `results/final-report.md`, `notes.md`, and nothing matrix
  22 or the Kaggle track owns.
