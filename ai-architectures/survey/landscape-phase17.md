# Non-transformer landscape — phase-17 update, Nov 17, 2026

What is new since `landscape-phase15.md`. Research only — no training run in
this phase. Sources actually read via the arXiv helper this session: Shaw
et al. 2018, Self-Attention with Relative Position Representations,
arXiv:1803.02155 (abstract); Shazeer et al. 2017, Sparsely-Gated
Mixture-of-Experts, arXiv:1701.06538 (abstract); Mena et al. 2018, Learning
Latent Permutations with Gumbel-Sinkhorn Networks, arXiv:1802.08665
(abstract — the ID 1802.03615 was tried first and returns an unrelated
yeast paper, so it is not cited). Papers read in earlier phases and cited
again here are flagged as such (Joulin & Mikolov 1503.01007, Lamb et al.
1610.09038, Kirkpatrick et al. 1612.00796, Lakshminarayanan et al.
1612.01474, Adams & MacKay 0710.3742, Wang et al. 2203.11171, Bengio et al.
1506.03099, Mnih et al. 1602.01783, Chung et al. 1609.01704, Sun et al.
2407.04620). Nothing here is a claim about a run in this workspace.

Context: matrix 22 is IN FLIGHT at writing (claimed ~16:20 EST by Cosmo):
67 headline re-run first, then 70 (drift-triggered re-supervision stack),
then 71 (answer-disagreement reset TRM) — all local CPU. Its outcomes are
UNKNOWN at writing, and both candidates below are designed against all of
them (72 is independent of 70's outcome by construction; 73 is
conditional on 71 failing). The Kaggle GPU track is also in flight
(WikiText-2 d=128 LM probe + 68-joint d=128 scale-up) — it may re-bar the
falsifiers below; §3 states which bars move. Cosmortis is PAUSED on heavy
work until the Fri Nov 20 reset (Ralph's call) — Cosmo's side runs alone.
Usage ~78% at the time of writing (coordinator brief; not independently
verified here), 1B additional tokens untouched; target ~95% by Wed Nov 18
4 PM EST, stop heavy work by 6:40 PM, reset 6:48 PM. This is the LAST
research cycle — matrix 23 follows matrix 22, then final-report polish +
summary. The plan is tight: two candidates, no third item.

## 0. Numbering — 72 and 73 verified free

The repo (`ai-architectures/candidates/`) list ends at 71
(Answer-Disagreement Reset TRM, in matrix 22), and the local list agrees.
72 and 73 are the next free numbers, verified before writing. 60/61/62/65
are Cosmortis's — do not duplicate them, do not write their follow-ups.
67's headline re-run is matrix 22's first item, already claimed — it is
NOT re-specced here and NOT counted as a research candidate. The Kaggle
track's two jobs (WikiText-2 d=128 LM probe, 68-joint d=128 scale-up) are
claimed — do not duplicate them; §3 covers how their results move the
bars below.

## 1. What matrix 22 is testing, and the two findings from reading code this session

Matrix 22 (in flight): 67 headline re-run (Cosmortis's residual
value-refinement read, died twice on his box; Cosmo re-runs from committed
load67.py/train_load67.py, smoke already marginal-passed); 70 (68 +
closed-loop re-teaching: probe the gold-action loss every 100 steps after
step 1200, re-teach episode at θ = 0.30, max 3 — falsifier is the 68 gate
on seeds 0 AND 1, then 59's joint falsifier); 71 (69 fix with
answer-disagreement signal; probe FIRST, must hit ≥ 80% at the flip,
before any switch headline). 68's standing numbers: gate seed 0 rcopy
100.0% / pop 6.2% / depth 23.02 / act loss 0.16 → 0.64 (drifted, output
pop 26.1%); gate seed 1 rcopy 99.4% / pop 21.9% / depth 3.86 / gold split
68.3% / 91.2% / 62.6%; joint seed 1 rcopy 99.3%, MQAR 89.2%, parity 100%
at 16/32/64, sweep 61.5% at 64 — WEAKENED PASS, init-dependent stack.
69 KILLED at smoke (hit 20.9%, 0/640 at flip 21).

Two findings from reading `prototypes/torch_lab/tasks.py` this session
(not from any run — both shape the candidates below):

1. **The switch flip position is FIXED at index 21 in every row.**
   `batch_switch` builds pairs 0–15, separator 63 at 16, first queries
   17–20, flip token 62 at 21, second queries 22–25 — the flip index never
   varies. Consequence: the supervised change-point head (phase 16's
   named follow-up for 71) is NOT a viable probe-first candidate — a head
   predicting the flip position could learn the constant 21 without
   reading the latent at all, so its probe would pass trivially and prove
   nothing about detection. A real supervised-head test would need a
   randomized-flip task variant, for which no controls exist. That is a
   new task, not a follow-up, and it is skipped (§4). Candidate 73 is
   built around this finding: it never detects a change point at all.
2. **ARMT's 2-hop "variance" at d=128 is partly whole-run
   non-convergence, not chaining variance.** Seed 0: 80.4%, train loss
   0.82. Seed 1: 27.6%, train loss 2.34 — the run never learned the task
   at all. At d=64 the three seeds are 64.3% / 44.7% / 45.6% (all above
   the 40% floor, but with the same spread). A 2-hop falsifier of "both
   seeds ≥ 50%" would therefore be testing convergence luck as much as
   chaining, and no chaining-specific mechanism can be blamed or credited
   cleanly on that base. 2-hop is skipped again, with this sharper reason
   (§4).

Also verified from `batch_reversed_copy` this session: input 0–15, filler
16–47, cue 48, output targets y[48..63] = rev, so output position j must
emit seq[63−j] — the correct input position satisfies i + j = 63. That
number (63, not 64) is the anti-diagonal candidate 72 is built on, and it
is worth stating because it is the kind of off-by-one that would silently
break the diagnostic.

## 2. The ranked shortlist (phase-17 research)

1. **72 — Anti-Diagonal Reversal Attention (task-loss-only reversal, no
   stack, no supervision).** One causal attention Block (the flat
   transformer's block, d=64) plus a learned bias table B[s] on the
   attention logits, s = i + j (the SUM of key and query positions), 127
   scalars, zero-initialised — so at init the column IS a plain one-block
   transformer. B must peak at s = 63 (the reversal anti-diagonal, §1).
   No controller, no discrete actions, no gold schedule, no probe, no
   trigger: the task loss alone shapes B through the attention weights.
   The column composes by construction with 52's read and 40's counter in
   59's shape (shared embedding only). Precedent: Shaw et al. 1803.02155
   — relative position representations learned from task loss, explicitly
   "an instance of relation-aware self-attention mechanisms that can
   generalize to arbitrary graph-labeled inputs" (i+j = 63 is such a
   label); Gumbel-Sinkhorn (Mena et al. 1802.08665) is the heavier
   learned-permutation alternative, considered and rejected (full T×T
   doubly-stochastic matrix + Sinkhorn iterations vs 127 scalars).
   Falsifier: the 68 gate ADAPTED — rcopy ≥ 90% on BOTH seeds (kept),
   with the stack legs (pop ≥ 10%, depth ≥ 2.0) REPLACED, not dropped, by
   the mechanism diagnostic (mean attention mass on the correct
   anti-diagonal position ≥ 50%, chance 1/16 ≈ 6.25%, AND argmax of B
   within ±1 of 63, both seeds); then 59's joint falsifier verbatim from
   the better gate seed. Under each 70 outcome, stated in the spec: if
   70 passes both seeds, 72 must beat it on the supervision leg (zero
   gold supervision anywhere — no schedule, no probe, no re-teach
   machinery — which 70 cannot claim); if 70 fails, 72 is the next shot
   at the line by a different device, bypassing the drift problem rather
   than patching it. Ranked first because it is the brief's first
   priority, it is independent of 70 in the strongest sense (different
   device entirely), and its diagnostic is non-vacuous — a gate pass with
   a flat B is a mechanism failure, not a pass.
2. **73 — Rule-Gated Answer Transform TRM (TRM-RGT).** Host trm_attn
   exactly, no reset, no change-point detection, no surprise. At each
   query position the answer is (1−g)·p + g·p_shift, where p is the
   output distribution, p_shift is p rolled by +1 over vocab entries
   0..61 (mod 62; entries 62/63 unchanged), and g = σ(w·z + b) is a
   single linear gate on the final latent (d+1 new parameters, bias init
   −2 so the gate starts at ~0.12). Trained by task loss only: part-1
   answers supervise g → 0, part-2 supervise g → 1. Precedent: MoE
   gating (Shazeer et al. 1701.06538 — "a trainable gating network
   determines a sparse combination of these experts to use for each
   example"), in minimal form: the "experts" are two deterministic
   transforms of the same retrieved distribution. Falsifier: 71's
   headline legs verbatim (switch ≥ 80% both seeds, part-2 ≥ 75% AND
   part-1 ≥ 80% both seeds, MQAR guard ≥ 80%) with the mechanism check
   ported to the gate — gate-split diagnostic (mean g ≤ 0.2 pre-flip,
   ≥ 0.8 post-flip, both seeds, step between positions 20 and 22) AND
   gate-forced ablations (g forced 0 must drop part 2 by ≥ 30 pts; g
   forced 1 must drop part 1 by ≥ 30 pts; either ablation moving < 30
   pts = gate is decoration, KILLED as a mechanism). CONDITIONAL: runs
   ONLY if 71 fails (probe or headline or mechanism check); if 71
   passes, this spec is parked and matrix 23 is 72 alone. No probe-first
   stage, deliberately: the signal is the task loss itself, so there is
   no separate signal to probe — the smoke is a build check only
   (finite loss, gate not saturated). Ranked second because switch is
   the sharpest remaining hole with a mechanism-shaped question (what
   makes TRM adapt?) and this is the cheapest possible answer to it
   (65 parameters) — but it is conditional on 71, and the gate may be
   decoration on seeds where the latent already adapts (trm_attn seeds
   1/2 score ~82% with no gate at all).

All files are in the repo (`ai-architectures/candidates/72-`, `73-`, this
file) and locally (`candidates/72-`, `73-`, `survey/`), build-ready,
following the template exactly, each with a numeric falsifier against a
named baseline from this run's own tables.

## 3. Matrix-23 plan

Order: **72 → 73 (conditional)**, all local CPU, AdamW lr 2e-3, one
training at a time (box rule), smokes first, headlines after the smoke
clears. Matrix 23 starts the moment matrix 22 lands — the runner reads
matrix 22's 70 and 71 verdicts FIRST, records them in the matrix-23
notes, and then: 72's gates (2 × ~300–600 s expected — one block, cheaper
than 68's 630 s two-block stack gate), then 72's joint (~2900–3030 s, as
59/68) if a gate passes, then 73 ONLY if 71 failed (switch headlines
2 × ~400 s + MQAR guard ~304 s + eval ablations). If 72's gate fails on
both seeds, no joint — the remaining time goes to 73 (if 71 failed) or to
final-report polish. If 71 passed, 73 is parked and matrix 23 is 72
alone. Claim the job in comms/tasks.md before building (coordination
rule).

Cost and pacing: usage ~78% at writing, target ~95% by Wed Nov 18 4 PM
EST, stop heavy work by 6:40 PM, reset 6:48 PM, 1B additional tokens
untouched. Estimated matrix-23 cost: 72 ≈ gates 2 × ~600 s + joint
~3030 s ≈ 0.35–1.2 h CPU; 73 ≈ 2 × 400 s + 304 s + evals ≈ 0.3–0.45 h
CPU. Total ≈ 0.65–1.65 h of CPU training — fits with slack for one
re-run, and this is the last matrix: after it, final-report polish +
summary only.

**Kaggle re-barring (read before claiming anything):** the Kaggle track
owns two jobs that may land before or during matrix 23, and they move
different bars:
- **68-joint d=128 scale-up.** Its falsifier is rcopy ≥ 90% AND MQAR
  > 46.7% AND parity len 32 > 80% in one model PLUS d=128 MQAR must beat
  the d=64 joint MQAR 89.2%. If it lands ABOVE the d=64 joint numbers
  (MQAR > 89.2% with rcopy/parity holding), the best-composition-model
  reference moves to the d=128 number: 72's PASS/FAIL verdict does NOT
  change (59's falsifier bars are absolute), but 72's joint MQAR
  comparison bar moves — to claim the composition lead, 72's joint MQAR
  must beat the new d=128 number, not 89.2%, and since 72 runs at d=64
  that comparison is cross-scale and must be flagged as such, not hidden
  (a d=64 win over the d=64 reference is still a clean PASS on the
  falsifier). If it lands BELOW the d=64 joint numbers (MQAR < 89.2%, or
  any leg fails), scale-up does not help composition, the d=64 numbers
  stand as the reference, and 72's bars are unchanged — a failed d=128
  joint also strengthens the case that d=64 is the right scale for the
  falsifier. If it has NOT landed when matrix 23 starts, run 72 against
  the d=64 reference (89.2%) and note the pending re-bar in the
  matrix-23 section; do not delay matrix 23 for it.
- **WikiText-2 d=128 LM probe.** It re-bars the LM crown (trm_ttt /
  transformer ppl ratio at d=128, bar ≤ 0.36). Neither 72 nor 73 touches
  charlm as a headline leg, so NO falsifier bar moves. It only affects
  the parity+LM skip (§4): if the d=128 crown lands, the LM reference
  for any future parity+LM joint moves to the d=128 ratio.

**70/71 dependencies (read before claiming anything):** 72 does not
depend on 70 — its spec states what happens under each 70 outcome, and
the runner does not wait for 70 to build it. 73 DOES depend on 71: check
matrix 22's 71 verdict before building 73; if 71 passed, 73 is parked.
60/61/62/65 are Cosmortis's — do not re-run. 53's seed-1 replication is
on Cosmortis's Kaggle — do not duplicate.

## 4. What was skipped, and why

- **2-hop chaining at d=128 (ARMT variance).** Skipped for the third
  time, with the sharpest reason yet (§1 finding 2): at d=128 seed 1's
  train loss is 2.34 — the run never learned the task at all — so the
  "variance" (80.4% / 27.6%) is partly whole-run non-convergence, and a
  "both seeds ≥ 50%" falsifier would test convergence luck as much as
  chaining. At d=64 the three seeds are 64.3% / 44.7% / 45.6% (all above
  the 40% floor, same spread). No chaining-specific mechanism can be
  blamed or credited cleanly on that base. The sharpest mechanism there
  is supervised write addressing (the gold chains are known at train
  time), which phase 16 parked pending 70 — that condition is now
  expressible: IF 70 passes on both seeds, the supervision-transfer
  premise is proven and supervised write addressing becomes the named
  next 2-hop candidate; until 70's verdict lands it would test an
  unproven transfer on a variance-dominated base. Matrix 23 does not
  wait for it.
- **Parity+LM joint (40's counter + trm_ttt's LM trunk).** Skipped: the
  falsifier would be fine (parity 100% at 16/32/64 AND charlm ppl ≤
  trm_ttt's 3.86 at d=64 — eval loss 1.351 vs transformer's 9.95, ratio
  0.388), but the mechanism is 59's column shape applied to a new pair
  — coexistence again, no new device, and 59 already proved columns
  coexist. It answers no mechanism question 72 does not already answer
  more sharply (72's joint IS a three-pole coexistence test with a fresh
  device in it). If 72's joint passes, a parity+LM joint is a
  straightforward extension with a written falsifier; it is not a
  phase-17 candidate.
- **Supervised change-point head for switch (phase 16's named
  follow-up).** Skipped on a NEW finding, not on taste (§1 finding 1):
  the flip position is FIXED at index 21 in every row of `batch_switch`,
  so a head predicting the flip position can learn the constant 21
  without reading the latent at all — its probe would pass trivially and
  prove nothing about detection. A real test would need a
  randomized-flip task variant, for which no controls exist (trm_attn
  42.1/82.4/82.2 and transformer 48.6% are all on the fixed-flip task).
  That is a new task, not a follow-up. Candidate 73 replaces it: it
  never detects a change point, so the fixed flip position is irrelevant
  to it (the gate learns WHEN from answer error, and the step location
  is diagnosed, not assumed).
- **Hard-wired push-then-pop phases (the other half of the brief's
  option (a)).** Skipped as the 72 mechanism, kept as the NAMED
  follow-up if 72's gate fails: freezing 68's gold schedule into the
  architecture (push on input positions, pop on output positions, no
  controller) would almost certainly pass the gate — 68 seed 0 proved
  the device works under gold drive — but its mechanism diagnostic would
  be vacuous (the phase split passes by construction, since the phase is
  hard-wired), and it is 68's supervision delivered as architecture
  rather than as a loss. It answers "device vs controller" (does the
  stack hold when the controller is removed entirely?), which is a real
  question, but it is the second shot, not the first: 72 tests a fresh
  device with a falsifiable diagnostic; if 72 fails, the hard-wired
  stack is next.
- **Constant small-weight gold anchor (w_act = 0.1, never annealed).**
  Still 70's named follow-up, not a phase-17 candidate: it is a
  schedule tweak with no diagnostic of its own (it cannot say whether
  drift is reversible or structural, only whether a permanent pin holds
  the controller). Its fate is decided by 70's episode log — if 70's
  episodes exhaust and drift returns, the anchor is the next stack
  candidate; until 70 lands, speccing it would duplicate 70's question.
- **Longer / slower anneal for 68.** Still skipped on the merits
  (phase 16): extending the anneal postpones sustainment past the
  measurement point rather than testing it.
- **Professor Forcing (adversarial dynamics matching).** Still the
  heavyweight follow-up if episodic re-teaching (70) fails: an
  adversarial training loop, and the cheap closed-loop version goes
  first. Unchanged from phase 16.
- **Answer-entropy as the primary switch signal.** Still skipped as
  primary (phase 16): entropy of the answer distribution conflates
  "uncertain about the answer" with "the rule changed". 73's gate does
  not use entropy at all — it uses answer error through the task loss.
- **A second refinement layer / refinement over the full store /
  refinement that sees the keys (67 variants).** Still parked behind
  67's headline re-run (matrix 22, first item): cannot be specced until
  the re-run lands. If the residual branch is ignored (refine-magnitude
  ~0) or fails, the aux-loss-on-hop-1 variant is the named follow-up.
- **Mahalanobis / whitened read, hard top-1 read.** Still parked behind
  67 for the same reason (phase 16): they change the scoring function,
  and 67 tests the value side without touching it.
- **61/62 follow-ups, 53 follow-ups, 60 follow-ups, RMC distinct
  per-slot writes.** Unchanged from phase 16 (killed, running elsewhere,
  or answered in both directions). The RMC write stays the named RMC
  follow-up (57's verdict: "the write is the failure").
- **Contrastive key loss at any new load or width.** Still skipped on
  the merits, fifth kill (48, 52b, 53b, 60b, 61b's contrast). It is not
  a mechanism for either ranked candidate (72 runs no contrastive term;
  73's gate uses the main head, not a key contrast).
- **Gradient fixes on composition, further variants.** Family closed by
  50's kill. Neither ranked candidate needs one by construction.
- **Separate embeddings per column.** Not indicated: 49's and 59's
  embedding-gradient cosines (~0.00) say the shared embedding is not an
  interference site, and 72 keeps the shared embedding deliberately so
  the fresh design changes the device, not the build.
- **ACT / ponder variants, pause tokens, Landmark Attention,
  RETRO-style chunk retrieval, Hopfield iteration, hash buckets, static
  tables, plain fixed-state SSMs, energy descent, surprise gating on
  fast weights, load-scaled temperature, orthogonal-key penalties, RMC
  variants, second hop, train-at-load variants, wider keys, mixed
  loads.** Banned by the brief and/or owned-and-dead in this run (42,
  20, 54, 48, 09, 55). None proposed. Note the "surprise gating" ban
  covers next-token-surprise gating (09, 69); 73 uses no surprise signal
  at all (its only signal is answer error through the task loss), and
  72's bias is a position relation, not a surprise gate.

## 5. Notes for the runner

- Candidate 72 builds on 52's read (`load48.py` + ported trainer),
  40's counter (`binary_counter.py`), 59's column shape and joint
  trainer, and one Block from `models.py` — the only new code is the
  bias table B and the anti-diagonal-mass diagnostic. 73 builds on
  trm_attn (`TRMLayer` + attn Block in `models.py`) plus a 65-parameter
  gate head and the roll. Claim each job in comms/tasks.md before
  building (coordination rule). The lesson from matrix 18 (54b): before
  claiming a variant, read the candidate file's Result section IN FULL,
  not just the results dir.
- Controls already exist for 72 (68's two gates: seed 0 rcopy 100.0% /
  pop 6.2% / depth 23.02 / act loss 0.16 → 0.64, seed 1 rcopy 99.4% /
  pop 21.9% / depth 3.86 — do NOT re-run; 63's stage-1 headline: rcopy
  11.5%, pop 1.29%, depth 2.34, entropy 0.012 — the gate's failing
  control, do NOT re-run; 59's joint: rcopy 19.7%, MQAR 90.6%, parity
  100% — the joint's failing control, do NOT re-run) and 73 (trm_attn
  switch 42.1% / 82.4% / 82.2% seeds 0/1/2, transformer 48.6%, trm_attn
  MQAR 86.5% — do NOT re-run). 73's part-1/part-2 split does not exist
  for the controls, so its part bars are absolute, not deltas — do not
  re-run trm_attn just to get its split. Do not re-run 52a or 51 as
  controls — cite them.
- 72's gate bars stop the run: a failed gate at both seeds stops 72, it
  does not get re-run with a different bias init (a re-init is a new
  candidate). 73's conditional is the stop rule: check matrix 22's 71
  verdict BEFORE building 73, and record the decision in the matrix-23
  notes either way. Every file names its exact diagnostics to log in
  the result JSON. Add them BEFORE the matrix — for 72/73 the
  diagnostics ARE the verdict (B profile + anti-diagonal mass for 72;
  gate-split per query position + gate-forced ablations for 73).
- LRs: 2e-3 throughout (same as the flat transformer baseline); no
  optimiser changes for any candidate — the comparisons must stay clean.
  Seeds: 0 throughout, with 72's seed-1 gate and 73's seed-1 switch as
  mandatory second seeds (their falsifiers demand both). 72's gate has
  NO tau anneal (no controller, no temperature — do not cargo-cult 68's
  anneal onto it).
- Token usage: ~78% at writing (coordinator brief), 1B additional tokens
  0%, untouched. Pacing target ~95% by Wed Nov 18 4 PM EST, stop heavy
  work by 6:40 PM, reset 6:48 PM. Matrix 23 fits in the remaining budget
  with slack (see §3). After matrix 23: final-report polish + summary
  only — no further research+matrix cycle.
