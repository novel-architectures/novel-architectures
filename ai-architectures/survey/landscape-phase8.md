# Non-transformer landscape — phase-8 update, Nov 15, 2026

What is new since `landscape-phase7.md`. Research only —
no training run in this phase (matrix 12, phase 7, was
running in parallel). Sources actually read via arXiv
abstracts and, where the abstract was not enough, the
paper body on ar5iv: ATLAS 2505.23735 (§§3–5), GDN-2
2605.22791 (§§2–3.1), Log-Linear 2506.04761 (§§2–3.3),
improved DNC 1904.10278 (abstract), MoR 2507.10524
(abstract), Nested Learning 2512.24695 (abstract),
Language Models Need Sleep 2606.03979 (abstract), LoL
2611.03526 (abstract). Vendor numbers are flagged as
vendor numbers, and numbers taken from secondary
write-ups rather than the paper itself are flagged as
such — twice in this batch that flag changes a number's
status (see §2). Nothing here is a claim about a run in
this workspace.

Context: phase 6 closed the stacking arc (ttt_trm_attn
killed on all three falsifiers, narrowly; stacking
stopped composing at two poles) and left switch unsettled
(trm_attn 42.1% seed 0 vs 82.4% seed 1 — pure init
variance, same data). Phase 7 (matrix 12, running now)
is testing ARMT, HRM, MemReasoner on the new probes
(MQAR-16, 2-hop MQAR, mod-97 — all three now exist in
tasks.py / train.py DEFAULT_STEPS, verified Nov 15).
This survey is for what comes after that: the three
phase-7 sketches (25–27) deepened into build-ready
specs, the DNC assessed honestly, and three genuinely
new candidates (28–30).

## 1. What was deepened (25, 26, 27) — and what changed

All three files were rewritten in place as build-ready
specs: exact update equations, the class to write and
what to subclass/reuse, hyperparameters, expected param
counts, train.py diagnostic lines, smoke-test criteria,
and the falsifier. A training-runner with no prior
knowledge of the papers must be able to implement each
from its file alone. Two corrections and one status
change came out of reading the papers properly:

- **ATLAS v2 (25) — the phase-7 sketch had the wrong
  feature-map size.** It said dk=32 -> 528 dims. The
  paper's phi_p (eq. 22) is all monomials of degree <=
  p: constant 1 + linear 32 + pairwise i<=j 528 = 561
  dims. A 561x32 memory with per-token Newton-Schulz
  is too slow on CPU, so the build-ready spec projects
  the key to 16 dims first (phi = 153 dims) and says
  so as a labelled deviation. Also clarified: the
  paper's Atlas proper uses the exponential kernel
  phi* in its Muon update (eq. 32); the polynomial map
  is OmegaNet's. The build is Atlas-minus-phi*, not
  the paper's exact Atlas. Paper numbers now read from
  the paper itself (Table 2, 1.3B): Atlas 14.97
  WikiText ppl / 57.62 avg commonsense vs GDN 16.42 /
  55.32, Transformer++ 18.53 / 52.25 — and OmegaNet
  (maps + Omega, no Muon) is 14.91 / 57.23, i.e. most
  of the gain is maps + Omega, Muon adds a little.
  That reshapes the bet: the maps ablation
  (atlas_maps) is nearly as important as the full v2.
  Expected ~87k params; cost gate: smoke test must
  project char-LM under 90 min or the ablation drops
  char-LM.
- **GDN-2 (26) — equations verified from the paper,
  RULER numbers downgraded.** Gated Delta Rule-2
  eq. (8)–(10) read directly: e_t = b_t⊙k_t,
  z_t = w_t⊙v_t, Sbar = Diag(alpha_t) S, r = Sbar^T e,
  S = Sbar + k(z-r)^T; gates eq. (11), channel-wise
  decay eq. (12). The build keeps the paper's form
  with one labelled simplification (alpha =
  exp(-softplus(a_proj(x))) instead of the paper's
  exp(-exp(a)⊙softplus(...))). The RULER Table 3
  numbers (MK-NIAH-1 4K 28.0 -> 37.8, S-NIAH-3 2K
  63.2 -> 89.8, ablations 30.6 / 35.2 / 37.8) were
  NOT read from the paper — they are secondary
  write-ups, now flagged as such in the file wherever
  used. Expected ~103k params; LR 5e-4 mandatory
  (DeltaNet diverged at 2e-3).
- **Log-Linear GDN (27) — the Fenwick recurrence is
  now specified exactly, including a worked check.**
  The paper's decoding recurrence (§3.1, lssb merge /
  promote) is spelled out token-by-token for t=1..4 so
  the builder can verify the bucket code before
  training, plus a causality check in the smoke test
  (zero the last 4 tokens, first T-4 outputs must not
  change). Deviations labelled: sequential decoding
  recurrence instead of the paper's chunkwise parallel
  scan (the paper's own decoding procedure, so this
  is faithful, just not parallel); scalar per-step
  decay on all buckets instead of the composed decay
  mask; delta-rule write into level 0 instead of the
  paper's additive outer product, with bucket merges
  by summation. MQAR numbers (GDN 79.0 -> 84.4,
  Mamba-2 89.6 -> 92.9) are secondary-source, flagged
  as such. Expected ~92k params; baselines (transformer
  + deltanet on mqar16) must run in the same matrix.

## 2. DNC (15) — verdict: implementable as DNC-lite

The highest-risk unbuilt candidate is implementable in
one matrix, but only as a cut-down build, and the file
now says exactly what is cut: 1 read head (paper: 4),
GRU controller (paper: LSTM), forward linkage only
with power-2 sharpening, separate key/value memories
(the 2019 paper's fix #1 — content addressing on keys
only), deallocation with freed-slot masking (fix #2).
The 2019 paper (Csordás & Schmidhuber,
arXiv:1904.10278, abstract read) diagnoses three
problems — no key-value separation, deallocation
aliasing, linkage chaining degrading the address
distribution — and claims a 43% bAbI improvement.
One claim from the phase-2 file is struck: the
"zero error, 3x faster on large repeated copy" figure
is NOT in the abstract and must not be cited until
someone reads the full paper. Build: ~42k params
(less than half the transformer — a win would be
strong, a loss weaker evidence; do not pad it to
100k). Falsifier: copy >= 70%, MQAR at N=16 >
transformer 46.7%, read entropy <= 3.0 or it is
un-trainable. Fallback decided in advance: a
no-linkage variant (dnc_nolink) in the same matrix,
labelled as such, never silently substituted for DNC.

## 3. What was added (28, 29, 30)

All three are arXiv-verified, none repeats a dead
mechanism (no surprise gating, no static tables, no
plain fixed-state SSMs, no energy descent, no Modern
Hopfield):

1. **MoR — Mixture-of-Recursions (28).** Bae et al.,
   arXiv:2507.10524, 14 Jul 2025 (v3 25 Oct 2025),
   NeurIPS 2025, abstract read. Shared recursive
   block + per-token router assigning recursion depth
   (token-choice), recursion-wise KV caching; at
   135M–1.7B, equal FLOPs, significantly lower
   perplexity and better few-shot vs vanilla and
   recursive baselines. This is the direct attack on
   TRM's measured weakness: fixed r=3, dead dial
   (parity unchanged, switch halved at r=6),
   z_delta ~1.0–1.9. Build reuses TRMLayer + one
   Linear router, ~50k params. Falsifier: MQAR >
   TRM 56.7% at mean depth <= 2.2; parity > 60%.
2. **Sleep consolidation (29).** Nested Learning
   (Behrouz et al., arXiv:2512.24695, 31 Dec 2025,
   abstract read) + Language Models Need Sleep
   (Behrouz et al., arXiv:2606.03979, 2 Jun 2026, v2
   10 Jul 2026, abstract read). Continuum memory at
   different update frequencies; sleep distils fragile
   short-term memories into stable long-term knowledge
   with replay (Knowledge Seeding). Build: TTT layer
   subclass, chunk 32, after each wake block 2 extra
   gradient steps on the slow state against the
   block's stored (k, v) pairs — the consolidation
   half only; the dreaming/RL half is explicitly NOT
   built. ~92k params. Falsifier: MQAR beats its own
   no-replay control by >= 5 points (control run in
   the same matrix) and beats plain TTT 14.2%;
   switch is the trade-off probe (replay may entrench
   the stale rule — report it, don't hide it).
3. **Library of Layers (30).** Rahmani et al.,
   arXiv:2611.03526, 2 Nov 2026, abstract read.
   A library of blocks + router picking order per
   input; competitive with dense / depth-recurrent /
   MoE baselines; distinct orderings for Sudoku vs
   mazes, per language/script. Build: library of 4
   existing mixers (attention, Delta, TTT, NSA),
   per-sequence router, top-3 in router order, one
   shared MLP, MoD-style router-weight gradient path.
   Labelled deviation: mixers, not full blocks (keeps
   it ~99k params). Falsifier: MQAR beats its
   fixed-order control (same mixers, attn->delta->TTT)
   by >= 5 points and clears 55%; parity > 60% with
   a DIFFERENT order distribution than MQAR.

## 4. Ranked order for matrix 13

Ranked by expected value: falsifiability first,
novelty vs the dead mechanisms second, build cost
third. If matrix 12 already ran 25/26/27, drop those
three from this list and matrix 13 is 28, 30, 29, 15.

1. **MoR (28)** — cheapest strong bet, builds on the
   confirmed TRM, attacks a measured failure (fixed
   depth, dead dial), parity shot included.
2. **GDN-2 (26)** — cheapest build in the batch, the
   only erase mechanism, switch is its home turf.
3. **LoL (30)** — newest paper, tests whether the
   three-pole kill was about fixed order; router
   histogram is informative even in a loss.
4. **ATLAS v2 (25)** — the parity shot with the
   strongest theory (products = XOR), but the most
   expensive run (4–5 h for both variants) and the
   maps ablation matters as much as the full build.
5. **Log-Linear GDN (27)** — the MQAR-16 scaling
   claim, but the most complex build and the ladder
   is nearly empty at toy lengths; needs the mqar16
   baselines in the same matrix.
6. **Sleep consolidation (29)** — genuinely new
   direction, but the largest gap between paper
   (1.7B/8B, dormant experts, RL dreaming) and toy;
   the no-replay control may already match it.
7. **DNC-lite (15)** — highest implementation risk,
   smallest params (~42k), last in line; run it when
   the matrix has spare capacity, not before the
   cheaper bets have numbers.

Matrix 13 shape (for the runner): 28 + 26 + 30 first
(all cheap, ~30–60 min per task set); then 25
(budget 4–5 h, smoke-test gate on char-LM); then 27
(with transformer + deltanet mqar16 baselines);
then 29 (with its control) and 15 (with dnc_nolink
fallback + N=16 control) if capacity remains. Never
two trainings at once; seed 0 throughout; switch
seed-1/seed-2 for trm_attn remains the open
confirmation from phase 6 and is NOT part of matrix
13 (it needs no new build — run it whenever a slot
is free).

## 5. What was skipped, and why

- **Mixture-of-Depths (Raposo et al.,
  arXiv:2404.02258, 2024)** — per-token adaptive
  depth without weight sharing. Skipped as a
  standalone candidate: MoR (28) covers adaptive
  depth with recursion, the family that owns recall
  here; MoD is a second bet on the same idea. If
  MoR's router works, MoD is the follow-up.
- **Best-of-Depth (arXiv:2611.04663, 3 Nov 2026)**
  — looped transformer trained on the lowest-loss
  prediction along its trajectory. Skipped: a
  training objective on TRM, not a new mechanism;
  belongs as a future ablation of MoR (28).
- **Inside the Loop (arXiv:2610.24135, NeurIPS
  2026)** — mechanistic study of weight-tied
  transformers on depth-bound tasks. Skipped: no
  new mechanism to build (it does, however,
  corroborate the looped family — looped models
  succeed where untied models fail at matched
  effective depth — which supports MoR's premise;
  noted, not built).
- **Sleep-time Compute (Lin et al.,
  arXiv:2504.13171, Apr 2025)** — pre-computing
  useful quantities offline to cut test-time compute
  ~5x on Stateful GSM-Symbolic/AIME. Skipped as the
  basis for a candidate: it is an inference procedure
  for prompted LLMs, not a weight mechanism, with no
  toy-scale translation in this harness. Folded into
  candidate 29 only as a considered-and-set-aside
  citation.
- **Mamba-3, DSA, Modern Hopfield, DEQ, Titans MAC,
  Coconut / diffusion LMs, Universal Transformer /
  ACT** — same reasons as landscape-phase7.md; nothing
  in this batch reopens them. (Modern Hopfield's
  verified ID remains arXiv:2008.02217.)
- **Full DNC (4 read heads, LSTM controller, both
  linkage directions)** — not skipped, cut down to
  DNC-lite (§2) with the fallback decided in advance.

## 6. Notes for the runner

- Every candidate file now names the exact train.py
  diagnostic lines to add (ns_resid/gamma_mean,
  gate_corr, lambda/bucket_norms, read_entropy,
  mean_depth/depth_hist, sleep_gain, top_orders).
  Add them BEFORE the matrix — the NSA lesson was
  that unlogged diagnostics are lost diagnostics.
- Every file has a mandatory 30-step smoke test with
  numeric criteria. No smoke test, no matrix — the
  phase-4 NSA bug is the standing warning.
- LRs: 5e-4 for 25/26/27/15 (gate-heavy or
  divergence-prone families), 2e-3 default for
  28/29/30 (TRM/TTT families trained fine at default).
  Do not change the optimiser for any candidate — the
  comparisons must stay clean.
- Token usage: not checked during this research-only
  phase (no training run); the pacing schedule in
  notes.md still governs (cap ~82%, stop heavy work
  Wed Nov 18 ~4 PM, 1B additional tokens untouched).
