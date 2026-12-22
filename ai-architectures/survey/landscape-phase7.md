# Non-transformer landscape — phase-7 update, Nov 15, 2026

What is new since `landscape-phase2.md`. Sources actually read
via search on Nov 15, 2026 (arXiv abstracts opened and read
for HRM, ATLAS, MemReasoner, ARMT, GDN-2, Log-Linear
Attention, Modern Hopfield; secondary write-ups used only
for table numbers, flagged as such below). Vendor numbers
are flagged as vendor numbers. Nothing here is a claim about
a run in this workspace.

Context: phases 3-5 changed the shape of the run. TRM owns
recall (MQAR 56.7%, confirmed at seed 1, 79.5% at 6000 steps,
82.4% at d=128), trm_attn owns it better (86.5% MQAR, 96.6%
copy, 42.1% switch), trm_ttt is the first two-pole stack
(69.5% MQAR, 3.86 ppl), and the transformer holds only the
switch pole outright (48.6% vs 42.1%). Parity is unlearned by
everything, including a whole different paradigm (CRAM
energy descent, phase 5). Phase 6 (matrix11, in flight) is
testing the three-pole stack ttt_trm_attn, the fixed NSA, and
seed-1 confirmations of the trm stacks. This survey is for
what comes after that: genuinely new mechanisms, not
re-ratios, plus harder probes, because MQAR-8 and copy are
nearly played out for the trm stacks.

## 1. New probes first — the old ones are saturating

The 8-pair MQAR probe no longer discriminates: trm_attn is
at 86.5% and copy at 96.6%. Three new probes, all cheap to
add to `prototypes/torch_lab/tasks.py` (batch_mqar2 already
takes n_pairs; get_batch passes kwargs through):

- **MQAR-16** — 16 pairs, 16 queries, vocab 64, chance 1.6%.
  Sequence length 49. The discriminating recall probe for
  phase 7: single-state models must compress twice as much
  into the same matrix, while ARMT and Log-Linear GDN claim
  their stores scale. No baseline exists yet — the phase-7
  matrix must run transformer and trm_attn on MQAR-16 in
  the same pass, or the falsifiers are unjudgeable.
- **2-hop MQAR (multihop)** — pairs a->b and b->c in the
  same context, query a, answer c, chance 1.6%. The first
  probe in the run that measures chaining rather than
  lookup. Built for ARMT (22) and MemReasoner (23). Needs
  a shuffled-order eval variant: if accuracy does not drop
  when fact order is destroyed, the temporal-order story
  is wrong even if the number is good.
- **Modular addition (mod 97)** — input "a b", answer
  (a+b) mod 97, train on 80% of pairs, eval on held-out
  pairs. A second algorithmic task next to parity, so a
  parity win can be checked for generality: if a model
  learns parity but fails mod-add generalisation, its win
  is parity-specific, not general computation. Built for
  HRM (24) as a secondary falsifier.

Variable-length parity already exists (eval_parity_gen.py).
Sorting was considered as a probe and not built: it tests
iterative comparison, but no phase-7 candidate claims
sorting as its home turf, and parity + mod-add already
cover the algorithmic pole.

## 2. The ranked shortlist (phase-7 research)

1. **ARMT (22)** — Rodkin et al., arXiv:2407.04841, Jul
   2024. Segment-level recurrence + layerwise associative
   memory matrix. Abstract: 79.9% single-fact QA over
   50M tokens, trained on 16k tokens only; beats RMT and
   Mamba on associative retrieval and BABILong. The
   strongest published recall evidence of any unbuilt
   candidate, and the only one whose headline is our task
   family. Falsifier: MQAR-16, beat the transformer
   head-to-head and clear 40%.
2. **MemReasoner (23)** — Das et al., arXiv:2503.07903,
   10 Mar 2025. Episodic memory + learned temporal order
   (bidirectional GRU over slots) + iterative read with
   query updates. Abstract: strong generalisation on
   single- and two-hop reasoning-in-a-haystack tasks with
   none-to-weak supporting-fact supervision. The only
   candidate built for chaining. Falsifier: 2-hop MQAR,
   beat the transformer and clear 40%, plus the order
   ablation.
3. **HRM (24)** — Wang et al., arXiv:2506.21734, submitted
   26 Jun 2025 (v4 Sep 2026). Two recurrent modules at
   different timescales: slow planner, fast worker. 27M
   params, ~1,000 examples per task; paper-reported
   ARC-AGI-1 40.3%, Sudoku-Extreme 55%. The last recursive
   family member unbuilt, and the best bet left for parity:
   the fast module can accumulate a running parity while
   the slow module holds the goal steady. Falsifier:
   parity N=32 >70% (first parity win in the run) or
   switch > transformer 48.6%.
4. **ATLAS v2 (25)** — Behrouz et al., arXiv:2505.23735,
   29 May 2025. The unbuilt half of candidate 14: Omega
   rule + polynomial/exponential feature maps + Muon
   inner optimizer. Abstract names all three shortcomings
   of prior fast-weight memories and fixes all three;
   +80% over Titans on BABILong at 10M context. The
   polynomial map is the sharpest parity-relevant
   ingredient left: products of bits are what an XOR
   circuit is made of, and CRAM proved a plain linear
   memory cannot do parity by construction. Falsifier:
   MQAR > plain TTT 14.2%, parity N=32 >60%.
5. **Gated DeltaNet-2 (26)** — Hatamizadeh, Choi & Kautz,
   arXiv:2605.22791, submitted 21 May 2026 (v2 6 Nov
   2026), NeurIPS 2026. Decoupled channel-wise erase gate
   (key side) and write gate (value side) in the delta
   rule. 1.3B params / 100B tokens; strongest of Mamba-2,
   Gated DeltaNet, KDA, Mamba-3 on LM, reasoning and
   retrieval; RULER multi-key MK-NIAH-1 at 4K 28.0% (KDA)
   -> 37.8%, S-NIAH-3 at 2K 63.2% -> 89.8% (paper's
   Table 3, via secondary write-ups). The erase gate is
   the first mechanism in the run that can remove a stale
   association — the switch probe's exact failure mode.
   Falsifier: MQAR >30% (vs DeltaNet 12.0%), switch >20%
   (vs DeltaNet 7.9%).
6. **Log-Linear Gated DeltaNet (27)** — Guo et al.,
   arXiv:2506.04761, submitted 5 Jun 2025 (v3 1 Mar
   2026), ICLR 2026. Fenwick-tree multi-scale state: a
   logarithmically growing set of bucket states instead of
   one fixed state. Paper-reported MQAR (64 pairs):
   Gated DeltaNet 79.0 -> 84.4, Mamba-2 89.6 -> 92.9
   (via secondary write-ups). The first mechanism here
   that breaks the fixed-size-state wall without becoming
   full attention. Falsifier: MQAR-16, beat the
   transformer head-to-head and clear 40%.

## 3. What was deliberately skipped, and why

- **DNC (candidate 15)** — NOT skipped, just still
  unbuilt. It remains the only phase-2 research candidate
  never built, and the highest implementation risk on the
  list. Nothing in this survey replaces it; if phase 7
  has spare capacity after the six above, DNC is next.
  (Graves et al., Nature 2016; improved DNC, ICLR 2019,
  arXiv:1904.10278.)
- **DSA / DeepSeek Sparse Attention** — DeepSeek-V3.2,
  arXiv:2512.02556, Dec 2025. Lightning indexer scores
  every prefix token, top-k (2048) selected for main
  attention; near-lossless vs full attention at scale.
  Skipped as a candidate: NSA (candidate 17) is the same
  family (learned sparse selection) and is still untested
  after its phase-6 fix — building a second sparse-
  attention variant before the first has a number would
  be two bets on one idea. If NSA ties the transformer
  as expected, DSA is unlikely to differ at toy scale.
- **Modern Hopfield layer** — Ramsauer et al.,
  arXiv:2008.02217, submitted 16 Jul 2020 (v3 Apr 2021).
  Exponential storage capacity, one-update retrieval.
  Skipped: the paper's own abstract identifies the
  Hopfield update rule with transformer attention, so at
  d=64 with softmax attention already present, a Hopfield
  layer collapses to the baseline. (Note: two arXiv IDs
  from memory, 2008.02282 and 2008.02285, were checked
  and are wrong — 02282 is an astrophysics paper, 02285
  is condensed matter. 02217 is the verified ID.)
- **Mamba-3** — Lahoti et al., arXiv:2603.15569, Mar
  2026 (ICLR 2026). Exponential-trapezoidal
  discretization, complex-valued state, MIMO formulation;
  +0.6 points over Gated DeltaNet at 1.5B, +1.8 for MIMO.
  Skipped: a better SSM is still a fixed-state recurrence,
  and the fixed-state family has plateaued at 12-14%
  MQAR in this run at every width and training length.
  A new discretization is not a new storage primitive.
- **Deep Equilibrium Models (DEQ)** — Bai et al.,
  arXiv:1909.01377. Implicit fixed-point models. Skipped:
  iterating to a fixed point is the same idea as TRM's
  recursion with a different stopping rule, and TRM's
  latent never converges here (z_delta ~1.0-1.9). A
  model that insists on convergence would likely inherit
  the same wandering, with a slower and more fragile
  backward pass.
- **Titans MAC / memory-as-context** — Titans (Behrouz
  et al., Dec 2024) with persistent memory and
  surprise-gated writes. Skipped: the surprise-gating
  half of Titans died twice in this run (unbounded and
  bounded, both NaN on copy and char-LM), and the MAC
  half is in-context learning over a persistent memory —
  close enough to PKM's static-table idea, which was
  killed because in-context associations don't live in
  trained weights.
- **Coconut / latent chain-of-thought, diffusion LMs
  (LLaDA, BD3-LM)** — same reasons as landscape-phase2:
  Coconut needs supervised latent steps and is a training
  trick on a transformer, not a memory primitive; diffusion
  needs a different eval (generative perplexity) and its
  advantage (planning, infilling) does not map onto
  MQAR/copy/parity. Still watched, not candidates.
- **Universal Transformer / ACT halting** — looped
  transformer with adaptive compute time. Skipped: TRM
  and RLT already cover the looped family with cleaner
  falsifiers, and the test-time recursion dial did nothing
  on parity and halved switch accuracy at r=6. Another
  halting rule is a tweak, not a mechanism.

## 4. What to run (matrix12 sketch, for the runner)

- New probes first, with baselines: transformer and
  trm_attn on mqar16 and multihop (no numbers exist).
- Candidates in ranked order: armt, memreasoner, hrm,
  atlas_v2 (plus atlas_maps ablation), gdn2, loglin_gdn.
- Each candidate file names its exact build_model entry,
  tasks, steps and falsifier bars. Run after matrix11
  finishes — never two trainings at once.
- Token usage: ~20% at phase-7 research start (cap ~82%).
  The 1B additional tokens untouched.
