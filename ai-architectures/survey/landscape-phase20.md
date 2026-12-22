# Non-transformer landscape — phase-20 update, Nov 21, 2026

What is new since `landscape-phase19.md`. Research only — no training run
in this phase. Sources actually read via the arXiv/OpenAlex helpers this
session are listed in §5 with attribution; papers read in earlier phases
and cited again here are flagged as such. Nothing here is a claim about a
run in this workspace.

Context: Matrix 30 closed with the scale-up FAILED twice. Candidate 94
(85 at d=1536, 3000 steps): WT2 val ppl 3.93 vs the 1.81 bar. Candidate 97
(same, 12,000 steps, ~8.3 h on Kaggle T4): val 3.51, test 3.66 — 4x the
steps bought 3.93 -> 3.51, nowhere near 1.81. Stack ablation passed (~7x)
but layer-0 stack is dead (mean depth 0.0). The scale curve is
NON-MONOTONIC: d=128 -> 2.26, d=192 (88, 3000 steps) -> 1.81, d=1536 ->
3.93/3.51. Something breaks between d=192 and d=1536; it is not gradual
undertraining. And there is still no matched ~99M transformer baseline in
the run, so "85 fails at scale" vs "everything fails at scale under this
recipe" is unseparated. This survey is organised around that fact.

## 0. The sharpest finding of this phase (from the run's own code, not the literature)

Every mechanism-capacity knob in 85 is WIDTH-INDEPENDENT. Verified this
session in `prototypes/torch_lab/`:

- TTT fast weight: `TTTFastWeightLayer(d, dk=32, dv=32, chunk=16)` —
  the fast weight is a 32x32 matrix (1,024 params) at d=64 and at
  d=1536 alike. The memory that made TRM+TTT and 85 win does not grow
  with the model at all.
- Stack controller: `SCMLayer` controller is `Linear(d + push_dim + 2,
  32)` — hidden size 32 at every width. `push_dim=16`, `max_depth=32`,
  both fixed.
- Chunk size 16, fixed.

At d=1536 the model is a ~99M trunk wrapped around toy-scale
mechanisms: the TTT memory is 1,024 params inside a 99M model, the
stack controller's hidden layer is 32 wide, the stack read is a 16-dim
vector projected up to 1536 dims. The d=128 win was won by mechanisms
whose capacity is the same at d=1536 — so the scale failure's leading
suspect is not "the architecture stops working" but "the mechanisms
saturate while the trunk grows, and the trunk cannot compensate because
the memory devices are capped". Candidate 99 tests exactly this. The
layer-0 death fits the same story: layer 1's stack policy works, layer
0's 16-dim read in a 1536-dim trunk is a rounding error, so its
controller drifts to noop/pop (push rate 0.023 in 97) and the LM loss
never pulls it back.

Second suspect, same shape: the recipe was tuned at ~1M params and
carried unchanged to 99M (AdamW lr 2e-3, cosine, batch 64, T=128).
97 saw ~98M chars for 98.6M params (~1 char/param; Chinchilla-optimal
is ~20 tokens/param). But the step-response kills the pure-undertraining
story: 4x steps bought 0.42 ppl; in log space that slope needs ~3000x
more steps to reach 1.81. Steps alone cannot close it. Candidate 100
tests the recipe half of the diagnosis.

## 1. What is new this week (Nov 16–21, 2026)

- **Latent Lattice Language Models, Duggal et al., arXiv:2611.21608
  (Nov 16).** Per-layer horizontal latent streams that run recurrently
  along time, alongside the vertical residual stream, directly
  conditioning attention, KV writes, MLP and decoding. A 406M Lattice
  model lowers FineWeb-Edu val ppl 15.41 -> 14.40 over a matched
  Transformer; Lattice-GDN beats pure baselines with 4x larger native
  states. Verdict: the most directly usable new idea this week — a new
  scaling axis (persistent per-layer state count, not width), which is
  exactly the axis 85's scale failure says width is not. Transfer is
  candidate 101. (Abstract read.)
- **dLoop: Looped Diffusion Language Models via Recurrent Latent
  Refinement, Li et al., arXiv:2611.26275 (Nov 19).** A pretrained
  diffusion LM restructured Prelude-Loop-Coda; a shared intermediate
  block is looped on the same partially-masked state so information
  integrates before commitment. Best or tied-best on GSM8K, MATH,
  MBPP, HumanEval; beats Fast-dLLM on accuracy and tokens-per-forward
  on all four. Verdict: looped latent refinement as test-time compute,
  but on diffusion LMs and reasoning benchmarks — a cousin of TRM's
  recursion, not a drop-in for 85. No candidate; the transferable bit
  (extra loops help slow/unstable trajectories most) supports
  candidate 102's "adapt where the model struggles" logic.
- **Test-Time Baking (TTB), Lin et al., arXiv:2611.17331 (Nov 12).**
  Repurposes the TTT fast-weight MLP to LEARN the cross-view attention
  mapping from input-output pairs, instead of replacing attention —
  same rendering efficiency as TTT, much higher quality; up to 23x
  rendering speedup. Verdict: the interesting move is using the fast
  weight to bake a mapping the model already computes, rather than as
  a memory. For 85: the TTT layer could bake the stack read instead of
  only reconstructing (k, v). Not a candidate this phase — it is a
  variant of 101/98's territory and needs a d=128 proof first — but
  recorded as the next TTT-column idea if 101 lands.
- **Bilateral Log-Linear Attention, Islam & Cong, arXiv:2611.18974
  (Nov 13).** Log-linear attention keeps logarithmically many states
  but compresses early context coarsely; a second hierarchy anchored
  at the sequence origin restores fine resolution for early tokens.
  Multi-query associative recall 76.37% -> 96.12%; RULER needle tasks
  26.97% -> 50.03% at 6k context. Verdict: the mechanism (early
  context needs its own fine-resolution state) maps directly onto
  85's TTT layer, which resets/blends every 16 tokens so early tokens
  wash out. Transfer is candidate 98. Caveat, stated: the run's
  distinct-key MQAR is already solved (65: 99.8% at every load), so
  98's falsifier is WT2-only, not recall.
- **MIRA: Mitigating Pole Geometry Bias in Recurrent Language Models,
  Luo et al., arXiv:2611.09412 (Nov 6).** SSMs/RWKV/RetNet are IIR
  systems whose poles are constrained to the real axis by their
  parameterisation; MIRA's lattice-ladder realisation admits
  complex-conjugate poles. A 0.14B MIRA-S beats recurrent baselines on
  perplexity and extrapolates beyond training length. Verdict: a real
  mechanism (complex poles = oscillatory memory), but it is a
  from-scratch recurrent family, not a part that bolts onto 85 — and
  the run has no complex-pole code. Parked, not a candidate; the
  transferable lesson is that real-axis-only recurrences cannot
  represent oscillation, which is one more reason the fixed 32-dim
  controller may be the binding constraint, not the stack idea.
- **Factorial small-LM study, Sengupta, arXiv:2611.24540 (Nov 18).**
  Five changes tested in the same model, same data and budget, each
  repeated with a second seed. MoE layers, Muon optimisation and a
  Gated DeltaNet hybrid give the largest gains; extra normalisation
  helps; an attention gate adds little. Gains mostly combine.
  Verdict: the only head-to-head evidence this week that the OPTIMISER
  is a first-class ingredient at small scale — Muon is one of the three
  biggest wins, on par with an architecture change. Direct support for
  candidate 100. (Abstract read.)
- **Muon convergence theory, Beretti et al., arXiv:2611.15825
  (Nov 11).** Muon achieves the same accelerated convergence rate as
  momentum/Adam near a minimiser, and the rates are shown optimal.
  Verdict: theory catching up with the empirical Muon wave; no new
  empirical claim for our scale. Supports 100, does not drive it.
- **Physics of Language Models Part 4.2, Allen-Zhu, arXiv:2611.24963
  (Nov 12).** 64 from-scratch runs, Transformers vs three linear-model
  families, 1.3–8B params, 1–2T Nemotron-CC tokens. Two findings that
  bear directly on question (a): (i) at academic scale (1.3B, 100B
  tokens) architectural differences can all but disappear when models
  are carefully tuned — tuning, not architecture, decides small-scale
  comparisons; (ii) Canon layers (local token mixing) consistently
  improve Transformers, saving ~30% of pretraining tokens for the same
  MMLU at 8B, and with Canon the SIMPLEST linear model (GLA) matches
  GDN and beats Mamba2 at 8B/1T — "the extra machinery of GDN and
  Mamba2 may do little more than mix neighbouring tokens". Also: even
  at 8B/1T, linear models that match transformers on benchmarks cannot
  reliably retrieve from a short 500-token context, and NO model beats
  random guessing on the simplest two-hop question. Verdict: three
  consequences for this run. First, 94/97's failure under an untuned
  recipe proves little about 85's architecture — 100 is mandatory
  before any architecture verdict at 99M. Second, local token mixing
  (Canon) is a cheap missing ingredient: 85 has no local-mixing layer
  at all, and a 30% token saving at 8B is the largest cheap win in this
  week's literature. Third, the paper VINDICATES the run's synthetic
  playgrounds: "small synthetic playgrounds predicted the
  architectural differences at <100M parameters" — the joint-guard
  methodology is the right instrument, and benchmark-only evaluation
  would have missed exactly the failures this run measures.
  (Abstract read; the Canon transfer is folded into candidate 101's
  design notes as a follow-up, not a separate candidate, because 101
  already adds per-layer state and a local-mixing variant would
  confound it.)
- **Mamba-3, Lahoti et al., arXiv:2603.15569 (March 2026, NOT this
  week — surfaced by search this session).** More expressive SSM
  recurrence, COMPLEX-valued state updates, MIMO formulation. At 1.5B,
  +0.6 pts average downstream over GDN, +1.8 with MIMO; matches
  Mamba-2 perplexity with half the state size. Verdict: complex state
  is now in two independent lines (Mamba-3, MIRA) — the field is
  converging on "real-valued recurrences are too poor". For this run
  it is a direction, not a candidate: no complex-state code exists
  here, and 99 tests the cheaper capacity hypothesis first.

## 2. The three open questions, answered from this week's evidence

### (a) Why does 85 stop improving with scale/steps on real text?

Three candidate mechanisms, ranked by how well they fit the run's own
numbers:

1. **Fixed-width mechanisms saturate (strongest fit).** §0: TTT
   32x32, controller hidden 32, push_dim 16, chunk 16 — all constant
   while d goes 128 -> 1536. The scale curve is non-monotonic
   (1.81 at d=192, then 3.51 at d=1536), which is the signature of a
   capacity cliff, not of undertraining (undertraining gives a smooth
   worsening). Layer-0 death is the visible symptom: a 16-dim read in
   a 1536-dim trunk. Candidate 99.
2. **Untuned recipe at scale (necessary but not sufficient).**
   Allen-Zhu: tuning decides small-scale comparisons; Sengupta: Muon
   is a top-three ingredient. The recipe was tuned at ~1M params.
   But the step-response (4x steps -> 0.42 ppl) rules out steps alone.
   Candidate 100. Note the missing control: no matched ~99M
   transformer baseline exists in the run, so even 100's verdict
   needs that baseline to say whether 85 specifically or everything
   fails at 99M under this recipe. Flagged for Matrix 31, not a
   candidate.
3. **TTT block as the bottleneck (plausible, folded into 99).** The
   fast weight is 32x32 regardless of d, and the chunk is 16 tokens
   regardless of d — so the adaptation signal per fast-weight
   parameter is constant while the trunk's per-token information
   grows 12x from d=128 to d=1536. If the TTT layer is the LM
   advantage (TRM+TTT 2.86 vs transformer 8.85), its saturation IS
   the scale failure. 99 scales dk/dv with d, which tests this
   directly; no separate TTT-only candidate is needed.

What does NOT fit: grokking/longer-training (phase 19 already ruled
it out — anti-grokking probe trajectory; 97 confirms it at scale),
the stack being dead (ablation 7x — the surviving stack is
load-bearing), and the recall head (MQAR guard holds at d=128; no
evidence it degrades with width).

### (b) What genuinely new mechanisms could replace or fix the soft stack?

- **Stogin et al. 2020, "A provably stable neural network Turing
  Machine", arXiv:2006.03651 (re-surfaced this session).** A
  differentiable parametrised stack operator that PROVABLY stays
  close to the discrete stack after arbitrarily many operations;
  nnPDA simulates any pushdown automaton with bounded neurons.
  Verdict: the stability guarantee is exactly what the run's soft
  stack lacks (drift, pop collapse, seed dependence) — but it is a
  2020 theory construction with no LM-scale code and no
  language-modelling result. Not a candidate: implementing a provably
  stable stack operator is a bigger build than any candidate here,
  and 79 already showed hard execution fails on the controller
  (learns 2 of 3 actions). Recorded as the principled follow-up if 99
  revives the stack at scale and the question becomes stability
  rather than capacity.
- **Hao et al. 2018, "Context-Free Transductions with Neural Stacks",
  arXiv:1809.02836 (re-surfaced this session).** Stack RNNs "often
  find approximate solutions by using the stack as unstructured
  memory" rather than learning stack strategies, and are harder to
  train than LSTMs. Verdict: this is the literature's version of the
  run's own finding — 85 at d=1536 uses the stack as unstructured
  memory (layer 0 dead, layer 1 push-only). It predicts that capacity
  (99), not more supervision, is the fix: the approximate solution
  wins when the exact one is too hard to represent at the available
  capacity.
- **NeSS (Chen et al. 2020) remains the only executed hard-stack
  precedent, and 79 killed hard execution in this run** (controller
  learns 2 of 3 actions; step-600 cliff). No new hard-stack paper
  appeared this week — the "differentiable stack" phrase search
  returns algebraic geometry, not ML. The stack line's next step is
  99 (capacity), not another executor.

### (c) What test-time-adaptation ideas remain, now the read line is closed?

77 is dead (K=3 ≈ K=0; inner loss already 0.129 — the base already
predicts the store's values, so there is no gradient signal). The
lesson is not "adaptation doesn't work" but "adapt on what the model
gets WRONG". Microfitting (Ryan et al. 2026, arXiv:2611.20258,
re-verified this session) trains each per-document adapter on
synthetic questions targeted at DEMONSTRATED base-model shortcomings
— 38.2% relative improvement on open-book enterprise Q&A — and that
targeting is precisely what 77 lacked: 77 adapted on associations
the base already knew. TTT-Consolidate (Wu et al. 2026,
arXiv:2611.02104) adapts on reasoning trajectories, +20 pts on
math/STEM. Decision Titan (Waide & Lieck, arXiv:2610.01513, Oct 2026)
puts TTT layers in a Decision Transformer for offline RL: long-term
dependencies 20x the context window, generalisation to 1.7x training
length — but the ability depends on how information is encoded and on
time embeddings, a warning that TTT gains are encoding-sensitive.
Candidate 102 is the surviving adaptation idea: eval-only adaptation
on the LM leg, on the chunk's own HARD tokens only, with the
random-token control 77's design already proved the value of. The
read line stays closed — 102 does not touch MQAR.

## 3. Ranked shortlist for Matrix 31

1. **99 — Mechanism-Width Scaling.** The single most likely
   explanation of the scale failure, tested cheapest: a d=192 probe
   first (must beat 88's 1.81), then d=1536 only if it passes.
2. **102 — Hard-Token Microfitting.** Eval-only, local CPU, the only
   adaptation idea left standing after 77. Cheap and decisive.
3. **101 — Lattice Streams.** The week's best new mechanism, a new
   scaling axis. Moderate build, d=128 gate cheap.
4. **100 — Muon + width-scaled LR at 99M.** The recipe control the
   scale verdict needs. Expensive (~8 h Kaggle); run on Kaggle while
   101/102 run locally — the two tracks do not compete for the box.
5. **98 — Origin-Anchored Fast Weight.** Bilateral transfer into the
   TTT column. WT2-only falsifier; ranked last because the recall
   half is already owned by 65 and the LM gain is the most
   speculative of the five.

Order note: 99's d=192 probe gates 99's d=1536 run, but does NOT gate
100 — the recipe hypothesis is independent of the capacity hypothesis,
and 100's Kaggle run can start as soon as a T4 is free. 102 needs no
training and no Kaggle. 101 and 98 are local-CPU d=128 gates.

## 4. What was skipped, and why

- **Canon local-mixing layer (Allen-Zhu).** A 30% token saving at 8B
  is large, but it is a local-mixing layer, not a memory mechanism,
  and adding it to 85 would confound 101 (which already adds
  per-layer state). Folded into 101's design notes as the follow-up
  if 101's lattice lands without beating 2.26 — do not spec it
  separately now.
- **Complex-valued state (Mamba-3, MIRA).** Two independent lines
  converge on it, but there is no complex-state code in the run and
  it is a from-scratch family, not a part. Parked behind 99: if
  capacity scaling revives the stack, complex poles become the next
  mechanism question; if it does not, the architecture itself is
  suspect and a new family is the honest next step.
- **A second hard-stack executor (Stogin nnPDA).** Provable
  stability is attractive, but it is a 2020 theory construction with
  no LM code, and 79 already showed the controller — not the executor
  — is the binding constraint (2 of 3 actions). Parked.
- **TTB-style fast-weight baking.** Interesting (bake the stack read
  into the fast weight instead of reconstructing k/v), but it is a
  variant of the TTT column that needs 101's d=128 proof first.
  Parked behind 101.
- **Matched ~99M transformer baseline.** Not a candidate — it is a
  control the matrix needs, and it should run on Kaggle alongside
  100 (same recipe, same steps, same seed) so 100's verdict can say
  whether 85 or everything fails at 99M. Flagged for the runner,
  not specced here.
- **More steps at d=1536.** 97 closed this: 4x steps bought 0.42
  ppl; the log-slope needs ~3000x more steps to reach 1.81. Dead.
- **Read-side / MQAR candidates.** The read line is closed (phase
  19) and distinct-key recall is solved (65, 99.8%). No candidate
  in this phase hunts recall.

## 5. Sources read this session

- Duggal et al. 2026, Latent Lattice Language Models,
  arXiv:2611.21608 (abstract read): per-layer horizontal latent
  streams; 406M Lattice 15.41 -> 14.40 FineWeb-Edu val ppl;
  Lattice-GDN beats pure baselines with 4x larger native states.
- Islam & Cong 2026, Bilateral Log-Linear Attention,
  arXiv:2611.18974 (abstract read): origin-anchored second hierarchy;
  MQAR 76.37% -> 96.12%; RULER needle 26.97% -> 50.03% at 6k.
- Li et al. 2026, dLoop, arXiv:2611.26275 (abstract read): looped
  diffusion LM; best/tied-best on GSM8K, MATH, MBPP, HumanEval.
- Lin et al. 2026, Test-Time Baking, arXiv:2611.17331 (abstract
  read): TTT fast-weight MLP bakes the attention mapping; up to 23x
  rendering speedup.
- Sengupta 2026, Do Frontier Model Ingredients Add Up?,
  arXiv:2611.24540 (abstract read): factorial small-LM study; Muon +
  GDN hybrid + MoE the largest gains; gains mostly combine.
- Beretti et al. 2026, Optimal higher order convergence rates for
  the MUON optimizer, arXiv:2611.15825 (abstract read): Muon matches
  momentum/Adam accelerated rates, shown optimal.
- Allen-Zhu 2026, Physics of Language Models Part 4.2,
  arXiv:2611.24963 (abstract read): 64 from-scratch runs to 8B/1-2T
  tokens; Canon layers save ~30% tokens; GLA+Canon matches GDN,
  beats Mamba2 at 8B/1T; linear models cannot reliably retrieve from
  a 500-token context; no model beats chance on the simplest two-hop
  question; synthetic playgrounds predict differences at <100M.
- Lahoti et al. 2026, Mamba-3, arXiv:2603.15569 (abstract read;
  March 2026, not this week): complex-valued state, MIMO; 1.5B +0.6
  pts over GDN, +1.8 MIMO; half Mamba-2's state size at equal ppl.
- Luo et al. 2026, MIRA, arXiv:2611.09412 (abstract read):
  complex-conjugate poles via lattice-ladder IIR; 0.14B beats
  recurrent baselines, extrapolates beyond training length.
- Stogin et al. 2020, A provably stable neural network Turing
  Machine, arXiv:2006.03651 (abstract read): provably stable neural
  stack operator; nnPDA simulates any PDA with bounded neurons.
- Hao et al. 2018, Context-Free Transductions with Neural Stacks,
  arXiv:1809.02836 (abstract read): stack RNNs use the stack as
  unstructured memory instead of learning stack strategies.
- Waide & Lieck 2026, Decision Titan, arXiv:2610.01513 (abstract
  read): TTT in Decision Transformer for offline RL; dependencies
  20x context window; gains encoding-sensitive.
- Ryan et al. 2026, Microfitting, arXiv:2611.20258 (abstract
  re-read this session): per-document adapter trained on synthetic
  questions targeting demonstrated shortcomings; 38.2% relative
  improvement on enterprise Q&A (DeepSeek V4 Flash).
- Wu et al. 2026, TTT-Consolidate, arXiv:2611.02104 (cited from
  phase 19, not re-read): test-time training on reasoning
  trajectories, up to +20 pts on math/STEM benchmarks.
- William et al. 2026, Anchor, arXiv:2611.04327 (abstract re-read
  this session): TTT memory only at anchor layers, cross-layer
  recurrent state; 2.3-3.1x recall, 10x smaller state at 7-8B.
- Papers cited from earlier phases (flagged, not re-read): Chen et
  al. 2020 NeSS arXiv:2008.06662; Grefenstette et al. 2015
  arXiv:1506.02516; Joulin & Mikolov 2015 arXiv:1503.01007.
- Dead ends this session: "differentiable stack" phrase search
  returns algebraic-geometry papers, no ML; "pushdown automaton"
  returns theory/agents papers, no new neural-stack work; RWKV hits
  this week are vision/music only, no LM advance.

## 6. Notes for the runner

- Numbering: 98–102 verified free against the LOCAL list only
  (`candidates/` ends at 97). Phase 19's lesson stands: check the
  REPO list before claiming, in case Cosmortis has written a 98+
  already — do not build on a collided number.
- The 1.81 bar is 88's d=192 number (3000 steps). Note 88 changed
  size AND steps together vs 85 (d=128, 1500 steps), so the
  d=128 -> d=192 improvement is itself confounded; 99's d=192 probe
  must use 88's exact recipe (3000 steps, seed 0) so the comparison
  is clean.
- Do NOT re-run 94/97/88 as controls — their numbers are in
  `results/`. 99's falsifier uses them as the bars.
- 100 needs the matched ~99M transformer baseline (same recipe,
  same steps, same seed) to interpret: run it on Kaggle alongside
  100, or 100's verdict can only say "recipe helped 85", not "85
  fails at scale".
- 102 is eval-only (frozen 85 d=128) — no training, no Kaggle. The
  random-token control is mandatory, for the same reason it was in
  77: it is what separates "adapt on hard tokens" from "adapt on
  anything".
- Token usage: this phase was survey-only by design; the heavy
  spend is Matrix 31's Kaggle runs (99's d=1536 probe and 100, ~8 h
  each), which the runner should sequence, not parallelise, on the
  free T4s.
