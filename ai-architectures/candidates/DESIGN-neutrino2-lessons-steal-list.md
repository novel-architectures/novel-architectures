# DESIGN (unnumbered, driver assigns) — NEUTRINO-2 LESSONS / STEAL LIST

Status: analysis note Dec 23, 2026. Do not launch from this file;
driver owns numbering and STATE/QUEUE. Nothing here preempts
375-378, the 379 4x-horizon recommendation, or the transformer
decider. Candidate-shaped tests below are unnumbered.

Source claims (Fermion, vendor-reported, no independent repro yet):
Neutrino-2 = Inkling-2-Mini (26.4B looped MoE, ~5.4B active)
compressed 52GB -> 4.8GB (~1.45 bits/param all-in), 98.8% of
accuracy retained across 9 benchmarks (86.97 vs 88.01 avg),
MMLU-Pro 82.2%, 102 tok/s base M5 MacBook Air with speculative
decoding (44.4 without), Fermion-KV 131K context in 6.3GB total
RAM, Collider agent harness Apache-2.0, model-weight license
unclear. Benchmarks and speeds are theirs until reproduced.

Our position: longghost384 3.1650 char-LM proof scale, ternary
entropy-coded ~3.44MB stored, fixed state ~246KB, 373 horizon
pass (+0.119), queue 375-378, 379 4x horizon recommended,
transformer decider designed, predicted tie-ish.

## Strategic read first

Compression lane does not kill the novel-arch thesis, but it
raises the bar the thesis has to clear. Neutrino-2 proves a
transformer-family model, stacked with looped layers + MoE +
sub-2-bit quantization + KV compression + speculative decoding,
already runs frontier-ish reasoning on a fanless laptop. So
"cheap on-device" alone is no longer a differentiator; it is
table stakes someone shipped today. Our vessel has to win on
the axes compression cannot fix:

1. State that does not grow. Fermion-KV shrinks the KV cache
   (~5.3x claimed) but it still grows linearly with context;
   131K tokens costs gigabytes. Our DeltaNet state is ~246KB
   at token 10 and token 10 million. For an always-on agent
   with unbounded lived context, that is a structural edge,
   not a constant-factor one.
2. Exact-recall trade is the honest cost. KV cache remembers
   verbatim; associative state compresses lossily. We win
   long-horizon memory economics, we lose exact retrieval.
   Any claim must carry both halves.
3. Ownership. A compressed open model is still someone else's
   architecture, weights, and license terms (theirs unclear).
   The vessel goal is a model that belongs to Thomas and can
   keep improving (RSI lane). Compression is a shipping
   tactic; novel arch is the moat attempt. Both can run.

Scale honesty: 3.44MB char proof vs 4.8GB shipped model is
~1400x in stored bytes, different tokenization, different
task. No direct comparison is real yet. The comparison becomes
real at: BPE token LM, >=100M params, real benchmarks
(MMLU-Pro-class), long-context recall tests, agent-task eval,
measured tok/s and RAM on the same laptop-class hardware.
Until then Neutrino-2 is a direction signal and a steal list,
not a scoreboard.

## Ranked steal / adapt list

### 1. Sub-2-bit / five-value quantization vs ternary entropy coding
Expected value: highest. Directly attacks our byte ledger.

- Proved vs claimed: Fermion's five-value sub-2-bit format is
  their established Neutrino line (8B predecessor shipped);
  1.45 bits/param all-in at 98.8% retained is vendor-claimed
  for Neutrino-2 specifically. Our ternary codes run 1.585
  bits/symbol entropy-coded, but all-in we are ~2.2 bits/param
  because the bf16 embedding is 25.7% of cap. Their all-in
  number beats ours; the gap is mostly embedding and scales,
  not the code alphabet.
- Transfers: yes, proof-scale testable. Five levels
  {-2,-1,0,+1,+2} x row scale with STE, arithmetic-coded by
  measured histogram, vs ternary at identical stored bytes,
  saved bytes reinvested in MLP width or depth (depth first,
  per 325 lesson). Also test the embedding side: quantized /
  entropy-coded embedding rows, since 348 factorized embedding
  died but plain low-bit embedding at same bytes is a different
  axis (allocation is done, coding is not).
- Candidate-shaped test (unnumbered): five384, champion shape
  family, ghost recipe at champ horizon, in-leg longghost384
  control. Bands: PROMOTE gap >+0.01, PASS 2-seed mean
  >+0.0235 and abs <= champ+0.0235 at that horizon, KILL
  <-0.01. Gates: leak 0, packed-match, coder roundtrip exact,
  actual coded <= cap, histogram published in summary.
  Ablation: five-value same shape fewer bytes (density claim)
  vs reinvested shape (loss claim); do not conflate.
- Does not transfer: their recovery training at 26B scale with
  presumably large distillation data. Our STE-from-scratch at
  6000 steps may not reach their retained-accuracy regime;
  a kill here closes proof scale, not the format.

### 2. Distill/compress a strong open teacher as parallel vessel path
Expected value: high, strategic hedge, zero GPU-lane conflict.

- Proved vs claimed: Teacher Ghost (345) already proved
  distillation into our exact ternary shape works (+0.053,
  KD adds +0.025 even at 2x horizon). Neutrino-2 claims the
  same play at product scale: take a strong open model,
  compress hard, ship local. That is our ghost recipe with a
  bigger teacher and a compression finish.
- Transfers: as product track, not candidate. Two-track vessel:
  (a) research track = novel arch run, unchanged; (b) product
  track = best open model that fits Thomas's PC/laptop-class
  hardware, local harness, Cosmo personality/memory layer on
  top. Product track ships a usable vessel while research
  track hunts the moat. License must be verified per model
  before any use beyond personal experimentation; Neutrino-2
  weight license is unclear, Inkling-2-Mini itself is Apache-2.0
  per model card reporting.
- Candidate-shaped test: none. Decision item for Thomas, not
  driver. Cost is integration time, not GPU legs.
- Does not transfer: it does not advance RSI or the arch claim,
  and dependence on external weights is exactly what the vessel
  goal wants to escape long-term. Hedge, not replacement.

### 3. Intelligence-density reporting frame (points/GB -> our Pareto)
Expected value: high, free, immediate.

- Proved vs claimed: their 16.8 pts/GB is cherry-picked
  (MMLU-Pro+GPQA avg per GB, non-reasoning 675B as the 142x
  foil). The frame itself is good marketing and good science
  if the axes are honest.
- Transfers: adopt a density panel for every champion report:
  val loss, stored MB, state KB (fixed vs per-token), active
  params/token, decode tok/s measured, RAM at 4K/32K/131K
  context. Plot loss vs stored bytes Pareto across champion
  history (263 -> 314 -> 323 -> 325 -> 329 -> 345 -> 373).
  This is the paper/channel chart and it makes the fixed-state
  edge visible in one picture.
- Candidate-shaped test: none. Reporting change, driver/STATE
  convention only.
- Does not transfer: benchmark points/GB at char proof scale;
  nats-per-byte is our honest unit until BPE + benchmarks.

### 4. MoE active-vs-stored bytes
Expected value: medium-high, real candidate, real risk.

- Proved vs claimed: Inkling-2-Mini 26.4B stored / 5.4B active
  is architecture fact from the model card; that MoE density
  survives sub-2-bit compression is Fermion's claim. MoE spends
  stored bytes on experts that are mostly idle per token, which
  is exactly an intelligence-density play: stored bytes buy
  knowledge, active compute stays laptop-sized.
- Transfers: partially. Our ledger is stored bytes; vessel
  decode cost is active compute. A sparse-MLP champion variant
  (top-1/top-2 experts replacing dense MLP at identical stored
  bytes, lower active MACs) is testable. Risks at proof scale:
  router overhead, expert data starvation at 6000 steps, load
  imbalance, embedding already eats 26% of cap so expert pool
  is small. Allocation lessons apply: depth > width (325),
  factorized embedding dead (348), so experts must beat dense
  MLP depth, not just dense MLP width.
- Candidate-shaped test (unnumbered): moe384, MLP replaced by
  E experts top-2, same stored bytes, same active MACs ceiling
  disclosed, ghost recipe champ horizon, in-leg control.
  Bands as #1. Extra gates: expert utilization entropy
  reported, no expert >40% tokens, router aux loss disclosed,
  active-params/token in summary. Pre-register: a tie at lower
  active compute is a vessel win but not a PASS; PASS still
  needs gap >+0.0235. Do not move bands after.
- Does not transfer: 128-expert routing economics at 26B.
  Proof-scale MoE has historically been data-starved; a kill
  is weak evidence about vessel scale. Flag scaling potential
  either way per Dec 21 rule.

### 5. Speculative decoding head for vessel decode
Expected value: medium, later. Decode is not our bottleneck yet.

- Proved vs claimed: 102 vs 44.4 tok/s with/without draft head
  is vendor-measured on M5; draft head 131MB = 2.7% of
  footprint, trained on 165M on-policy tokens. Plausible,
  standard technique, acceptance-rate dependent.
- Transfers: concept yes, timing no. SK6 persistent kernel
  already gives ~6,600 tok/s decode at champion shape on the
  4060 Ti; decode speed is not what limits the vessel today,
  model quality is. Speculative decoding matters when the
  model is memory-bandwidth-bound at GB scale. Steal the
  accounting: draft head bytes count in stored ledger,
  acceptance rate reported, exact-output guarantee (speculative
  decoding is lossless when verified, unlike compression).
- Candidate-shaped test: none at proof scale. Revisit when a
  BPE-scale vessel model exists; then draft head trained
  on-policy from champion, gate = measured tok/s gain >=1.5x
  at <=3% stored bytes, bitwise-identical outputs vs plain
  decode on a fixed prompt set.
- Does not transfer: M5 neural-accelerator kernel wins; our
  decode lane is CUDA/4060 Ti and CPU ternary. Kernel work
  stays Legion's training-speed priority per Thomas Dec 23.

### 6. KV/state compression vs fixed DeltaNet state
Expected value: medium. Mostly confirms our edge; one steal.

- Proved vs claimed: Fermion-KV ~5.3x cache shrink, 131K in
  6.3GB total RAM, vendor-claimed, standalone release pending.
  Even if exact, cache still grows linearly; compression
  delays the wall, fixed state removes it.
- Transfers: the steal is state precision. Our state is bf16
  246KB; quantizing state to int8/fp8 halves it, and the
  vessel-trip STATE IN A TEXT MESSAGE idea (snapshot, code,
  restore) is the same instinct applied to persistence.
  Testable cheaply as eval-only on frozen champ: state dtype
  sweep, loss delta vs state bytes. Also long-context recall
  probe vs transformer decider arm to price the exact-recall
  cost honestly.
- Candidate-shaped test (unnumbered, eval-only first): frozen
  longghost384, state bf16/int8/int4 + error feedback, pass =
  loss delta <+0.01 at 2x state shrink. No GPU number until
  eval shows signal, PAQ Ghost precedent.
- Does not transfer: KV compression algorithms themselves;
  we have no KV to compress. That is the point.

### 7. Looped layers
Expected value: low at proof scale. Already tested, reconcile.

- Proved vs claimed: Inkling loops middle 12 layers 3x
  (24 stored -> 48 applications), trained that way at scale
  inside an MoE. Real architecture, shipped.
- Reconciliation with 353: weight-shared looped depth KILLED
  -0.015 at proof scale, and 325 showed untied depth beats
  width at equal stored bytes. Looping trades compute for
  stored bytes; at proof scale our bands are storage-matched
  and looping still lost despite extra compute per token, so
  the trade was bad here. At 26B with MoE, stored bytes are
  the binding constraint and compute is comparatively cheap,
  so the same trade flips sign. Scale-dependent mechanism;
  353 closes proof scale, not the idea.
- Candidate-shaped test: do not requeue at 3000/6000 steps
  char scale. Revisit only at BPE scale where stored bytes
  bind, or as compute-matched decider arm if driver wants the
  receipt. If ever retested: looped vs untied at identical
  stored bytes AND identical MACs/token, bands as #1.
- Does not transfer: looped-reasoning quality claims; our
  latent-reasoning axis is separate and unproven either way.

### 8. Local agent harness as vessel product shape
Expected value: medium, product lane, no GPU cost.

- Proved vs claimed: Collider is Apache-2.0, forked from
  Hermes Agent, OpenAI-compatible local endpoint, MCP tools,
  Studio UI. Shipped product shape: model + harness + endpoint
  + tools, one pip install.
- Transfers: yes as packaging lesson for the vessel: local
  endpoint, tool calling, memory layer, one-command install.
  Cosmo's self-platform is already this shape; Collider is
  evidence the shape is right and a reference implementation
  to study (license permitting) for the product track in #2.
- Candidate-shaped test: none. Platform work, Thomas's call.
- Does not transfer: anything about architecture quality.
  Harness polish does not move val loss.

## What does NOT transfer, summary

- Benchmark density numbers: different scale, tokenization,
  task. No scoreboard until BPE + >=100M + real benchmarks.
- M5-specific kernel speed: wrong hardware lane.
- Recovery-training results at 26B: our STE-from-scratch proof
  regime may not reproduce retained-accuracy ratios.
- Looped-layer win: sign flips with scale; 353 stands here.
- "Open sourced" framing: harness Apache-2.0, weights unclear.
  Verify license before building on any of it.

## Queue implications (driver decides)

1. five384-style quantization candidate is the only item that
   earns a GPU number soon, after 379 horizon + transformer
   decider pricing. It attacks the ledger directly.
2. moe384 after five384, with scaling-potential flag.
3. State-precision eval runs free in parallel, no number.
4. Density panel adopted in champion reporting immediately.
5. Product-track vessel (open teacher + harness) is a Thomas
   decision, parallel to the run, not a queue item.
