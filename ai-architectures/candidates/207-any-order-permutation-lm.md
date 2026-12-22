# Candidate 207 — Any-order permutation LM: train in every factorisation order, evaluate left-to-right

> Design batch 205–207, Dec 13, 2026. Design only — nothing launched,
> 204 seed 1 undisturbed, no GPU/AWS work. Screen-scale H-Net variants
> have converged (201b empty), so this is a different shape: the model
> is an ordinary flat transformer, but training predicts characters in
> random orders instead of only left-to-right.

## Hypothesis (one line)

Left-to-right is one arbitrary factorisation of a sequence; training
the same transformer to predict each character from a random subset
of the others (any-order / permutation language modelling) is a
massive free data augmentation that teaches word structure from both
sides, and the resulting model is better even when evaluated strictly
left-to-right, where perplexity is measured.

## Why this is different

Every model in this run, all ~204 candidates, was trained
left-to-right. The architecture changed constantly; the training
factorisation never did. This candidate changes the factorisation and
keeps the architecture boring on purpose, so any gain is attributable
to the one thing that changed.

It is not a closed axis in disguise:

- Not the bidirectional chunk encoder (185, killed): that fed
  right-context into an H-Net encoder at both train and eval time.
  Here eval is purely causal left-to-right, identical to the
  control; right-context exists only as a training signal. 185's
  failure says bidirectional reps did not help the chunked model —
  it says nothing about permutation training for a causal model.
- Not diffusion (106, designed): no masking-and-denoising, no
  iterative refinement, no revising predictions. Every training
  example is an exact autoregressive likelihood under some order,
  and left-to-right perplexity is exact and directly comparable to
  every number in this run. That comparability is the point —
  diffusion's ELBO numbers never were.
- Not a curriculum (194/196/201, closed as a win): order here is not
  a schedule over training phases or sequence lengths; it is a
  per-example random permutation, constant throughout training.
  201's lesson that flat training beats ordered phases does not
  apply — there are no phases.
- Not multi-horizon / focal loss (closed): the loss is plain
  next-character cross-entropy, same targets, same weighting. Only
  the conditioning set changes.

Why char-level specifically: characters form words, and a character
is often far easier to predict with right context ("c_t" → "a").
Left-to-right training never lets the model learn that structure as
a prediction task; it must infer it indirectly. Any-order training
makes every character predict every other character in some
examples — the model gets roughly seq-length times more distinct
conditioning problems from the same text. Prior art is XLNet's
permutation LM at token level; it has never been run in this
codebase, at char level, against our bars.

Honest counter-evidence: XLNet's gains over BERT-era baselines did
not survive as a lasting advantage over plain causal LMs at scale,
and half the training signal here is spent on orders we never
evaluate. The 50/50 mix below is the hedge, and the ablation arms
measure exactly how much the non-eval orders cost or buy.

## Architecture sketch (implementable in the existing trainer style)

Flat pre-norm transformer, plain attention, two streams sharing all
weights except embeddings (XLNet-style), new module
`prototypes/torch_lab/permute.py` + trainer entry modelled on
`train_diffusion106_charlm.py` for data pipeline, result JSON, and
gates. No H-Net code touched.

- **Content stream** `h_i`: sees character `x_i` and the characters
  that come before it in the sampled permutation. This is what
  other positions attend to.
- **Query stream** `g_i`: sees position `i` and the content of
  permutation-predecessors, but never `x_i` itself. Logits for
  `x_i` come from `g_i`. The query stream is what makes the target
  character invisible to its own prediction — the leak-critical part.
- Attention mask per example: position `i` may attend to content of
  `j` iff `rank[j] < rank[i]` in the permutation (content stream
  also attends to itself). One mask serves both streams.
- Training mix: 50% of examples use the identity permutation
  (ordinary left-to-right, anchors the eval order), 50% use a
  uniform random permutation. Loss on all positions in both cases,
  so loss-token count matches the control exactly — no partial
  prediction, no budget confound.
- Eval: identity permutation, all positions, standard causal
  perplexity. Same number, same meaning as every val in this run.
- Params: control transformer + query position embedding only
  (≈ +1% at proof size); exact counts asserted, ±20% rule applies.

Sizes. Screen: d=64, 8 layers, MLP 256 (matched to the in-screen
flat control). Proof: d=128, 8 layers, MLP 512, seq-256, batch 32,
1500 steps.

## Ablation that proves the mechanism

1. **Two-stream left-to-right ablation (the decisive control):**
   identical two-stream architecture, 100% identity permutation. If
   any-order does not beat this arm, the permutation training bought
   nothing and any gain over the plain control was architecture
   overhead — kill. Gap must exceed 0.2 ppl at screen scale for the
   mechanism to count as engaged (128 lesson).
2. **100% random permutation arm:** tests whether the 50% identity
   anchor is needed. If it ties or beats the 50/50 mix, the anchor
   is dead weight and the pure form is the candidate; if it loses
   badly, we learn the eval order needs anchoring — either way the
   mix ratio stops being a guess.
3. **Reverse-only arm (diagnostic):** 50% identity + 50% reversed
   order. Separates "any second order helps" from "random orders
   specifically help". If reverse ties random, the mechanism is
   just bidirectional training signal, a smaller and different
   claim, recorded as such.
4. Diagnostics: val ppl broken down by eval order (identity vs a
   few fixed random orders — the model should be competent at all
   of them if the mechanism engaged; identity-only competence means
   permutation training was ignored), bucket profile as standing
   (uniform vs late-concentrated), attention entropy by permutation
   rank.

## Screen / proof protocol

Screen (protocol v2, tokens-matched): batch 8, seq-64 × 800 steps,
seq-256 × 200 steps, 409,600 chars/leg, control re-measured
in-screen. Arms: (a) plain flat control, (b) any-order 50/50,
(c) two-stream identity-only ablation, (d) 100% random. Screen PASS
= standing bars (seq-256 ≤ 6.46; seq-64 ≤ re-measured (a) mean −
0.5) AND (b) beats (c) by > 0.2.

Per Thomas's Dec 7 rule, a near-miss still earns proof: permutation
training is an augmentation whose value grows with training length
(more steps = more distinct orders seen per span), so if (b) beats
(c) by > 0.2 but misses a bar by ≤ 0.15, it goes to proof anyway
and the screen miss is recorded, not hidden. If (b) ties (c), no
proof at any bar result — the mechanism did not engage.

Proof: d=128 sizes above, seq-256, batch 32, 1500 steps, WikiText-2,
TF32 off, plain flat control and two-stream identity ablation both
in the same proof. PASS = beats both by ≥ 0.10 val ppl, reported
against the H-Net 1500-step bar 3.713. Close call within 0.15 gets
a second seed; no third seed.

Leak gate is the make-or-break check here and runs before any
number is believed: (i) swap `x_i` for a different character, logits
at position `i` under a random permutation must not move at all
(query stream must not see its own target — the classic XLNet
implementation bug); (ii) swap a permutation-successor character,
logits at `i` must not move; (iii) a deliberately leaky mask variant
must FAIL both checks, proving the gate can catch it (standing
leak-gate discipline). Any gate failure voids the run.

## Pre-train stability review (Dec 11 rule)

- **Lr vs horizon:** same skeleton as the flat control, so lr risk is
  lower than 205/206, but random-permutation examples have harder,
  higher-variance gradients early (predicting from near-empty
  conditioning sets). Lr probe on the exact proof schedule shape,
  legs 2.5e-3 / 5e-3 stopped past 500 steps of the 1500 schedule,
  picked on val AND train loss; control and ablation arms probed
  separately (Nov 26 fair-scoring rule — a fixed lr across arms is
  how 202's predecessor failed).
- **State blow-up:** no recurrence. The numerical risk is the mask:
  the first position in a permutation has no predecessors, so its
  query row would attend to nothing — softmax over all `-inf` is
  NaN. Mitigation: a learned null content token every query may
  attend to; assert no all-masked row in the mask builder; unit
  test with identity and reversed permutations before training.
- **Grad clip:** 1.0 trainer-side; log pre-clip norm separately for
  identity vs random examples in the probe — if random examples
  dominate clipping, that is the variance problem showing up and the
  mix ratio or lr changes before proof, recorded as a recipe
  decision, not tuned silently.
- **Fail-fast guards:** non-finite loss guard; mask-builder asserts
  (rank is a true permutation, no target visibility) run on the
  first batch of every leg; grad probe confirming the query stream
  receives gradient and the content stream receives none from its
  own position's loss (128 dead-component lesson, applied to the
  leak-critical path).
- **Unproven-horizon risk:** at 16k steps the model sees each span
  under far more orders; nothing in the mechanism degrades with
  horizon in principle, but stability at 1500 does not prove 16k —
  probe past step 2000 on the 16k schedule before any long run
  (204 precedent).

## Kill criteria (pre-registered)

- Leak gate failure that cannot be fixed without changing the
  design → stop, fix, re-gate; no numbers from a leaky run are
  recorded as results, ever.
- Screen: (b) ties (c) within 0.2 → KILLED, permutation training
  does not engage at this scale; reverse-arm result decides whether
  the smaller bidirectional-signal claim is even worth recording.
- Screen: (b) beats (c) by > 0.2 but misses a bar by > 0.15 →
  LOCATED FINDING, no proof; the augmentation is real but too weak
  at screen scale, and Dec 7 does not stretch that far.
- Proof: fails to beat both control arms by 0.10 on the two-seed
  mean (second seed only if close) → KILLED as a left-to-right
  improvement; eval-order breakdown recorded so the closure says
  whether the model learned the other orders and they simply did
  not transfer, or never learned them.
- Divergence at both probe lrs → stop and report, no invented lr.

## Result (fill in only after running it)
