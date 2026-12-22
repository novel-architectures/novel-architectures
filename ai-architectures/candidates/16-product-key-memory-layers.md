# Candidate 16 — Product-key memory layers (sparse trainable lookup)

## Name
Product-key memory layers

## Core mechanism (in plain words)
Replace the feed-forward network (FFN) in a transformer
layer with a giant trainable key-value lookup table. The
keys are factorised as a product of two smaller codebooks
(product keys), so a table with millions of slots can be
searched cheaply: score against each half, combine, and
only the top-k slots are read. Only a few slots activate
per token, so you add parameters without adding FLOPs —
memory capacity becomes (nearly) free at inference. The
values in the slots are learned like any other weight.
Conceptually it is a sparse MoE where the "experts" are
single key-value pairs and the router is a nearest-key
lookup.

## Why it could beat a transformer
- It is the clearest published evidence that explicit
  memory inside the network beats dense compute at matched
  cost. Meta FAIR scaled it to 128B memory parameters
  against backbones up to 8B, pretrained to 1 trillion
  tokens: memory-augmented models outperform dense models
  with more than twice the compute budget, and beat MoE
  models matched for both compute and parameters. Gains
  are especially large on factual tasks — over 100% on
  NaturalQuestions and TriviaQA. (Berges et al., Meta FAIR,
  arXiv:2412.09764, ICML 2025. Code:
  github.com/facebookresearch/memory.)
- At toy scale the mechanism maps directly onto MQAR: a
  key-value pair in the table is literally an association.
  If the model learns to store pairs in slots and retrieve
  them by key, MQAR becomes a lookup instead of a
  compression problem — the exact failure mode of every
  recurrent model in phase 1.
- It is also the cheapest candidate to combine with what
  already works: it replaces an FFN, so it can sit inside
  the transformer that already wins recall, or inside a
  DeltaNet layer, without changing the sequence mixer at
  all. Two architectures for the price of one experiment.
- Follow-ups keep the line alive: UltraMemV2 (arXiv:
  2508.18756) redesigns value processing to put memory in
  every block, and PEER (arXiv:2407.04153) bridges memory
  layers and MoE with a million rank-one experts.

## What it would fail at
- The published gains are concentrated on factual /
  knowledge tasks, not sequential recall. A lookup table
  is good at "what is the capital of X", and MQAR is
  in-context associations that change every sequence — the
  table is trained weights, not a per-sequence write. It
  may simply not help MQAR at all, because the associations
  to recall are not in the weights, they are in the
  current sequence. That is the central risk, and it is
  why this is ranked fifth, not first.
- At toy scale the table is tiny (a few thousand slots) and
  the vocab is tiny (64), so the model may just memorise
  the task distribution in the table and the result will
  not mean anything about the mechanism. The falsifier has
  to use held-out key-value combinations.
- One independent write-up of the repo reports the sweet
  spot is about 3 memory layers, with performance degrading
  as more FFN layers are replaced (dense capacity matters
  too). Replacing every FFN is expected to hurt.
- Training a sparse lookup is finicky: dead slots that
  never get selected, key collapse where a few slots win
  everything, and the top-k selection is non-differentiable
  (needs a straight-through or soft approximation).

## What would falsify it (a test that could kill it)
- MQAR with held-out key-value pairs (pairs never seen in
  training, so the table cannot have memorised them): if
  it does not beat the plain transformer (46.7%), kill it
  for recall — the table is not storing in-context
  associations.
- Char-LM: if perplexity is not at least as good as the
  plain transformer (9.96), it added parameters for
  nothing at this scale. (Note the honest asymmetry: the
  paper's win is on factual QA, which Tiny Shakespeare
  does not test, so a char-LM loss is weaker evidence
  against it than an MQAR loss.)
- Slot diagnostics: if fewer than ~10% of slots are ever
  selected, or one slot wins nearly every lookup, the
  mechanism collapsed and the result is uninterpretable.
  Log slot usage.

## Prototype plan
- prototypes/torch_lab/models.py: MemoryLayer replacing
  the FFN in one of the two transformer layers (not both —
  keep one dense FFN, per the ~3-layer sweet-spot lesson
  scaled down). d=64. Product keys: two codebooks of 64
  keys each (64x64 = 4096 slots), values of dim 64, top-k=8
  slots read per token, scores by dot product with a
  query projection of the hidden state. Values combined
  by softmax over the top-k scores.
- Tasks: MQAR (2000 steps) with held-out pairs in eval,
  then char-LM, then copy. Switch probe: expect little —
  the table is static weights, so a rule change should not
  be helped; if it is helped, that is surprising and worth
  noting.
- Log: slot usage histogram, top-1 slot share, and
  whether the same slots fire for the same keys across
  sequences (that would be genuine key-based storage).

## Sources
- Berges et al., "Memory Layers at Scale", Meta FAIR,
  arXiv:2412.09764, ICML 2025. Code:
  github.com/facebookresearch/memory (built on Meta Lingua;
  note the repo is CC-BY-NC — fine for research here).
- Lample et al., "Large Memory Layers with Product Keys",
  2019, arXiv:1906.00300 (the original product-key
  formulation).
- Follow-ups: UltraMemV2, arXiv:2508.18756; PEER,
  arXiv:2407.04153.

## Result (matrix8, Sun Nov 15, 2026 — seed 0, d=64)

| Task | PKM | Transformer | Slot usage | Top-1 share |
|------|-----|-------------|-----------|-------------|
| MQAR 2000 | 46.3% (loss 2.08, 210s, 212k params) | 46.7% | 22.4% | 19.9% |
| Copy 1500 | 77.7% (loss 0.65, 308s, 206k) | 80.3% | 21.1% | 27.2% |
| Char-LM 1500 | 10.19 ppl (31.6% next-char, 620s, 213k) | 9.96 | 30.4% | 27.7% |
| Switch 2000 | 24.4% (loss 2.47, 203s, 212k) | 48.6% | 17.5% | 25.0% |

Source files: `results/torch-pkm-{mqar,copy,charlm,switch}.json`.

**Verdict: KILLED for recall and LM at this scale — but the
mechanism itself is healthy.** MQAR 46.3% does not beat the plain
transformer (46.7%), so per its own falsifier it is killed for
recall; char-LM 10.19 is worse than the transformer (9.96), so it
added ~100k parameters for nothing. Copy 77.7% is close to the
transformer (80.3%) but below it, and switch 24.4% is as expected
for a static table. The important diagnostic: slot usage is
17.5–30.4% (well above the ~10% collapse threshold) and top-1
share is 19.9–27.7% (no single slot wins everything), so the table
did not collapse — it is being used, it just does not store
in-context associations, exactly as the "What it would fail at"
section predicted: the associations to recall live in the current
sequence, not in trained weights. A lookup table cannot help MQAR
by construction here. The paper's win is on factual QA, which no
task here tests, so this is a narrow kill: dead for in-context
recall at toy scale, not disproven for knowledge tasks.
