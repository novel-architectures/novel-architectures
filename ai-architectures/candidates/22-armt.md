# Candidate 22 — ARMT (Associative Recurrent Memory Transformer)

## Name
ARMT — Associative Recurrent Memory Transformer

## Core mechanism (in plain words)
Split the sequence into segments. Inside a segment, ordinary
self-attention does the local work. Across segments, each layer
keeps its own associative memory matrix — a key-value store
built from the segment's tokens by an outer-product (delta-style)
update — and passes it forward to the next segment. The memory
is associative, not a compressed state vector: a query key reads
out the value that was stored under a matching key, like a
dictionary, and different layers hold different memories in
parallel. This is RMT (recurrent memory tokens carried across
segments) with the memory tokens replaced by a proper
associative matrix. The memory size grows with the number of
segments, not with the parameter count.

## Why it could beat a transformer
- It is the one memory architecture in the literature whose
  headline result is exactly our task family: associative
  retrieval. Rodkin et al. report ARMT answering single-fact
  questions over 50 million tokens at 79.9% accuracy, trained
  on only 16k tokens, and beating RMT and Mamba on associative
  retrieval and on BABILong (arXiv:2407.04841, Jul 2024).
  Nothing else we have tested was built for associative
  retrieval this directly — DeltaNet compresses, PKM looks up
  a static table, DNC (candidate 15, still unbuilt) is the
  only close cousin, and DNC's controller has to learn
  addressing from scratch while ARMT's memory update is a
  direct associative write.
- It attacks the exact place our current best stack saturates:
  MQAR-8 is at 86.5% for trm_attn and copy at 96.6%, so the
  8-pair probe is nearly played out. ARMT's claim is that
  retrieval does not degrade as the store grows, so the
  discriminating test is MQAR-16 (16 pairs, 16 queries) and
  the new 2-hop probe — places where a fixed-size state and a
  recursed latent both have to work harder.
- It is cheap to prototype here: the segment recurrence is
  just a carried matrix, and the per-segment attention is the
  CausalAttention we already have. No new optimizer, no
  energy descent, no hierarchy.

## What it would fail at
- The associative matrix is still a fixed-size (dk x dv)
  store per layer — it is a dictionary with a finite number
  of slots, and 16 random key-value pairs in d=64 may
  collide just like DeltaNet's state did (DeltaNet: 12.0%
  MQAR). The paper's 50M-token result is at GPT-2 scale
  (137M params); at 100k params the matrix may be too small
  to hold even 8 pairs cleanly.
- Segment boundaries are arbitrary: a key and its value can
  land in different segments, and the cross-segment write
  has to carry the association. If the write gate never
  learns to store pairs (like the sorted-key memory, whose
  sort key never learned), the whole thing is a transformer
  with extra dead weight.
- Expect it to be mediocre at char-LM: the paper has no LM
  result of note, and like every memory model here it is a
  retrieval specialist. Judge it on recall, not perplexity.

## What would falsify it (a test that could kill it)
- MQAR-16 (16 pairs, 16 queries, 2000 steps, new probe —
  see survey/landscape-phase7.md): if ARMT does not beat the
  transformer head-to-head on MQAR-16, kill it — its whole
  claim is retrieval that scales with the store, and a loss
  at 16 pairs means the associative matrix buys nothing over
  attention at this scale. Absolute floor: MQAR-16 under 40%
  is a kill even if the transformer is worse, because 40% is
  barely above the 8-pair transformer baseline on a harder
  task.
- MQAR-8: if it does not beat plain TRM (56.7%), the
  mechanism is not even competitive on the easy probe —
  kill it.
- 2-hop MQAR (new probe): if it does not beat the
  transformer, the segment memory is not chaining
  associations — demote it to a one-hop specialist, not a
  reasoning memory.

## Prototype plan
- prototypes/torch_lab/models.py: ARMTLayer(nn.Module) — per
  layer, an associative matrix A (dk=32 x dv=32, zero-init
  per sequence); segment the input into chunks of 16 tokens;
  within a segment, CausalAttention over the segment plus a
  read from A (query = current token's key projection);
  after each segment, update A with a delta-rule write from
  the segment's keys/values. build_model "armt" —
  SequenceModel(vocab, d, [Block(d, ARMTLayer(d)), Block(d,
  ARMTLayer(d))], "armt"), 2 layers, ~110k params.
  Log the read/write weight entropy per segment (sharp =
  learned addressing, diffuse = guessing), same diagnostic
  as the DNC file calls for.
- prototypes/torch_lab/tasks.py: batch_mqar2 already takes
  n_pairs — add task "mqar16" to get_batch() calling
  batch_mqar2(batch, n_pairs=16, n_queries=16, seed=seed)
  and a VOCAB["mqar16"] = 64 entry; add batch_multihop()
  (2-hop: pairs a->b, b->c, query a, answer c) as task
  "multihop", VOCAB 64. train.py: add "mqar16" and
  "multihop" to DEFAULT_STEPS (2000 each).
- Tasks: mqar16 (2000), mqar (2000, control), multihop
  (2000), copy (1500), switch (2000). Char-LM last, low
  expectations. Baselines to run in the same matrix:
  transformer and trm_attn on mqar16 and multihop, since
  neither has a published number on the new probes.
- Run in matrix12 (after matrix11 finishes — never two
  trainings at once).

## Sources
- Rodkin, Kuratov, Bulatov & Burtsev, "Associative
  Recurrent Memory Transformer", arXiv:2407.04841,
  submitted Jul 2024 (ICML 2024 Next Generation of Sequence
  Modeling Architectures workshop). Abstract: segment-level
  recurrence + layerwise associative memory; 79.9% single-
  fact QA over 50M tokens, trained on 16k tokens only;
  beats RMT and Mamba on associative retrieval and BABILong.
- RMT (Bulatov et al. 2022), the segment-recurrence base
  ARMT extends; BABILong (Kuratov et al. 2024,
  arXiv:2406.10149), the benchmark the paper is measured on.

## Result (fill in only after running it)
