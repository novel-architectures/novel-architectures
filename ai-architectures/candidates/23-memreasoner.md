# Candidate 23 — MemReasoner (temporal memory + iterative read)

## Name
MemReasoner

## Core mechanism (in plain words)
A memory that knows what order things happened in, plus a
reader that hops through it. The context is encoded into a
latent episodic memory (one slot per segment/fact). A
bidirectional GRU over the memory slots learns the relative
temporal order of the facts — which fact came before which.
Then, instead of the decoder attending to the whole memory
once, a query vector reads the memory, updates itself from
what it read, and reads again — two or three hops — so the
second hop can use the result of the first. The decoder only
ever sees the final readout. The point is multi-hop reasoning
in a haystack: to answer "a -> b -> c" you first have to find
a->b, then use b to find b->c, and the order of the facts in
the context is what makes the chain findable.

## Why it could beat a transformer
- It is built for the one thing our probes have never
  measured: chaining. MQAR is one hop (key -> value); the
  switch probe is one rule flip. MemReasoner is the only
  candidate in this run whose paper tests exactly a 2-hop
  chain: Das et al. train on synthetic single- and two-hop
  reasoning-in-a-haystack tasks (bAbI-style and variable
  tracking) and report strong generalisation to long
  distractor text and to changed target answers in the test
  set, with none-to-weak supporting-fact supervision
  (arXiv:2503.07903, 10 Mar 2025). A transformer can in
  principle do 2-hop in one forward pass, but it has to do
  both hops in the same attention step; MemReasoner gets a
  second read conditioned on the first.
- It is a different memory primitive from everything dead
  or alive here: not a state vector (DeltaNet), not a static
  table (PKM, killed because in-context associations don't
  live in trained weights), not a fast-weight matrix (TTT),
  not recursion (TRM). It is an ordered episodic store plus
  an iterative query. PKM's kill actually motivates it: the
  associations here live in the current sequence, in a
  memory written at test time from the context — which is
  exactly what PKM lacked.
- The temporal-order trick is cheap at toy scale: a small
  GRU over 8-16 memory slots, not a second transformer.

## What it would fail at
- The paper's headline needs the temporal-order signal to
  be learnable from the data. In our MQAR-style probes the
  pairs are in random order and order carries no
  information — the GRU would have nothing to learn, and
  the whole mechanism could collapse to a single-hop
  attention (like the skip-LM gate collapsing to a 2.8%
  skip rate, or RLT's feedback staying near its init on
  parity). The 2-hop probe has to be built so that order
  matters, or the test is unfair to the mechanism.
- It is a 1.4B-parameter paper (MemReasoner-1.4B in the
  bAbI table) built on a Larimar backbone with a pretrained
  encoder/decoder. At d=64 with no pretraining, the encoder
  may never produce memory slots worth hopping over.
- Expect it to be bad at char-LM and at plain MQAR-8: it is
  a reasoning specialist, and its decoder sees only the
  final readout, which throws away information a plain
  transformer keeps.

## What would falsify it (a test that could kill it)
- 2-hop MQAR (new probe — pairs a->b and b->c in the same
  context, query a, answer c, chance 1.6%): if MemReasoner
  does not beat the transformer head-to-head on 2-hop, kill
  it — chaining is its entire claim, and a loss there means
  the iterative read buys nothing at this scale. Absolute
  floor: 2-hop under 40% is a kill even if the transformer
  is worse.
- Order ablation: shuffle the fact order in the 2-hop probe
  at eval time. If accuracy does not drop when the order is
  destroyed, the temporal-order mechanism is not doing the
  work — the win (if any) came from something else, and
  the candidate's story is wrong even if its number is
  good. Report both numbers.
- MQAR-8 control: if it is below plain TTT (14.2%), the
  memory is actively harmful on one-hop retrieval — kill it.

## Prototype plan
- prototypes/torch_lab/models.py: MemReasonerLayer —
  segment the input into 8 slots (one per key-value pair
  region, or fixed 8-token segments); encode each slot to a
  memory vector (mean-pool + linear); a small bidirectional
  GRU (hidden d/2 each way) over the slot sequence gives
  order-aware memory; iterative read: query vector q (from
  the query tokens) reads the memory with attention, q =
  q + read, repeat 2 hops, output the final readout to the
  decoder head. build_model "memreasoner" — SequenceModel
  (vocab, d, [MemReasonerLayer(d), Block(d,
  CausalAttention(d))], "memreasoner"), ~110k params.
  Log the hop-1 vs hop-2 read entropy (if hop 2 reads the
  same slot as hop 1, the iteration is doing nothing).
- prototypes/torch_lab/tasks.py: add batch_multihop()
  (shared with candidate 22 — build it once): sample
  chains a->b, b->c with distinct tokens, present both
  pairs, query a, answer c; also a shuffled-order eval
  variant via a flag. Task "multihop", VOCAB 64.
  train.py: add "multihop" to DEFAULT_STEPS (2000).
- Tasks: multihop (2000, headline), mqar (2000, control),
  switch (2000). Baselines in the same matrix: transformer
  and trm_attn on multihop (no published numbers yet).
- Run in matrix12 (after matrix11 finishes — never two
  trainings at once).

## Sources
- Das, Ko, Dai, Kollias, Chaudhury & Lozano, "Can
  Memory-Augmented Language Models Generalize on
  Reasoning-in-a-Haystack Tasks?", arXiv:2503.07903,
  submitted 10 Mar 2025. Abstract: MemReasoner, memory
  learns the relative order of facts in context and enables
  hopping over them, decoder selectively attends to memory;
  strong generalisation on single- and two-hop tasks with
  none-to-weak supporting-fact supervision.
- Larimar (Das et al., arXiv:2403.11901), the episodic-
  memory backbone MemReasoner builds on.

## Result (fill in only after running it)
