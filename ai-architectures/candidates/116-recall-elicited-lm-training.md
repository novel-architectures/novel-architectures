# Candidate 116 — Recall-elicited LM training (objective, not a mechanism)

## Name
Recall-elicited LM training: teach the recall capacity the model
already has instead of changing the fast-weight update.

## Core mechanism (in plain words)
Two published Nov 2026 findings, both orthogonal to the TTT inner
loop (every inner-loop change tried so far has tied on LM):
- LimeTree (Fink, arXiv:2611.30934, Nov 23, 2026) integrates
  synthetic KV-retrieval tasks directly into standard LM training
  and holds 100% KV retrieval while keeping LM perplexity.
- Lindqvist & Orvieto (arXiv:2611.32969, Nov 24, 2026) show linear
  models have large underutilised recall capacity that standard LM
  training does not elicit; in-context sentence repetition and
  context-sensitive loss reweighting narrow the recall gap to the
  softmax baseline without changing architecture, token budget, or
  steps, at a slight cost to general LM.

Transfer to comp101, two variants (build the cheap one first):
- (b) Copy-token reweighting: in the charlm trainer, upweight the
  CE on tokens that already appeared earlier in the same sequence
  (copy/repeat tokens — the positions where recall, not local
  statistics, determines the answer). `masked_ce` in train.py has
  no per-token weights, so this needs a small weighted-CE variant
  (a few lines) plus a `--copy-reweight <w>` flag.
- (a) MQAR-aux: mix synthetic KV-recall batches (the existing
  batch_mqar2_distinct task) into charlm training as an auxiliary
  loss, LM loss + lambda * MQAR loss. Needs a trainer change
  (interleave MQAR batches in train_comp85_charlm.py or a small
  new trainer); build only if (b) shows anything.

## Why it could beat a transformer
The recall axis just showed the model CAN recall (128-pair distinct
99.95% at 200 steps; the joint sweep is the live comparator) while
LM sits at 3.828 — the capacity is there, the LM objective does
not reward using it. Both papers say the same thing from the
other side: recall is elicited by the training signal, not by a
better update rule. If the LM loss is reweighted toward the
positions where recall matters, the fast weight + lattice may get
trained to store instead of to smooth. Zero new parameters in
variant (b); variant (a) adds no parameters either.

## What it would fail at
The LM screen has killed 14 legs; a loss reweighting is the same
kind of small nudge and may just move loss around (Lindqvist &
Orvieto report a slight cost to general LM). Variant (b) only
reweights ~a fraction of tokens, so the effect may be too small
to move val ppl past 3.828. Variant (a) risks the aux loss
diluting the LM objective the way MTP did. And a recall win that
costs LM is not a win — the LM bar still stands separately.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock, variant (b) first. True
perblock control: val 8.249 (seed 0) / 8.281 (seed 1), mean 8.265.
Advance to a GPU proof test ONLY if the two-seed mean clearly
beats 8.265 (gap well beyond seed noise ~±0.08). A tie closes
the leg. Secondary readout (if it advances): the joint MQAR sweep
of the proof checkpoint — needs a small checkpoint-eval hook,
since the charlm trainer never evals MQAR; build it with the
proof, not before.

## Prototype plan
1. Variant (b): weighted-CE helper + `--copy-reweight` flag in
   train_comp85_charlm.py; copy mask = token appeared in the
   previous 64 tokens of the same sequence (cheap, exact).
2. CPU screen seeds 0/1, then GPU proof (d=128, 1500 steps, lr
   probe first) only on a clear screen win.
3. Variant (a) only if (b) moves the screen at all.

## Result (fill in only after running it)
Not run yet. Filed Nov 28 2026 by the recall worker after the
distinct-MQAR axis saturated (128-pair 99.95% at 200 steps) and
the joint-sweep pivot launched.
