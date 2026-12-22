# Candidate 04 — Sorted-Key Memory (SKM)

Source: divergent brainstorm, candidates/brainstorm-divergent.md §1.
Ranked #1 there: the most direct attack on the recall limit, and the
most falsifiable.

## Name
Sorted-Key Memory

## Core mechanism (in plain words)
Do not scan memory and do not hash it. Keep it sorted. Each token
gets a learned scalar sort key. New tokens are inserted into a
sorted buffer in key order, like inserting a card into a sorted
hand. To recall, do a differentiable binary search: repeatedly
compare the query key to the middle item and go left or right.
Retrieval is a walk down an ordered structure, not a weighted
average over the whole past — so similar keys do not smear together
the way they do in a flat associative matrix.

## Why it could beat a transformer
- Lookup cost grows with log of context, not linearly, and the
  comparison is exact-ish rather than a soft average.
- Memory size is the buffer, not a fixed d×d matrix: adding context
  adds slots, not crosstalk. This is the one idea in this run that
  attacks the Jelassi pigeonhole limit structurally instead of
  pushing the cliff further out.
- Copy-with-delay becomes "find the key, read its neighbour".

## What it would fail at
- If the learned sort key collapses (all tokens get near-identical
  keys), the buffer is effectively unsorted and it is just a queue
  with extra steps.
- Adversarially close keys / many similar keys could break the
  binary search.

## What would falsify it
- MQAR: if SKM does not beat the DeltaNet baseline at the same d
  as the number of key-value pairs grows, the sorted structure is
  not buying exactness. Kill it.
- Copy-with-delay: if it cannot retrieve a token inserted many
  steps ago where a plain transformer still can, insertion is
  destroying order or the search is not learning to bisect.

## Prototype plan
- New model in prototypes/torch_lab/models.py: buffer of N=64 slots
  (key scalar, value vector d=64), soft binary search over ~log2(N)
  steps with annealed temperature, return found slot ± 1 neighbour.
- Tasks: MQAR (vary pairs 8 -> 32), copy.
- Baselines: deltanet, transformer at same d.

## Result (fill in only after running it)
- MQAR, 2000 steps: 7.4% accuracy (eval loss 3.95), vs transformer
  46.7%, deltanet 12.0%, ttt 14.2%. The sorted-key memory learned
  almost nothing; the sort key evidently did not learn a usable
  ordering, or the soft bisection is too weak a signal at this scale.
- Verdict: KILLED as implemented. The idea's core claim (exact,
  log-time lookup beats flat-matrix smearing) did not show up at
  all. A harder variant (supervised sort keys, exact discrete
  search) was not tested.
- Files: results/torch-skm-mqar.json.
