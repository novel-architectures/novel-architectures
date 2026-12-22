# Candidate 286 — Slot-competitive delta write (hard addressing inside the state)

> Design Dec 16, 2026. Thomas: novelty first, new memory
> rules not 263 tweaks. Queued NOT launched, after 280/284/285.
> 281 surprise / 282 timescale / 283 erase all killed:
> soft gates and partitions earn nothing. This changes
> WHERE a write lands, hard.

## Hypothesis
Plain 263 writes every token into the full dk=32 key space,
so associations interfere everywhere. Split each head's key
space into 4 slots of 8 dims. Each token hard-routes to ONE
slot (argmax over learned slot prototypes of k·p_s, straight-
through gradient to prototypes); the delta write uses the
slot-masked key k' = k ⊙ mask_s, read q unmasked. Writes in
different slots cannot overwrite each other; interference is
confined within a slot. Beats plain 263 by >0.05 val at
matched 3000 steps d255, params +4*32 prototypes/head/block
(~4.6k, trim width to match 1,876,593 within 0.5%).

## Why novel / not closed
Not a gate on write strength (281, killed) and not a decay
partition (282, killed): hard discrete addressing of the
matrix state itself, winner-take-all. Slot usage entropy is
the mechanism diagnostic — collapse to one slot = failure,
reported, not rescued.

## Arms / gates
- (b) slot-competitive delta; (c) DECISIVE plain 263;
  (d) random-slot control: same slot sizes, token assigned a
  uniformly random slot (matched write sparsity, no content
  addressing — content routing must matter).
- Masked keys keep chunk16 triangular form (mask k rows);
  equiv vs loop form asserted. Lr probes 600 exact schedule,
  timing guard first, leak/grad gates (prototype grad nonzero
  via straight-through; masked-out key dims grad exactly 0
  on the write path).
- PASS (c)-(b) >0.05 AND (d)-(b) >0.02. Else axis closed,
  no slot-count sweep.
- Est ~2.3h; Kaggle post-refresh Dec 19 or AWS under $200 cap.
