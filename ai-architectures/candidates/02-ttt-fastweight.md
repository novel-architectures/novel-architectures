# Candidate 02 — Two-Timescale Fast-Weight Memory (TTT consolidation)

## Name
Two-Timescale Fast-Weight Memory

## Core mechanism (in plain words)
Two memories instead of one. A *fast* weight matrix is updated by
gradient steps on a reconstruction loss over each chunk of tokens
(test-time training: the model learns the chunk as it reads it).
Every chunk, the fast weight is blended into a *slow* delta-rule
state (consolidation, like sleep), and the fast weight is then
re-anchored halfway toward the slow state. The fast weight handles
the current chunk sharply; the slow state keeps what survived
consolidation. This is Titans' test-time memory plus an explicit
consolidation step, and the delta rule plus a gradient fast weight
in one layer.

## Why it could beat a transformer
- The fast weight can hold a chunk exactly (it was gradient-fitted
  to it), so short-range recall is sharp; the slow state gives
  long-range persistence without the fast weight growing.
- Consolidation is a forgetting mechanism by usefulness, not by
  time: what the fast weight keeps re-learning gets consolidated;
  what it does not gets dropped.
- It is a step toward the recursive self-improvement theme: the
  model's weights change as it reads, and the consolidation rule
  decides what becomes permanent.

## What it would fail at
- Gradient steps per chunk cost compute and can be unstable; the
  learned inner learning rate can collapse to ~0 (then it is just
  a slow delta state) or explode.
- If consolidation blends too aggressively, the slow state is a
  blur of everything and recall is worse than plain DeltaNet.

## What would falsify it
- MQAR: if it does not beat plain DeltaNet at the same size, the
  inner loop adds cost for no recall. Kill it.
- If the learned inner learning rate collapses to near zero in
  training (log it), the model voted with its gradients that the
  fast weight is useless. Kill it.
- If it is unstable (loss spikes, NaNs) at toy scale, it will not
  survive frontier scale.

## Prototype plan
- prototypes/torch_lab/models.py: TTTFastWeightLayer. d=64, dk=dv=32,
  chunk 16, learned inner lr.
- Tasks: MQAR (2000 steps), parity (1000). Char-LM if time.

## Result (fill in only after running it)
- MQAR, 2000 steps: 14.2% accuracy (eval loss 3.22), vs transformer
  46.7% and deltanet 12.0%. Learns, slightly above plain DeltaNet,
  far below the transformer. Parity: 48.3% (chance).
- Verdict: NOT a win at this scale. The fast-weight inner loop adds
  cost (still fast: 166s for 2000 steps) for ~2 points over DeltaNet
  on MQAR and nothing on parity. Not killed outright — the mechanism
  works and is stable — but it does not beat the baselines, so it
  drops out of the shortlist.
- Files: results/torch-ttt_fastweight-mqar.json, torch-ttt_fastweight-parity.json.
