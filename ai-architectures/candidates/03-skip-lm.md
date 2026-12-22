# Candidate 03 — Surprise-Skip Adaptive Compute

## Name
Surprise-Skip Adaptive Compute

## Core mechanism (in plain words)
Not a new memory — a new compute rule. A per-token router decides
whether a token goes through the heavy second mixer layer or skips
it, based on how predictable the token is (distance from the
previous token's embedding as a cheap surprise proxy). Predictable
tokens are cheap; only surprising tokens pay for full compute.
The claim is efficiency, not recall: same loss for less compute.

## Why it could beat a transformer
- Most tokens in real text are predictable from local context.
  Skipping the heavy layer for them saves a large fraction of
  FLOPs with little loss, which is a different axis from memory.
- It composes with any mixer: the skip rule sits on top of
  attention, DeltaNet, or anything else.

## What it would fail at
- On random / high-entropy text nothing is predictable, so the
  skip rate collapses to ~0 and it is just a transformer with a
  router tax.
- If the router learns to skip the tokens that matter (the ones
  the loss actually depends on), loss goes up instead of down.

## What would falsify it
- Char-LM: if it cannot hold validation perplexity within ~5% of
  the plain transformer while skipping at least 25% of tokens,
  the router is not saving anything worth having. Kill it.
- If the skip rate collapses to ~0% or the threshold never moves,
  the mechanism is inert.

## Prototype plan
- prototypes/torch_lab/models.py: SkipLayer wrapping a mixer.
- Task: char-LM only (1500 steps), vs transformer baseline.

## Result (fill in only after running it)
- Pending — to run after the MQAR/copy/parity matrix.
