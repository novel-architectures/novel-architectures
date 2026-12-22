# Candidate 05 — Stack + Counter Machine (SCM)

Source: divergent brainstorm, candidates/brainstorm-divergent.md §2.
Ranked #2 there: the cleanest reasoning test in the set.

## Name
Stack + Counter Machine

## Core mechanism (in plain words)
Give the model an explicit stack and a few explicit counters — the
things a pushdown automaton has and a transformer has to fake.
At each step the network decides push / pop / no-op, what to push,
and whether to increment, decrement or reset each counter. Reading
is popping or peeking at the top of the stack, not attending to the
past. The stack holds vectors; the counters hold scalars that can
track parity, depth and counts exactly.

## Why it could beat a transformer
- Parity, nested brackets, reversal and copy are stack/counter
  problems. Transformers learn them approximately and fail when
  sequences get longer than training. A real stack generalises by
  construction if the push/pop controller generalises.
- State is tiny and interpretable: stack depth + 2-4 scalars, vs a
  d×d matrix that has to encode the same bookkeeping implicitly.
- Reasoning becomes state transitions, not pattern matching over a
  long context window.

## What it would fail at
- If the controller does not learn a real counter and instead
  memorises length-specific behaviour, length generalisation fails.
- If the model learns to ignore the stack and use the residual
  stream instead (ablation check: remove the stack, performance
  should drop), the stack is decoration.

## What would falsify it
- Parity trained on lengths up to 16, tested on 32-64: if SCM
  does not generalise to longer lengths better than the
  transformer baseline, kill it.
- Reversed copy / nested brackets: if push/pop accuracy collapses
  once the stack is deeper than a few items, kill it.

## Prototype plan
- New model in prototypes/torch_lab/models.py: stack of vectors
  (max depth 32), 2 scalar counters, controller MLP outputting
  push/pop/no-op and counter deltas (soft during training).
- Tasks: parity with length generalisation (train <=16, test 32/64),
  reversed copy.
- Baselines: transformer, deltanet.

## Result (fill in only after running it)
- Parity (length 32), 1000 steps: 48.6% — chance.
- Parity length-generalisation (train <=16, 1500 steps): 51.9% at
  length 16, 52.0% at 24, 48.6% at 32, 47.5% at 48, 48.4% at 64 —
  chance at every length, including the training length. The soft
  stack controller did not learn a real counter; identical numbers
  to the transformer baseline suggest both models just predict a
  constant class.
- Verdict: KILLED as implemented. The falsification test was the
  point of this candidate, and it failed it outright.
- Files: results/torch-scm-parity.json, results/parity-gen-scm.json,
  results/parity-gen-transformer.json.
