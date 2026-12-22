# Candidate 01 — Surprise-Gated Delta Memory

## Name
Surprise-Gated Delta Memory

## Core mechanism (in plain words)
A delta-rule state (like Gated DeltaNet) whose write strength is
driven by the model's own prediction error, not by a learned gate
on the input. At each step a tiny predictor tries to predict the
current token from the previous state output. If the prediction is
good, the token is mostly predictable, so the state barely changes.
If the prediction is bad — the token surprised the model — the
write gate opens wide and the correction is written hard. The
state therefore stores what was *unpredicted*, which is exactly
the information that cannot be regenerated later.

## Why it could beat a transformer
- On structured text, most tokens are predictable, so a small state
  covers a very long context: the pigeonhole limit binds on bits
  stored, and predictable bits need not be stored.
- On MQAR, every key-value binding is novel (high surprise), so
  bindings get written at full strength, while filler and repeated
  structure do not wash them out. This is the exact failure mode of
  plain delta-rule memory under distractors.
- It is a small change to a proven mechanism, so it keeps Gated
  DeltaNet's efficiency (O(T), O(1) state) while changing *what*
  gets stored.

## What it would fail at
- Random strings (copy task): everything is surprise, so the gate
  saturates open and it degenerates to plain DeltaNet. No win there,
  and the predictor overhead is pure cost.
- If the surprise signal is noisy, the gate writes noise.

## What would falsify it
- MQAR with distractor filler between pairs and queries: if it does
  not beat plain DeltaNet at the same size, the surprise gate adds
  nothing. Kill it.
- If the write rate does not drop well below 100% on structured
  text (char-LM) while keeping accuracy, the gate is decoration.
- If it is worse than DeltaNet on plain MQAR (no distractors), the
  surprise computation is hurting the write.

## Prototype plan
- prototypes/torch_lab/models.py: SurpriseDeltaLayer. d=64, dk=dv=32.
- Tasks: MQAR (2000 steps), copy (1500), parity (1000), char-LM.
- Baselines at same size: transformer, deltanet, hybrid31.

## Result (fill in only after running it)
- MQAR, 2000 steps, lr 5e-4: NaN loss, 1.8% accuracy (chance) — diverged.
  Also NaN at lr 2e-3, and NaN on parity (1000 steps). Three
  divergences at two learning rates.
- Verdict: KILLED as implemented. The surprise gate is unbounded
  (MSE surprise -> sigmoid saturates at beta=1 -> delta write
  oscillates and the state blows up). A bounded variant (cap beta,
  normalise surprise) was not tested; it is noted as a possible
  follow-up, not a result.
- Files: results/torch-surprise_delta-mqar.json (x2), torch-surprise_delta-parity.json.
