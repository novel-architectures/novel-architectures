# Candidate 36 — Stack + Counter Machine (SCM)

## Name
Stack + Counter Machine (explicit LIFO stack + scalar counters — the model gets the machinery of a pushdown automaton instead of faking it with attention)

## Core mechanism (in plain words)
Every candidate so far stores the past as vectors in a matrix, a buffer, or a set of weights — and then has to learn, implicitly, how to count and how to nest. This one stops faking it. The model gets an explicit stack (a last-in-first-out pile of vectors) and two or three explicit scalar counters, the exact machinery a pushdown automaton has. At each step a tiny controller decides push / pop / no-op, what to push, and whether to increment, decrement, or reset each counter. Reading is peeking at the top of the stack, not attending over the past. Parity becomes "flip the counter each time you see a 1" — a single scalar doing exactly the job, instead of a whole recurrent state that has to learn to carry one bit perfectly for 32 steps.

## Why it could beat a transformer
- Parity, nested brackets, reversal, and copy are stack/counter problems by nature. Transformers learn them approximately and fail when the sequence gets longer than training. A real stack generalises by construction if the push/pop controller generalises — train on length 16, test on 32 and 64, and the counter does not care how long the string is.
- State is tiny and interpretable: stack depth plus 2–3 scalars, versus a d×d matrix that has to encode the same bookkeeping implicitly and smears it across everything else.
- It is the third genuinely different parity mechanism in the batch, after 33's global consistency (killed — refinement hurt) and 34's self-modification (killed — retrieval never learned). Both of those failed on retrieval-adjacent machinery; SCM attacks parity with a counter, not with retrieval at all. If parity falls to a counter, the lesson is that the task was never a retrieval problem.
- Copy-with-delay becomes push-then-pop: push each token, pop in reverse order for reversed copy, or peek for delayed copy. The stack is the delay line, no attention needed.

## What it would fail at
- The controller may never learn clean discrete ops from task loss alone. Push/pop/no-op is a hard choice; if the controller hedges (soft push + soft pop every step), the stack becomes a blurry queue and nothing generalises. This is the first diagnostic: if push/pop entropy stays high after training, the machine never switched on.
- The model may learn to ignore the stack entirely and solve short sequences through the residual stream — then length generalisation collapses and the stack is decoration. The stack ablation is the test for this, and it is mandatory.
- Counters can saturate or drift: a counter incremented by a soft gate (tanh output near 1) accumulates small errors over 32 steps and lands at 31.7 instead of 32. The parity read must be robust to that — read the counter mod 2 through a periodic readout, not the raw scalar.
- MQAR is probably not its headline: a stack is LIFO, but MQAR retrieval is random-access by key. Expect MQAR at or below the flat transformer. That is fine — its claim is parity and length generalisation, not recall. Judge it on its own falsifier, not on MQAR.

## What would falsify it (a test that could kill it)
- Parity length generalisation (headline, mandatory): train on lengths up to 16, test on 32 and 64. Bar: above chance (50%) at len 32, where everything so far sits at chance (33: 51.4%, 34: 48.6%). If SCM is at chance on len-32 parity after training on len-16, the controller did not learn a real counter — kill it.
- Parity at training length is not enough: if it solves len 16 but fails len 32, that is memorised length-specific behaviour, not a counter — kill it.
- Copy / reversed copy: push-then-pop must beat the flat transformer on reversed copy at a delay where the transformer still works. If push/pop accuracy collapses once the stack is deeper than a few items, the stack does not scale — kill it.
- Stack ablation (mandatory): same architecture with the stack read replaced by zeros (counters kept). If performance barely drops, the stack is decoration and the residual stream did the work — kill it.
- Counter ablation (mandatory): freeze the counters at zero. If parity stays solved, the counter was not doing the counting — kill the parity claim, whatever else it does.
- MQAR (secondary, record it, do not hide it): if it is below the flat transformer (46.7%) that is expected for a LIFO store — note it, do not kill on it. Only kill on the parity and ablation tests above.

## Prototype plan
- New file prototypes/torch_lab/scm.py:
  `SCMLayer(nn.Module)` — state is a stack S (list of vectors, max depth 32, pushed item d=16 to keep it cheap, or d=64 in a variant) plus counters c = [c1, c2] scalars, initialised 0. No d×d matrix, no attention over the past.
  - Update (per token x_t): controller — tiny MLP on x_t + top-of-stack — outputs: a_push, a_pop, a_noop (softmax over 3), push_vec = W_p x_t, dc per counter in {−1, 0, +1} via a soft gate during training (tanh, hardened at test), plus a learned reset gate per counter.
  - Read (per query): top = S[-1] if the stack is non-empty else a zero vector; read = concat(top, c1 mod 2, c2, x_t) fed to the next layer / output head. Variant: peek-2 read (top two items).
  - Parity readout: the counter is read through a periodic feature (sin(pi * c1), cos(pi * c1)) so small drift does not flip the answer — the readout sees parity, not magnitude.
  - Training trick, in order: (1) task loss only, no supervision on push/pop — the clean claim; (2) if that fails, add a small auxiliary loss on push/pop on synthetic stack tasks and report that it needed supervision — that weakens the claim, say so in the Result section.
  - Test at max stack depth 16, 32, 64.
- Training: standard backprop, same tasks and steps as the rest of the run. Same LR schedule as the flat transformer baseline (AdamW, same LR) — the only change is the layer, so the comparison is clean.
- Tasks, steps, LR: parity 1000 (headline — train len ≤16, eval len 16 / 32 / 64), copy 1500, reversed copy 1500 (new probe, same harness), mqar 2000 (secondary, expect weak), switch 2000, charlm 1500 (secondary).
- Smoke test: parity, 200 steps, len 8. Criteria: finite loss, push/pop entropy dropping (controller committing to discrete ops), parity accuracy above chance at len 8. If the controller never commits or loss diverges, do not run the full matrix — fix the controller temperature / hardening schedule first.
- Diagnostics: log per-run push/pop/no-op rates, push/pop entropy over training, counter trajectories on a held-out parity sequence (does c1 actually flip each 1?), stack depth over training, and the ablation numbers in the result JSON — a stack that is never used is a different failure from one that is used and still loses, and the numbers tell them apart.
- Cost control: O(1) per step plus a tiny controller MLP — the cheapest candidate in the batch to train and to run, cheaper even than SKM. Training cost is the same order as the flat transformer.

## Sources
- The brainstorm note this candidate comes from: ai-architectures/candidates/brainstorm-divergent.md, idea 2 (Stack + Counter Machine) — ranked second there, and the best shot at parity / nested / length-generalisation reasoning in the whole brainstorm list.
- Parity (len 32) is unsolved by everything in the run — see ai-architectures/results/final-report.md. Candidate 33 (diffusion, global consistency) was killed at 51.4% and candidate 34 (SRWM, self-modification) at 48.6%; SCM is the third mechanism aimed at the same unsolved task, by explicit counting instead of retrieval.
- TRM+attn (candidate 19) and the flat transformer are the baselines — their numbers live in ai-architectures/results/ (MQAR 85.3–86.5% vs 46.7%). Candidate 35 (SKM, ordered retrieval) is the live recall shot; 36 attacks parity, not recall.

## Result (fill in only after running it)

## Result (2026-11-16, seed 0, local CPU)

- Smoke test (parity, 200 steps, len 8): task-loss-only FAILS — 51.1%, loss 0.694, controller entropy 1.08 -> 0.34. With aux counter supervision (weight 1.0): 100%, loss 0.011. The counter does not learn from task loss alone.
- Headline parity (1000 steps, train len <=16, eval 16/32/64):
  - No aux: 51.9% / 48.6% / 48.4% — chance everywhere, loss 0.694 = ln(2). Counter trajectory flat (final |c1| 0.25). Clean claim KILLED.
  - Aux weight 1.0: 100% / 100% / 48.8% — len-32 parity SOLVED, the first time anything in the run beats chance at len 32 (33: 51.4%, 34: 48.6%). Breaks at len 64. Loss 0.0014, controller entropy 1.08 -> 0.12, c1 counts cleanly (trajectory tracks the 1s).
- Ablations (same weights, eval-time): freeze counters at 0 -> parity collapses to chance at all lengths (the counter genuinely does the counting). Stack read -> zeros -> NO drop at len 16/32 (100% stays 100%) — the stack is decoration for parity; the counter is the whole mechanism.
- Verdict: WEAKENED PASS. The parity claim survives only with aux counter supervision — per the spec's own training trick (2), that weakens the claim: the machine does not discover counting on its own. The stack claim for parity is dead. Len 64 still unsolved.
- Results: ai-architectures/results/torch-scm-parity.json (no-aux headline), torch-scm-parity-auxc1.json, torch-scm-parity-len8.json, torch-scm-parity-s200-len8.json, torch-scm-parity-s200-len8-auxc1.json.
- Seed-1 replication (2026-11-16, same config, seed 1, local CPU): parity 100% / 66.7% / 51.9% at 16/32/64 — len 16 reproduces, len 32 does NOT reproduce seed 0's 100%. Above chance at len 32, but not solved. Counter ablation still -> chance, stack ablation still no drop. Verdict downgraded: the len-32 solve is seed-dependent/fragile, not a solid result. Result: ai-architectures/results/torch-scm-parity-seed1-auxc1.json.
- Next: copy / reversed copy / mqar / switch / charlm chain (Kaggle T4, running).
