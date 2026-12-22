# Candidate 37 — Holographic Phase Memory (HPM)

## Name
Holographic Phase Memory (complex phasors, retrieval by interference — the past is stored as summed waves, not as matrix rows or a buffer)

## Core mechanism (in plain words)
Every candidate so far stores the past as vectors in a matrix, a buffer, a stack, or a set of weights — and then has to learn, implicitly, how to pick the right one out again. This one stops storing items and starts storing waves. Each token is encoded as a pattern of phases (angles) across a set of complex numbers, a unit phasor. The memory is the sum of those waves. To recall, send in a query wave: stored waves that match it line up and add up (constructive interference), non-matching ones cancel out. Forgetting is exact cancellation — add the same wave with opposite phase and it is gone, no learned decay needed. There is no key-value matrix and no attention score over stored items; retrieval is interference, computed elementwise.

## Why it could beat a transformer
- It is a different capacity trade-off from a d×d outer-product state. In DeltaNet-style matrices, every new pair smears into the same fixed matrix and crosstalk grows with the number of pairs. In phase space, items that are orthogonal in phase do not interfere at all — the crosstalk grows differently, and in principle a well-spread phase code can hold many items in the same state without them blurring each other. That is exactly the failure mode of linear attention on MQAR: many similar keys smear together. HPM attacks the same recall limit as 35 (SKM) but with a continuous interference code instead of an ordered buffer — and SKM was killed (5.9% MQAR, keys collapsed late), so the ordered-buffer route is closed; the interference route is still untested.
- Update and read are both O(d) elementwise operations — no quadratic attention, no matrix multiply per step. Cheapest state in the batch alongside SCM: 32 complex dims = 64 real numbers, the same budget as d=64.
- Forgetting is exact cancellation rather than learned decay. If the model knows what to erase (a superseded key-value pair in MQAR, a stale token), it can erase it cleanly by subtracting its phasor — a capability no matrix state has.
- It is the first candidate whose storage primitive is neither a matrix, a buffer, nor a weight update. 33 (diffusion) failed on global consistency, 34 (SRWM) on retrieval never learning, 35 (SKM) on key collapse, 36 (SCM) on needing aux supervision to count. None of those failures touch phase interference — the mechanism is genuinely untested in this run.

## What it would fail at
- Phase crowding: if the learned phase encoder maps many distinct tokens to similar phases, stored waves interfere destructively and retrieval collapses — the same smearing as a matrix, just in a different space. This is the first diagnostic: log the spread of learned phases (circular variance) over training; if phases cluster, the code never learned to separate items.
- The readout may be too weak: the retrieved vector is decoded from the phase-aligned part of the memory, and if that decode is lossy, MQAR accuracy caps low even when the right wave is present. Test both a scalar-score + weighted decode and a direct decode, and record which one the numbers came from.
- The model may learn to ignore the complex state and solve short sequences through the residual stream, exactly as 36's stack was ignored for parity. The complex-state ablation is the test for this, and it is mandatory.
- Phase codes may not learn from task loss alone — the same lesson as 36, where the counter only learned with aux supervision. If the phase encoder never spreads, that is a finding, not a reason to quietly add supervision: report task-loss-only first, and only then try an aux phase-spread loss, labelled as weakening the claim.

## What would falsify it (a test that could kill it)
- MQAR (headline, mandatory): 2000 steps, 64 pairs. Bar: beat the flat transformer (46.7%) — the recall shot 35 failed (5.9%) and 34 failed (15.1%). If HPM is at or below the flat transformer on MQAR, interference crosstalk is no better than matrix smearing — kill it.
- MQAR pair sweep (mandatory): 4 / 8 / 16 / 32 / 64 pairs, same weights. If accuracy falls off with the number of stored pairs at the same rate as (or faster than) the DeltaNet baseline, the phase code buys no capacity — kill it. If it holds up at 64 pairs where DeltaNet collapses, that is the win to report.
- Copy-with-delay (mandatory): if a single exact copy cannot be retrieved cleanly after many intervening tokens at a delay where the flat transformer still works, the phase code is not stable enough — kill it.
- Complex-state ablation (mandatory): same architecture with the complex memory replaced by zeros (residual stream kept). If performance barely drops, the hologram is not doing the work — kill it.
- Phase-collapse diagnostic (mandatory): if the learned phases collapse (circular variance near zero, all tokens mapping to near-identical phases), the memory is effectively a single summed vector with extra steps — kill it, whatever the accuracy says.
- Parity / switch / charlm (secondary, record them, do not hide them): parity is not HPM's claim — expect chance, as with every non-counter design. Charlm is the interesting secondary: if interference retrieval helps next-token prediction on tiny Shakespeare, note it; do not kill on it.

## Prototype plan
- New file prototypes/torch_lab/hpm.py:
  `HPMLayer(nn.Module)` — state is a complex vector M of 32 complex dims (= 64 real numbers, same budget as d=64). Represent as two real tensors (real, imag) or as magnitude/phase pairs.
  - Update (per token x_t): encode phases phi_t = W_phi x_t (32 angles in [-pi, pi]), unit phasor p_t = exp(i * phi_t). Write: M <- lambda * M + p_t, lambda a learned decay close to 1 (variant with lambda = 1.0 plus explicit erase: M <- M - p_old when a token is repeated / superseded — test both, record which).
  - Read (per query q): query phases phi_q = W_phi q, query phasor p_q. Score = Re(conj(p_q) . M) summed over dims — high when the query's wave matches a stored wave. Retrieved vector: take M * conj(p_q), keep its real part / angle, project back with W_out to d=64. Test both a scalar-score + weighted decode and a direct decode.
  - Erase variant: when the same key appears again with a new value (MQAR updates), subtract the old phasor before adding the new one — the exact-cancellation claim, tested on the MQAR update case.
  - Training trick, in order: (1) task loss only, no supervision on phases — the clean claim; (2) if phases collapse, add a small auxiliary phase-spread loss (maximise circular variance of phi_t across a batch) and report that it needed supervision — that weakens the claim, say so in the Result section, exactly as 36's aux supervision was reported.
  - Test at 16, 32, 64 complex dims (32 / 64 / 128 real numbers) to see whether capacity scales with dims.
- Training: standard backprop, same tasks and steps as the rest of the run. Same LR schedule as the flat transformer baseline (AdamW, same LR) — the only change is the layer, so the comparison is clean.
- Tasks, steps, LR: mqar 2000 (headline — 64 pairs, plus the 4/8/16/32/64 pair sweep), copy 1500, parity 1000 (secondary, expect chance), switch 2000, charlm 1500 (secondary).
- Smoke test: copy, 200 steps. Criteria: finite loss, accuracy above chance, phase circular variance above 0.5 (phases actually spreading). If phases collapse or loss diverges, do not run the full matrix — fix the phase encoder / temperature first.
- Diagnostics: log per-run phase circular variance over training, MQAR accuracy vs number of stored pairs (the sweep curve — the shape of this curve is the result), erase effectiveness (does subtracting a phasor actually remove the old value on an MQAR update?), and the ablation numbers in the result JSON — a hologram that is never used is a different failure from one that is used and still loses, and the numbers tell them apart.
- Cost control: O(d) per step, elementwise — no attention, no matrix multiply in the memory path. Training cost is the same order as the flat transformer.

## Sources
- The brainstorm note this candidate comes from: ai-architectures/candidates/brainstorm-divergent.md, idea 3 (Holographic Phase Memory) — ranked third there, and the next genuinely different storage primitive after SKM (35, killed) and SCM (36, weakened pass).
- Recall is unsolved by every non-attention design in the run — see ai-architectures/results/final-report.md. Candidate 35 (SKM, ordered retrieval) was killed at 5.9% MQAR with keys collapsing late; candidate 34 (SRWM) at 15.1% with retrieval never learned. HPM is the next recall shot, by interference instead of ordering.
- TRM+attn (candidate 19) and the flat transformer are the baselines — their numbers live in ai-architectures/results/ (MQAR 85.3–86.5% vs 46.7%; charlm TTT hybrid 3.27 ppl vs flat 9.96 ppl). Candidate 36 (SCM) is the live parity design; 37 attacks recall, not parity.

## Result (fill in only after running it)

VERDICT: KILLED 2026-11-16 (local CPU headline chain, seed 0, d=64).

- MQAR 2000: 47.7% — nominally beats the flat transformer (46.7%) by 1 pt, but the pair sweep collapses like DeltaNet's: 58.8 / 47.7 / 28.1 / 11.9 / 4.3% at 4 / 8 / 16 / 32 / 64 pairs. The falsifier's second half (pair sweep must not collapse) fails, so the recall claim fails whatever the headline says.
- Copy 1500: 58.2% (complex ablation 6.2% — the hologram IS used).
- Parity 1000: chance (51.9 / 48.6 / 48.4% at len 16 / 32 / 64), as expected.
- Switch 2000: 28.1%.
- Char-LM 1500: 7.17 ppl / 42.0% acc — beats flat 9.96 ppl, far from TTT hybrid 3.27 ppl.
- Phase circ var: 0.80 on MQAR (spread), 0.41 copy, 0.24 parity (drifting toward collapse on the parity task), 0.41 charlm. No full collapse, but weak spread outside MQAR.

The hologram is used (ablation collapses to chance) and it retrieves a little — but it cannot hold many pairs, and the interference that stores them is the same interference that overwrites them at scale. Next recall shot: candidate 39 (Content-Addressed Stack Memory).

Results: ai-architectures/results/torch-hpm-{mqar,copy,parity,switch,charlm}.json
