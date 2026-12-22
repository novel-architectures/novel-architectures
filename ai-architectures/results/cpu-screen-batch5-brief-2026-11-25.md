# CPU Screen — Batch 5 Brief (2026-11-25)

**Result: all three dead. Zero wins in 15 candidates across batches 1-5.**

Batch 5 was the first batch to change what the lattice itself computes, instead
of surrounding it or changing the TTT inner loop. Two directions, three
candidates. Both directions lost. The current lattice/stack is at a local
optimum for this scale.

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, seed 0, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| m-lru | 9.423 | 9.234 | 406,506 | **+0.776** | 10.841 | ttt+lru | DEAD, clearly hurts |
| n-mingru | 8.983 | 8.936 | 426,986 | **+0.336** | 9.326 | ttt+mingru | DEAD, hurts |
| o-multipop | 8.780 | 8.616 | 468,012 | **+0.133** | 8.937 | ttt+multipop | DEAD, slightly worse |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5. Nothing
beats c1 at all. All three are worse, and two are worse by several times the
noise floor.

## m-lru — LRU lattice recurrence (Orvieto et al., arXiv:2303.06349)

Replaced the GRU lattice cell with a diagonal LINEAR recurrence, no gate and
no tanh: z = a·z + sqrt(1−a²)·(W_in h), per-dim learned decay. Params drop by
61,440 (the two GRU input projections go away), so a win could not have been
capacity; a loss is not capacity either (fewer params, but the mechanism
diagnosis is clear).

- **Val 9.423, +0.776 worse — the biggest single-batch loss since the screen
  started.** The gated tanh recurrence is load-bearing. Remove the gate AND
  the nonlinearity and the lattice gets much weaker.
- Lattice-zero ablation: 12.914 vs full 9.423 (cost 3.49). The LRU lattice
  still contributes, but less than the GRU lattice (c1: zero 14.258 vs full
  8.647, cost 5.61).
- TTT recon 1.470 vs c1 0.824 — much worse. The lattice conditions the TTT
  query, and the linear EMA makes the TTT read worse. The GRU's
  content-adaptive gating is what makes the TTT read work.
- Decay mean 0.738, frac_slow (>0.9) 0.17 — mostly mid-range decays, only 17%
  slow dims. Gate means ~0.73–0.75 across all blocks, nearly uniform.
- Stack ablation 10.841 vs full 9.423 — the stack still contributes ~1.42
  (more than c1's 0.31). The stack is intact; the lattice is what broke.

**Takeaway:** the gate and the nonlinearity are both load-bearing. A pure
linear EMA is not a drop-in lattice recurrence here.

## n-mingru — minimal GRU lattice recurrence (Feng et al., arXiv:2410.01201)

Replaced the GRU lattice cell with a minimal GRU: gate and candidate depend
on the INPUT only, not the previous state, and the candidate has no tanh.
Params drop by 40,960.

- **Val 8.983, +0.336 worse — 4x the noise floor, wrong direction.** The
  state-dependence of the gate (and/or the tanh candidate) matters.
- Gates [0.53, 0.62, 0.40, 0.50, 0.49] — healthy and engaging, similar to c1
  [0.61, 0.48, 0.55, 0.56, 0.47]. The mechanism is running; it is just a
  weaker recurrence.
- TTT recon 0.465 vs c1 0.824 — BETTER recon, worse LM. Another recon/LM
  dissociation (same pattern as batch 4's j/k/l). Recon is not a proxy for LM.
- Lattice-zero ablation: 14.459 vs full 8.983 (cost 5.48), essentially the
  same as c1's 5.61. The minGRU lattice contributes about as much as the GRU
  lattice in the zero ablation, but the full model is worse — the recurrence
  form itself is weaker, not its contribution magnitude.
- Stack ablation 9.326 vs full 8.983 — stack contributes ~0.34, same as c1.
  Stack intact.

**Takeaway:** input-only gating is not enough. The GRU's state-dependent
gate is load-bearing.

## o-multipop — multipop stack action set (Yogatama et al. 2018, ICLR 2018)

Added a fourth stack action POP2: {push, pop1, noop, pop2}. The model may
close two levels at once. Params c1 + 66 — capacity is not a confound.

- **Val 8.780, +0.133 worse — just above the noise floor, wrong direction.**
- **The mechanism engages hard and it hurts.** Pop2 rate = 0.302 — the model
  uses POP2 30% of the time (layer0 0.459, layer1 0.146). But that collapses
  the stack: layer0 mean depth 0.125, layer1 mean depth 0.0, vs c1's 28.5 /
  43.9. Push rates fall to 0.217 / 0.042 (c1: 0.519 / 0.693). The model uses
  POP2 as a flush operation and drains the stack to empty.
- Stack ablation 8.937 vs full 8.780 — the stack contributes only ~0.16,
  half of c1's 0.31. The deep stack is what helps LM; multipop lets the
  model drain it, and it does.
- TTT recon 0.772 vs c1 0.824 — slightly better recon, slightly worse LM.
  Again, recon is not a proxy for LM.

**Takeaway:** the 3-action set (push/pop/noop) is load-bearing. Adding POP2
gives the controller a flush operation it overuses, collapsing the stack
depth that makes the stack useful. The action set is at a local optimum.

## What this implies

Batches 1-5: **15 candidates, zero wins.** The list of things that do not
help now covers:

- TTT inner-loop variations (learned inner LR, second fast weight, next-value
  inner loss) — batch 1
- Surround-the-lattice variants (fixed patch code, sleep replay, chunk size,
  compressive memory, hierarchical lattice, sequential columns) — batches 2-4
- The lattice recurrence itself (linear LRU, input-only-gated minGRU) — batch 5
- The stack action set (multipop) — batch 5

The learned lattice (GRU-gated, content-adaptive, tanh candidate) with the
3-action stack and recall columns in parallel on the raw embedding is the
mechanism, and every variation of its surroundings, its recurrence, and its
action set either does nothing or hurts. The current comp101 is at a local
optimum for this scale (d=64, 200 steps, WT2) and this task.

That does not mean the architecture is done. It means further gains are
unlikely to come from another small variation of this mechanism. The
remaining levers are: (a) scale (the d=512 rung-1 run, already in progress),
(b) a genuinely different architecture family rather than another variation
of this one, or (c) a different task/dataset where the mechanism's value
shows differently. The CPU screen should keep running cheaply (it is the
right filter), but the next batch should look outside this mechanism family
rather than varying it again.

## Files

- `results/cpu-screen-m-lru.json`, `results/cpu-screen-n-mingru.json`,
  `results/cpu-screen-o-multipop.json`
- `logs/cpu-screen-batch5.log` (batch ran 04:39:55–04:56:51Z, all OK)
- `scripts/cpu-screen/batch5.txt`
- Leak-check: all three PASS (worst diff 0.000e+00), verified before the batch
  ran.
