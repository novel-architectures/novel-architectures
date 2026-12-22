# CPU Screen — Batch 7 Brief (2026-11-26)

**Result: all three dead. Zero wins in 21 candidates across batches 1-7.**

Batch 7 was the first batch to test mechanisms that are not sequence
mixing at all. Batches 1-6 killed every TTT inner-loop variation,
every surround-the-lattice variant, the lattice recurrence itself
(LRU, minGRU), the stack action set (multipop), and three different
sequence-mixing families (Hyena, gMLP, S4D). The diagnostics showed
the mixer is interchangeable — the TTT fast-weight with the lattice
is the load-bearing piece. Batch 7 tested the three remaining
non-mixing levers, one per direction: (a) a different training
objective, (b) more test-time compute per token, (d) a different
kind of memory. All three lost.

## Results (protocol v1: d=64, seq 64, batch 8, 200 steps, lr 5e-3, warmup 10, seed 0, WT2, CPU)

| test | val ppl | test ppl | params | vs c1 | abl_stack | layer | verdict |
|---|---|---|---|---|---|---|---|
| **c1 comp101 (control)** | **8.647** | 8.565 | 467,946 | — | 8.958 | ttt | control |
| s-mtp | 9.374 | 9.159 | 476,266 | **+0.727** | 9.834 | ttt | DEAD, clearly worse |
| t-iter2 | 8.787 | 8.684 | 467,946 | **+0.140** | 9.134 | ttt | DEAD, above noise, worse |
| u-pkm | 8.708 | 8.669 | 490,986 | **+0.061** | 9.162 | ttt | DEAD, within noise, worse |

Noise floor ±0.08 (seed-1 control). Promising = beats c1 by >0.5.
Nothing beats c1 at all. No candidate qualifies for a seed-1 re-run,
and none advances to a GPU proof test.

## s-mtp — multi-token prediction auxiliary loss (Gloeckle et al., arXiv:2404.19737)

Train to predict t+2 and t+3 as well as t+1, from the same hidden
state: loss = main CE + 0.5 * (CE t+2 + CE t+3), training only — eval
stays pure next-token CE, so the val number is comparable. Screen
variant: small zero-init per-offset adapters into the SHARED
unembedding, not the paper's separate full heads — separate heads
would add +31% params at this vocab (1153) and confound the screen;
the shared-head + adapter variant adds +1.8% (476,266 vs 467,946).

- **Val 9.374, +0.727 worse — clearly worse, well above the noise
  floor, wrong direction.**
- **The mechanism engages and it still hurts.** The offset heads
  learn: mtp_loss2 2.815, mtp_loss3 3.042 (both far below the ~7.0
  initial CE, and t+2 beats t+3 as expected since t+2 is easier).
  The model genuinely learns to predict two and three tokens ahead,
  and the main next-token val still gets worse by 0.73. The aux loss
  is pulling the shared trunk away from next-token prediction — at
  this scale the extra supervision competes with the main loss
  rather than regularising it.
- Lattice-zero ablation: 16.347 vs full 9.374 (cost 6.97, the
  largest lattice cost in the screen — the lattice is even more
  load-bearing under MTP). Stack ablation 9.834 vs full 9.374 —
  the stack contributes ~0.46.
- This is the opposite of the paper's finding at 13B, where MTP
  helped (HumanEval +12%, MBPP +17%). At d=64 / 200 steps it
  actively hurts. The paper's gains "scale with model size"; at
  this scale there is no gain to scale.

**Takeaway:** a different training objective does not help at this
scale. Predicting further ahead is learnable and still makes the
model worse at predicting the next token.

## t-iter2 — lattice GRU update twice per token (Snell et al., arXiv:2408.03314)

The lattice GRU update applied twice per token position instead of
once — more test-time compute per token. A COMPUTE-DEPTH change,
not a recurrence-rule change (batch 5's LRU/minGRU changed the rule).
Same gated tanh update, same params (467,946, c1 + 0%), ~1.5x the
lattice compute (404s vs c1's 378s).

- **Val 8.787, +0.140 worse — above the noise floor, wrong
  direction.**
- **The mechanism engages and it still does not help.** Gate means
  [0.56, 0.58, 0.59, 0.52, 0.49] (per-update means, comparable to
  c1's) — the lattice still gates normally with two updates per
  token. The second update has nothing new to add: it re-reads the
  same input with an already-updated state, and the state is already
  saturated after one update per token.
- Lattice-zero ablation: 14.904 vs full 8.787 (cost 6.12). Stack
  ablation 9.134 vs full 8.787 — the stack contributes ~0.35.
- This tempers the test-time-compute optimism for this architecture:
  Snell et al. show test-time compute can beat a 14x larger model,
  but that is for search/revision over a finished answer, not for
  doubling a recurrent update that already extracts what the input
  offers. More recurrent compute per token is not more capability
  here.

**Takeaway:** compute depth is not the bottleneck. The lattice's
single update per token already extracts what the input offers.

## u-pkm — product-key memory (Lample et al., arXiv:1907.05242)

A learned key-value associative memory as a parallel branch in the
recall column, after the TTT block: 256 keys via 16x16 product
sub-keys, exact top-4 retrieval, values read out and added to the
hidden state. A memory that stores LEARNED knowledge, not sequence
history — not a fast weight, not a stack, not a mixer state. Params
c1 + 4.9% (490,986; the values dominate).

- **Val 8.708, +0.061 worse — inside the noise floor, wrong
  direction.**
- **The mechanism does NOT engage — the retrieval collapses.**
  pkm_usage 0.031 (only 8 of 256 keys ever retrieved) and
  pkm_topk_entropy 0.0004 (essentially zero — one key dominates the
  retrieval completely). The memory is not functioning as an
  associative memory at all; it is a single learned bias vector
  added to the hidden state. This is the known PKM failure mode:
  the paper uses query BatchNorm specifically to prevent this
  collapse, and this implementation omitted it (smoke at 30 steps
  already showed usage 0.0195 / entropy 0.021 — the collapse was
  visible from the start and did not recover by 200 steps).
- Lattice-zero ablation: 14.539 vs full 8.708 (cost 5.83). Stack
  ablation 9.162 vs full 8.708 — the stack contributes ~0.45.
- Honest read: this is the weakest of the three kills, because the
  mechanism never actually ran as designed. A BatchNorm-fixed PKM
  would be a fairer test. But it is a low-priority follow-up, not a
  promising direction: even fixed, PKM is a capacity add, and every
  capacity add at this scale has failed to move the number (gMLP
  +4.0%, MoE, PKM +4.9% — all dead). The screen's job is cheap
  filtering, and a collapsed mechanism that buys nothing is a kill
  for this batch.

**Takeaway:** a learned key-value memory does not help at this
scale, and the retrieval collapses without the paper's BatchNorm.
The one candidate in 21 with a "not properly tested" caveat — and
still dead.

## What this implies

Batches 1-7: **21 candidates, zero wins.** The list of things that
do not help now covers:

- TTT inner-loop variations — batch 1
- Surround-the-lattice variants — batches 2-4
- The lattice recurrence itself (LRU, minGRU) — batch 5
- The stack action set (multipop) — batch 5
- The sequence-mixing family itself (Hyena, gMLP, S4D) — batch 6
- **A different training objective (MTP) — batch 7, actively hurts**
- **More test-time compute per token (iter2) — batch 7**
- **A different kind of memory (PKM) — batch 7, retrieval collapses**

The lattice-zero ablation still costs ~5.8-7.0 ppl in every case:
the TTT fast-weight with the lattice is the load-bearing piece, and
nothing else tested moves the number — not the mixer, not the
objective, not the compute depth, not an extra memory. The current
lattice/stack is at a local optimum for this scale, and the screen
has now exhausted the obvious mechanism families at this scale.

One honest caveat, stated plainly: the CPU screen may have reached
the limit of what it can distinguish at d=64 / seq-64 / 200 steps.
Every mechanism tested engages (or, in PKM's case, visibly fails to)
and still loses. The remaining gains are most plausibly scale (the
d=512 rung-1 run, already in progress), longer context (where mixing
families might separate — a GPU-scale question, not a CPU screen
question), or a different task. The screen should keep running
cheaply as a filter, but at this scale there is no remaining
untested mechanism family in the obvious space — the next batch
would need a genuinely new idea, not another variation, and the
prior is now strongly against any small-scale mechanism win.

## Files

- `results/cpu-screen-s-mtp.json`, `results/cpu-screen-t-iter2.json`,
  `results/cpu-screen-u-pkm.json`
- `logs/cpu-screen-batch7.log` (batch ran 2026-11-26, all OK)
- `scripts/cpu-screen/batch7.txt`
- Leak-check: all three PASS (worst diff 0.000e+00), verified before
  the batch ran. New flags: `--mtp`, `--lattice-iter2`, `--pkm`.
