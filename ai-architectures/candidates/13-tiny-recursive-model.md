# Candidate 13 — Tiny Recursive Model (single-net latent recursion)

## Name
Tiny Recursive Model (TRM)

## Core mechanism (in plain words)
One small network, applied over and over to its own latent
answer. Keep two things in memory besides the input: a latent
state z (the working scratchpad) and a predicted answer y. Each
recursion step runs the same tiny network once, updating z and
refining y. Train with full backprop through the recursion
(full BPTT), with deep supervision (loss on intermediate y's).
No hierarchy, no chain-of-thought tokens, no fixed-point
theorem machinery — just iterate a small net until the answer
settles. At test time you can run more recursion steps than
in training: recursion count is a test-time compute dial.

## Why it could beat a transformer
- It is the strongest tiny-model reasoning result of 2025, and
  it wins exactly where our run failed: algorithmic, iterative
  tasks. A single 2-layer network with ~7M parameters (5M in
  the MLP variant) reaches 87.4% on Sudoku-Extreme (vs 55% for
  its parent HRM), 85% on Maze-Hard, 44.6% on ARC-AGI-1 and
  7.8% on ARC-AGI-2, beating most large LLMs on those puzzles
  with under 0.01% of their parameters. (Jolicoeur-Martineau,
  Samsung SAIL Montreal, Oct 2025, arXiv:2510.04871; won the
  ARC Prize 2025 Paper Award.)
- Parity is an iterative task — flip a bit, carry the running
  total — and every fixed-depth model in phase 1 failed it.
  A model that literally iterates is the natural counter-bet
  to RLT (candidate 06): RLT iterates across tokens, TRM
  iterates on a latent answer within one output. Testing both
  tells us which kind of iteration matters.
- The switch probe is a natural fit too: after a rule change,
  extra recursion steps at test time give the model a chance
  to re-settle on the new rule instead of being stuck with
  one forward pass.
- It is cheap: one small shared network, recursion depth
  ~3-6 in the paper (T=3 outer steps, n=6 inner steps in the
  best Sudoku config). At d=64 toy scale this is very
  buildable.

## What it would fail at
- The parent model HRM's headline numbers are contested, and
  the contest applies here too. Independent verification by
  the ARC Prize Foundation and a mechanistic analysis (Ren &
  Liu, 2026) found HRM's gains owe a lot to iterative
  refinement and heavy data augmentation rather than to the
  hierarchy, that HRM depends on a puzzle_id embedding seen
  in training (so generalisation to new puzzles is
  structurally limited), and that it fails even on the
  easiest Sudoku with a single unknown cell. TRM removes the
  hierarchy and the 1-step-gradient approximation and still
  beats HRM, which answers part of that criticism — but the
  whole family lives on puzzle tasks with heavy augmentation
  (e.g. ~1,000 permutations per Sudoku sample). Our toy tasks
  have no such augmentation pipeline, and TRM has no
  published language-modelling result at all. It may simply
  be a puzzle specialist.
- For char-LM there is no obvious "answer" to refine: the
  recursion has nothing to settle on per token, so it may add
  compute for nothing on LM. Expect it to be a parity/switch
  candidate first, an LM candidate probably never.
- Full BPTT through recursion is memory-hungry per step and
  can be unstable if the recursion diverges instead of
  converging (the paper's own point: HRM's 1-step gradient
  was its biggest bottleneck, and full BPTT fixed it — but
  full BPTT is what makes training expensive).

## What would falsify it (a test that could kill it)
- Parity: train at length <=16, test to 64. If TRM is at chance
  beyond training length, kill it — iteration alone did not
  buy algorithmic generalisation at toy scale.
- Recursion dial: if running *more* recursion steps at test
  time than in training does not help (or hurts), the
  test-time-compute story is false here and it is just a
  small net with extra training compute.
- MQAR/copy: if it is no better than the transformer, it is a
  reasoning-only add-on, not a general architecture. Keep it
  in that box, don't promote it.

## Prototype plan
- prototypes/torch_lab/models.py: TRMLayer. d=64. One shared
  2-layer block (self-attention or MLP-mixer across the
  sequence — the paper's MLP variant did best on small grids,
  attention variant on ARC/mazes; try attention first since
  our tasks are sequential). Latent z initialised to zeros
  (or a learned init), answer y initialised from the input
  embedding. Outer steps T=3, inner steps n=2-3 for v1 (paper
  best was T=3, n=6 — start smaller for CPU time).
- For sequence tasks, apply the recursion per output position:
  the "answer" is the next-token / parity prediction, refined
  over recursion steps while the input stays fixed. Deep
  supervision: loss on y at every outer step, weighted toward
  the last.
- Tasks first: parity (fixed 32, then length-generalisation),
  switch probe. Then MQAR and copy. Char-LM only as a
  sanity check, with low expectations.
- Log: accuracy vs recursion step count at test time (does
  more steps help?), and whether z converges (norm change
  per step shrinking) or oscillates.

## Sources
- Jolicoeur-Martineau, "Less is More: Recursive Reasoning with
  Tiny Networks", Oct 6 2025, arXiv:2510.04871. Code:
  github.com/SamsungSAILMontreal/TinyRecursiveModels
  (repo name as reported in secondary write-ups; verify
  before cloning).
- Wang et al., "Hierarchical Reasoning Model", Jun 26 2025,
  arXiv:2506.21734 (the parent: two modules at different
  timescales, 27M params, ARC-AGI-1 40.3%, Sudoku-Extreme
  55%). Code: github.com/sapientinc/HRM.
- Caveats: ARC Prize Foundation independent verification
  (Ge et al. 2025) and Ren & Liu 2026 mechanistic analysis,
  as summarised in notes.iwase.dev/en/recursive-reasoning/hrm
  — puzzle_id dependence, single-unknown-cell failure,
  augmentation doing much of the work. Treat the HRM
  headline numbers as contested; TRM's numbers are the ones
  to beat, and even those are puzzle-only.

## Result (fill in only after running it)

**Phase 3, matrix 7 (Sun Nov 15, 2026, d=64, seed 0, all numbers from
`results/*.json`). 15 runs, all finished, nothing diverged, nothing
crashed. TRM is only ~50–58k params depending on task — about half
the transformer's ~108k — because it is one shared block, and it
still wins on recall. Say that wherever it is compared.**

### Parity (length 32, 1000 steps, chance 50%)
- TRM **48.3%** (`torch-trm-parity.json`, eval loss 0.69, 640s).
  z_delta 1.65 — the latent state keeps moving by ~1.6 per
  recursion step; it never settles.

### Parity length-generalisation (train ≤16, 1500 steps)
- TRM: len 16 **49.5%**, 24 **50.3%**, 32 **48.3%**, 48 **49.7%**,
  64 **50.0%** (`parity-gen-trm.json`). Chance at every length,
  including the training length.

### Recursion dial (parity, same trained model, eval_r 1 / 3 / 6)
- r=1: **48.3%** (`torch-trm-parity-er1.json`, z_delta 1.78).
  r=3 (training value): **48.3%**. r=6: **48.3%**
  (`torch-trm-parity-er6.json`, z_delta 1.62). Identical to four
  decimals — the dial changes nothing on parity, because nothing
  was learned for the extra steps to refine.
- On switch the dial actively hurts: r=3 **31.5%**, r=6 **16.0%**
  (`torch-trm-switch-er6.json`, eval loss 3.18 vs 2.21, z_delta
  0.93). More recursion than training makes the answer worse.
  The test-time-compute story is false here.

### MQAR (8 pairs, 2000 steps, chance 1.6%)
- TRM **56.7%** (`torch-trm-mqar.json`, eval loss 1.84, 233s).
  **This beats the transformer (46.7% at 2000 steps, 58.2% even
  at 6000 steps) — the first model in the entire run to beat it
  on a recall task, at roughly half the parameters.** z_delta 1.14.

### Copy (length 16, delay 32, 1500 steps)
- TRM **84.0%** (`torch-trm-copy.json`, 398s). Also beats the
  transformer (80.3%) — the best copy score in the run.
  z_delta 1.13.

### Switch probe (rule change mid-query, 2000 steps)
- TRM **31.5%** (`torch-trm-switch.json`, eval loss 2.21).
  Still loses to the transformer (48.6%), but it is the best
  non-transformer adaptation score by more than 3x (every other
  recurrent/hybrid model is under 11%). z_delta 1.18.

### Char-LM (Tiny Shakespeare, 1500 steps)
- TRM **9.93 perplexity, 32.4% next-char accuracy**
  (`torch-trm-charlm.json`, 837s). Essentially tied with the
  transformer (9.96, 32.1%) — exactly as predicted in the
  candidate file: recursion adds nothing on LM, where there is
  no "answer" to refine. z_delta 1.04.

### Verdict: SURVIVED — and promoted to the top of the shortlist,
with two honest caveats
- **KILLED as a parity / recursion-dial story.** The parity
  falsifier fired: chance at every length, and the recursion
  dial does nothing on parity and hurts on switch (31.5% →
  16.0%). Iteration alone did not buy algorithmic
  generalisation, and the latent state never converges
  (z_delta stays ~1.0–1.8 on every task) — the "iterate until
  it settles" story does not hold in this implementation.
- **SURVIVED — strongly — as a recall architecture.** MQAR
  56.7% and copy 84.0% both beat the transformer, the first
  time any model in this run has done that on any recall task,
  at ~58k vs ~108k params. Switch 31.5% is also the best
  non-transformer adaptation score by a wide margin. That is
  the opposite of the candidate file's "reasoning-only add-on"
  box: it escapes it on the falsifier's own terms (it *is*
  better than the transformer on MQAR/copy).
- **Caveats, stated plainly:** single seed (0), one run each —
  the MQAR/copy wins need a second seed and longer training
  before they count as a real win rather than a lucky run.
  And it is still a plain LM (9.93 ppl, tied with the
  transformer), so it is a recall specialist, not a general
  architecture — the mirror image of the TTT hybrids, which
  own LM and lose recall. The obvious next test, if the run
  continues, is TRM + a TTT layer, and TRM at 6000 steps /
  d=128 to see whether the recall lead holds.
