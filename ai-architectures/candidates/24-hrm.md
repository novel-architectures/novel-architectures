# Candidate 24 — HRM (Hierarchical Reasoning Model)

## Name
HRM — Hierarchical Reasoning Model

## Core mechanism (in plain words)
Two recurrent modules at different speeds, not one. A slow,
high-level module plans: it updates rarely and holds the
abstract state of the problem (roughly, "what am I trying
to compute"). A fast, low-level module works: it updates
every step, does the detailed computation, and reports back
to the slow module. They take turns — the fast module runs
several steps, the slow module integrates the result, repeat
— all inside one forward pass, with no supervision of the
intermediate steps and no chain-of-thought tokens. This is
TRM with the hierarchy put back in: TRM (candidate 13) is
one flat block recursed on itself; HRM says the recursion
needs two timescales, because planning and computing are
different jobs and one module doing both is what makes a
flat loop wander (our TRM's latent never converges —
z_delta ~1.0-1.9 on every task).

## Why it could beat a transformer
- It is the strongest tiny-model reasoning result in the
  literature, and the only recursive family member we have
  not built: Wang et al. report HRM at 27M parameters, ~1,000
  training examples per task, reaching 40.3% on ARC-AGI-1
  and 55% on Sudoku-Extreme (arXiv:2506.21734, submitted
  26 Jun 2025, revised Sep 2026). TRM later beat those
  numbers (87.4% Sudoku-Extreme) by dropping the hierarchy
  — but TRM also failed parity here exactly like everything
  else, and its latent never settles. The open question is
  whether the hierarchy is what makes iteration converge:
  a slow module that holds the goal steady while the fast
  module grinds could be the difference between "iterate
  until the answer settles" (the TRM story, which did not
  hold here) and "wander forever" (what our TRM actually
  did).
- Parity is the cleanest test of that story. A parity
  circuit is a running XOR with a carry-like state: the fast
  module can accumulate the running parity bit by bit while
  the slow module holds "count the ones" steady. If any
  looped model can learn parity, the hierarchical one is
  the best bet — and parity is the task nobody in this run
  has learned, so a win here is the biggest headline left.
- It is also the natural test of the TRM diagnosis: log the
  slow module's state change per cycle. If it settles (small
  delta) while TRM's flat latent never does, the hierarchy
  fixed the convergence problem in a measurable way.

## What it would fail at
- TRM already beat HRM on the paper's own benchmarks
  (Sudoku-Extreme 87.4% vs 55%) by removing the hierarchy
  and using full BPTT with deep supervision. Building HRM
  here is betting that the hierarchy matters at toy scale
  for parity/switch even though it lost at puzzle scale —
  that is a real possibility, but it is a bet against the
  published head-to-head.
- The ARC Prize Foundation verification and a mechanistic
  analysis (Ren & Liu, 2026) argue HRM's gains owe much to
  iterative refinement and heavy data augmentation, and
  that it depends on a puzzle_id embedding seen in training
  and fails even on single-unknown-cell Sudoku. Our probes
  have no puzzle_id and no augmentation, so HRM here is a
  harder test than the paper's — a failure may say more
  about the missing scaffolding than about the hierarchy.
- Two modules means two things that can collapse: the slow
  module can go dead (fast module does everything) or the
  fast module can be ignored (slow module does everything).
  Expect it to be a plain LM (like TRM's 9.93 ppl) — judge
  it on parity and switch, not char-LM.

## What would falsify it (a test that could kill it)
- Parity N=32 (1000 steps, chance 50%): if HRM does not
  beat chance clearly (bar: >70%), kill it as a parity
  architecture — the hierarchy did not buy algorithmic
  computation, and it joins RLT, TRM and CRAM on the parity
  wall. If it clears 70%, it is the FIRST model in the
  whole run to learn parity.
- Switch (2000 steps): if it does not beat plain TRM
  (31.5%), the hierarchy adds no adaptivity either — kill
  it. If it beats the transformer (48.6%), it takes the
  last pole the transformer still holds outright.
- Convergence diagnostic: if the slow module's state delta
  per cycle stays ~1.0 like TRM's z_delta, the hierarchy
  did not fix convergence — say so plainly even if the
  accuracy numbers are good, because the mechanism story
  would be wrong.
- Modular addition (new probe, mod 97, train on a subset
  of pairs, eval on held-out pairs): if HRM learns parity
  but fails mod-add generalisation, its win is parity-
  specific, not general algorithmic computation — demote
  it, don't crown it.

## Prototype plan
- prototypes/torch_lab/models.py: HRMLayer(nn.Module) —
  two small blocks: slow module H (updates once per cycle)
  and fast module L (updates T=3 steps per cycle), both
  d=64 with tied weights within each module across cycles
  (like TRMLayer's weight tying); per cycle: L runs 3 steps
  conditioned on H's state, H updates once from L's final
  state; 3 cycles total, deep supervision (loss on the
  output after each cycle, like TRM). build_model "hrm" —
  SequenceModel(vocab, d, [HRMLayer(d)], "hrm"), ~60k
  params, comparable to TRM's 58k. Log slow-delta and
  fast-delta per cycle.
- prototypes/torch_lab/tasks.py: add batch_modadd()
  (mod-97 addition: input "a b", answer (a+b) mod 97;
  train split holds out 20% of pairs) as task "modadd",
  VOCAB 97. train.py: add "modadd" to DEFAULT_STEPS
  (2000). Parity length-generalisation already exists
  (eval_parity_gen.py) — run it for HRM.
- Tasks: parity (1000, headline), parity-gen (train ≤16,
  eval to 64), switch (2000), modadd (2000), mqar (2000,
  control — expect TRM-level, not better), char-LM last.
- Run in matrix12 (after matrix11 finishes — never two
  trainings at once).

## Sources
- Wang et al., "Hierarchical Reasoning Model",
  arXiv:2506.21734, submitted 26 Jun 2025 (v4 Sep 2026).
  Abstract: two interdependent recurrent modules, slow
  abstract planning and fast detailed computation, 27M
  params, ~1,000 training examples per task, nearly
  perfect on Sudoku and mazes, beats much larger models on
  ARC. Paper-reported (per the phase-2 survey record):
  ARC-AGI-1 40.3%, Sudoku-Extreme 55%, Maze-Hard ~75%.
- Jolicoeur-Martineau, "Tiny Recursive Model",
  arXiv:2510.04871 (Oct 2025) — the flat successor that
  beat HRM on Sudoku-Extreme (87.4%) and the reason this
  candidate is a bet against the published head-to-head.
- Code: github.com/sapientinc/HRM.

## Result (fill in only after running it)
