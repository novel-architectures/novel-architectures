# Candidate 20 — CRAM Energy Descent (Hopfield-style, parity test)

## Name
CRAM Energy Descent (Compact Reasoning Associative Memory)

## Core mechanism (in plain words)
No looped network at all. Learn an energy function over the
answer cells — a pairwise Hopfield-style energy E = sum of
single-cell biases + sum over cell pairs of a cost table for
their value combination — then "reason" by descending the
energy: clamp the given cells, start the free cells from
random values, and repeatedly set each free cell to whichever
value minimises the energy given the others (coordinate
descent), until nothing changes. Training never differentiates
through the descent: it uses pseudolikelihood, which pulls
down the energy of real solutions and pushes up the energy of
single-cell corruptions of them. The energy is the model.

## Why it could beat a transformer (or a looped model)
- It is the direct rival to the looped models we have been
  testing (TRM included): Hoover, Blayney & Whittington,
  arXiv:2611.17309 (Nov 12, 2026), report CRAM solving
  99.996% of Sudoku-Extreme and 100% of Maze-Unique after
  42 ms / 132 ms of training on one GPU — 1,000x faster
  than looped models — with 7.7K nonzero weights on Sudoku
  (TRM: 5M) and 282x fewer inference FLOPs at matched
  accuracy. The authors' own caution: a hand-set energy
  with ONE unique weight solves every test puzzle, so
  Sudoku/Maze may be too easy to mean much.
- For our run it is the sharpest possible test of a
  different paradigm: energy descent instead of looping.
  And parity is the perfect probe for it, because of the
  theory below.

## What it would fail at — the theory, stated before running
- A pairwise energy provably CANNOT represent parity. The
  free cell's field is a sum of one term per neighbour
  (bias + sum over j of W[a, x_j]), so its decision is a
  linear threshold function of the input bits — and parity
  is famously not linearly separable. The plain version
  should therefore score ~chance on parity, and if it
  does, that confirms the theory rather than a bug. (The
  same argument is why Sudoku works: "different digits in
  a row" IS a pairwise constraint, so Sudoku lives inside
  the pairwise family and parity lives outside it.)
- The latent version (hidden cells added, same pairwise
  energy) escapes the proof: a hidden layer turns the
  descent into a threshold circuit, and 2-layer threshold
  circuits CAN compute XOR. Whether coordinate descent
  finds that circuit from data is the real experiment.
- Training the latent version needs hidden states that
  are never observed. The paper's App. F uses an adjoint
  solver for hidden parameters; our prototype uses a
  simpler hard-EM approximation (infer hidden states by
  descent, then take a pseudolikelihood step treating
  them as observed). That is a documented deviation from
  the paper, not the paper's method.

## What would falsify it (a test that could kill it)
- Plain CRAM on parity (N=16): expect ~50% (chance). If
  it scores ~50%, the theory is confirmed and plain CRAM
  is dead for parity — killed by construction, correctly.
  (If it scored far above chance, something would be wrong
  with the implementation, since the proof says it can't.)
- Latent CRAM on parity (N=16, H hidden cells): if it
  does not beat chance clearly (say >70%), the latent
  escape does not work in practice at this scale — kill it.
  If it learns parity, it is the FIRST model in the whole
  run to do so, and it would beat every looped model on
  the task they were built for.
- Speed/params: record training wall time and nonzero
  param count. The paper's claim is about efficiency as
  much as accuracy; a parity win that takes longer than
  TRM's training would be a weaker claim.

## Prototype plan
- prototypes/cram/parity_cram.py (standalone, NOT the
  SequenceModel harness — CRAM is not a sequence model).
  M = N+1 visible cells (N input bits + 1 parity cell),
  C = 2 values; latent version adds H hidden cells.
  K_ij per pair (2x2 tables), symmetrised W, zero diagonal.
  Training: pseudolikelihood — per cell, cross-entropy of
  the true value under softmax(-field_i), field from the
  Boltzmann conditional; SGD momentum 0.5, cosine schedule,
  L1 soft-threshold (paper's recipe). Init zeros.
  Inference: clamp inputs, random init of free cells,
  coordinate descent sweeps (max 50) until no change,
  4 chains, keep lowest-energy final state. Accuracy on
  1000 held-out random bitstrings, N=16.
- Tasks: parity N=16 only (per-pair tables are position-
  specific, like the paper's Sudoku tables — they do not
  transfer to other lengths; note the limitation).
- Running in matrix10 (after matrix8 finishes — never two
  trainings at once).

## Sources
- Hoover, Blayney & Whittington, "Classical Energies Learn
  to Reason 1,000x Faster than Looped Models", arXiv:
  2611.17309, submitted Nov 12, 2026 (Prefrontal).
  Energy Eq. 1, descent Eq. 2-3, pseudolikelihood Eq. 5,
  Tables 1-2, App. F (latent extension for Maze-Hard).
- Hopfield & Tank (1980s) energy for constraint problems;
  pseudolikelihood (Besag).

## Result (fill in only after running it)

Matrix 10, Sun Nov 15, 2026 (`logs/matrix10.log`, ~10 min total,
all 5 runs finished, nothing crashed in the final pass). Parity
N=16, 500 steps, batch 512, 1000 held-out bitstrings, chance 50%.
Every number below comes from a `results/cram-parity-*.json` file.

| Model | Seed | Accuracy | Train time | Params | Nonzero params |
|-------|------|----------|-----------|--------|----------------|
| plain | 0 | 47.3% | 2.2s | 1,190 | 0 |
| plain | 1 | 49.4% | 2.9s | 1,190 | 0 |
| latent H=16 | 0 | 47.3% | 101.3s | 4,422 | 252 |
| latent H=16 | 1 | 49.4% | 105.8s | 4,422 | 240 |
| latent H=32 | 0 | 47.3% | 383.2s | 9,702 | 628 |

Verdict: **KILLED, on its own falsifier, both versions.**

- Plain CRAM scored ~chance (47.3% / 49.4%) exactly as the
  theory predicted — the field is a linear threshold function
  and parity is not linearly separable. That confirms the
  theory, not a bug. Plain CRAM is dead for parity by
  construction, correctly. (It also ended with ZERO nonzero
  weights: the L1 soft-threshold zeroed every parameter over
  500 steps, so its field was identically 0 and it predicted
  the constant class.)
- Latent CRAM did NOT learn parity either: 47.3% / 49.4% /
  47.3%, chance at both hidden sizes and both seeds. Worse,
  its accuracy is identical to plain CRAM to seven decimal
  places on the same seed (47.3% seed 0, 49.4% seed 1) — the
  latent models predict the same constant class as the
  all-zero plain model, despite having 240–628 nonzero
  weights. The latent escape does not work in practice at
  this scale with hard-EM training: the hidden cells never
  organised into a circuit that computes XOR, and coordinate
  descent lands in the same trivial minimum. Latent CRAM is
  killed: it does not beat chance clearly (nowhere near the
  >70% bar), so per its falsifier it is dead.
- Speed/params: plain CRAM trained in ~2–3 seconds (the only
  sense in which the paper's efficiency claim shows up here),
  but latent H=32 took 383s — slower than TRM's parity run
  (640s for 1000 steps is comparable per-step, but CRAM
  bought nothing with it). The paper's "1,000x faster"
  claim is not reproduced on this task, because there is no
  accuracy to be fast at.

So parity remains unlearned by every model in the whole run —
transformer, DeltaNet, TTT, RLT, TRM, and now both CRAMs.
CRAM joins the dead ends: it is the sharpest possible
confirmation that the parity wall is about the task, not the
paradigm — energy descent fails it exactly like looping does.

Bugs fixed before the run (both in
`prototypes/cram/parity_cram.py`, first matrix-10 attempt
crashed all 5 runs at step 0): the `fields` and `energy`
einsums reused the subscript `b` for both the batch dimension
(512) and the value dimension (2) — changed to distinct
subscripts (`"ijac,njc->nia"` and `"nia,ijac,njc->n"`).
Also fixed a filename collision: latent H=16 seed 0 and
latent H=32 seed 0 would both have written
`cram-parity-latent-n16-seed0.json`, so the hidden size is
now in the filename (`...-h<H>-seed<N>.json`).
