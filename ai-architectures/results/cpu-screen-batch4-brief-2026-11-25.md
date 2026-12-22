# CPU screen batch 4 — Nov 25–26, 2026

Continuous CPU screening loop, batch 4. All runs CPU-only on this VM.
Harness: `scripts/cpu-screen/` (README.md there). Protocol v1: d=64,
seq-len 64, batch 8, steps 200, lr 5e-3, warmup 10, seed 0, WT2,
tau cosine 1.0→0.1, eval tau 0.1. ~5–6 min per test. All variants passed
`scripts/leak-check.py` (worst diff 0.000e+00) before running, and a
30-step smoke run confirmed finite loss and matched params for each.
New flags: `--msmem`, `--lattice-hier`, `--seq-col` (models.py /
lattice.py / comp85.py / train_comp85_charlm.py / leak-check.py).

Run note: the first batch invocation was SIGTERM-killed after ~11 min
(j and k done, l pending). The batch script is skip-safe, so a re-run
skipped the finished tests and completed l-seqcol. No numbers were
affected — all three result JSONs are single clean 200-step runs.

## Fresh mechanisms (literature search, Nov 25)

Batches 1–3 killed every TTT inner-loop variation (LR scale, second
timescale, NTP objective, sleep, chunk size, decay, head structure,
surprisal gating). The learned lattice is the mechanism; the TTT inner
loop is NOT the lever. So batch 4 deliberately tested the two
directions the task named — a different memory structure and different
lattice/recurrence wiring — and no TTT inner-loop variation at all.
Three fresh, implementable mechanisms:

- **j-msmem — fixed multiscale compressive memory.** A bank of
  exponential moving averages at half-lives 1, 2, 4, 8, 16, 32
  tokens (fixed storage, no gradient inner loop) with a learned
  readout (softmax over scales + one projection, zero-init so it
  starts at exactly 0), as a parallel branch in the recall column
  after the TTT block. Structurally different from a fast weight:
  the storage is fixed and compressive, only the readout is
  learned. Anchor: Elastic Memory / HiPPO optimal compression
  (Song et al., arXiv:2602.11212, Feb 2026) + RAD compression into
  latents (arXiv:2609.09341). Params 472,048 (c1 467,946 + 4,102).
- **k-hierlat — two-level hierarchical lattice.** A coarse stream
  (dim 32) updated once per chunk from the chunk mean conditions
  the fine per-token lattice gate. The lattice itself gets a second
  timescale — a different recurrence wiring, not a different TTT
  loop. One causality fix during implementation: the coarse state
  for chunk c initially used chunk c's own mean (within-chunk leak,
  diff 2.463e-02); fixed by shifting the coarse stream one chunk
  (chunk c sees the coarse state from chunks < c), leak check then
  PASS (0.000e+00). Params 519,466 (c1 + 51,520, ~11% — report
  honestly as a confound: it gets more capacity and still loses).
- **l-seqcol — sequential columns.** The stack column reads the
  recall column's output instead of the raw embedding (parallel
  → sequential wiring). No new params (467,946, exactly c1). The
  stack and the lattice/TT T now see the same processed input
  instead of the stack seeing the raw embedding — a different way
  the stack and lattice interact.

## Results (val ppl — screen numbers compare ONLY within the screen)

| test | val | test | bpc | sec | layer | verdict |
|---|---|---|---|---|---|---|
| c1 comp101 (control, batch 1) | 8.647 | 8.565 | 3.112 | 378 | ttt | control |
| j msmem (multiscale EMA bank) | 8.697 | 8.614 | 3.121 | 348 | ttt+msmem | DEAD |
| k hierlat (hierarchical lattice) | 8.705 | 8.627 | 3.122 | 290 | ttt+hierlat | DEAD |
| l seqcol (sequential columns) | 9.047 | 8.839 | 3.178 | 281 | ttt+seqcol | DEAD |

Noise floor: ±0.08 val ppl (seed-1 control, batch 1). A candidate
"looks promising" only if it beats c1 by >0.5. All three are WORSE
than c1 (+0.050, +0.058, +0.400). Nothing advances to a GPU proof
test — consistent with the Nov 25 ~22:20 standing rule (only scale
things that are EXTREMELY promising).

## Per-candidate notes

- **j-msmem — dead, branch engages, buys nothing.** val 8.697 vs
  8.647 (+0.050, inside noise, wrong direction). Readout weights at
  eval [0.19, 0.17, 0.15, 0.13, 0.17, 0.18] — roughly uniform across
  scales, no scale dominates; state norm 30.5, so the bank holds
  content and the readout uses all of it. But a fixed compressive
  memory in parallel with the TTT block adds nothing the fast
  weight does not already provide. recon 0.463 (much better than
  control 0.824) while the LM does not move — recon is not the
  binding constraint (consistent with batches 1–3). Stack ablation
  9.224 vs full 8.697: the stack still contributes ~0.53, intact.
  Lattice diagnostics essentially identical to c1 (zero 13.499 vs
  14.258, mlp 13.345 vs 13.971, ctrl 8.928 vs 8.774).
- **k-hierlat — dead, coarse stream engages, buys nothing.**
  val 8.705 vs 8.647 (+0.058, noise, wrong direction) — and it
  loses DESPITE +11% params. Coarse gates at eval [0.28, 0.84,
  0.63, 0.29, 0.25] — varied across layers, the coarse stream is
  genuinely conditioning the fine gates. But a chunk-level coarse
  signal adds nothing on top of the per-token lattice. recon
  0.652 (better than control 0.824) while the LM does not move —
  recon is not the binding constraint. Stack ablation 9.125 vs
  full 8.705: the stack still contributes ~0.42. Lattice
  diagnostics identical to c1 (zero 14.158, mlp 13.703, ctrl
  8.813). Hierarchical lattice wiring is not a lever.
- **l-seqcol — dead, and the only one that clearly HURTS.**
  val 9.047 vs 8.647 (+0.400 — five times the noise floor, wrong
  direction). The mechanism diagnosis is unambiguous: stack
  ablation 9.059 vs full 9.047 — the stack contributes 0.012,
  i.e. nothing, when fed the recall output. Stack diag: layer0
  push rate 0.96, pop 0.0, action entropy 0.005, mean depth 61.4
  (near max) — the stack saturates, pushes everything, never
  pops. Feeding the stack the recall column's output instead of
  the raw embedding destroys what the stack does: the stack needs
  the raw token embedding to decide push/pop; on processed input
  its gates collapse to always-push. The parallel wiring (stack
  and recall both read the raw embedding) is load-bearing, not
  incidental. recon 0.511 (far better than control 0.824) while
  the LM is far worse — the strongest recon/LM dissociation yet.

## Verdict

No candidate from batch 4 is promising. Nothing advances to a GPU
proof test. The two non-TTT directions the task asked for — a
different memory structure (fixed multiscale compressive memory)
and different lattice/recurrence wiring (hierarchical lattice,
sequential columns) — both fail to move the screen, and sequential
columns actively hurt by killing the stack. The pattern across
batches 1–4 is now: the learned lattice, with the stack and recall
columns in parallel on the raw embedding, is the mechanism, and
nothing bolted onto or rewired around it at this scale moves the
LM. Four batches, twelve candidates, zero wins — the screen keeps
working as a filter (it reproduces the lattice win: c1 beats c0 by
1.47) and keeps killing everything that does not move it.

What batch 4 does rule out, concretely: (1) fixed compressive
memory in parallel with TTT — the fast weight already covers what
an EMA bank offers; (2) a coarse chunk-level lattice stream —
chunk-scale conditioning of the fine gates adds nothing; (3)
sequential columns — the stack must read the raw embedding, and
its contribution vanishes on processed input. The seqcol result
is the most informative kill of the batch: it says the parallel
stack/recall wiring is part of the mechanism itself, not an
implementation detail.

Next ideas queued (not built): anything that changes what the
lattice itself computes rather than what surrounds it — e.g. a
different lattice recurrence (not a second stream, a different
update rule), or a different stack action set — but only with a
concrete literature anchor and a falsifiable mechanism diagnostic.
The loop stays up: add a line to a new `batchN.txt` and run
`bash scripts/cpu-screen/run_cpu_screen_batch.sh`.
