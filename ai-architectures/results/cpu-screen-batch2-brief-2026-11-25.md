# CPU screen batch 2 — Nov 25, 2026

Continuous CPU screening loop, batch 2. All runs CPU-only on this VM.
Harness: `scripts/cpu-screen/` (README.md there). Protocol v1: d=64,
seq-len 64, batch 8, steps 200, lr 5e-3, warmup 10, seed 0, WT2,
tau cosine 1.0→0.1, eval tau 0.1. ~7 min per test. All variants passed
`scripts/leak-check.py` (worst diff 0.000e+00) before running, and a
30-step smoke run confirmed finite loss and matched params (467,946 =
c1 control) for each. New flags: `--lattice-fixed-patch`,
`--ttt-sleep`, `--ttt-chunk N` (models.py / lattice.py / comp85.py /
train_comp85_charlm.py / leak-check.py).

## Results (val ppl — screen numbers compare ONLY within the screen)

| test | val | test | bpc | sec | layer | verdict |
|---|---|---|---|---|---|---|
| c1 comp101 (control, batch 1) | 8.647 | 8.565 | 3.112 | 378 | ttt | control |
| c0 plain 85 + causal TTT (batch 1) | 10.116 | 9.842 | 3.339 | 228 | ttt | control |
| d fixedpatch (fixed hierarchy) | 10.032 | 9.902 | 3.327 | 399 | ttt | DEAD — falsification |
| e sleep (SleepReplay TTT swap) | 8.651 | 8.580 | 3.113 | 397 | sleep | DEAD |
| f chunk8 (TTT chunk 8 vs 16) | 8.649 | 8.571 | 3.113 | 409 | ttt | DEAD |

Noise floor: ±0.08 val ppl (seed-1 control, batch 1). A candidate
"looks promising" only if it beats c1 by >0.5. None does. Nothing
advances to a GPU proof test — consistent with the Nov 25 ~22:20
standing rule (only scale things that are EXTREMELY promising).

## The headline: the fixed-patch control validates the lattice

d-fixedpatch is the brief §5 falsification probe, and it lands
decisively — in the direction that CONFIRMS the lattice mechanism.

The control: same model, same params (467,946), same gated
recurrence, same taps — only the lattice recurrence is driven by a
fixed sinusoidal patch code (patch=8) instead of the block input.
The hierarchy is content-independent; nothing about the input can
shape it.

- c0 (no lattice at all): 10.116
- d-fixedpatch (fixed hierarchy): 10.032
- c1 (learned lattice): 8.647

The fixed hierarchy recovers almost none of the lattice win:
10.032 vs 10.116 is a 0.084 gap, inside the ±0.08 noise floor.
The learned, content-adaptive hierarchy is worth 1.385 ppl over
the fixed one (~17× noise). The lattice win is NOT extra capacity
or a persistent channel — it is the hierarchy ADAPTING to content.
The brief §5 kill rule fires: the fixed hierarchy does not
meaningfully beat the flat baseline, so the fixed byte-hierarchy
family is crossed off — including H-Net, which is never ported.

Supporting diagnostics (all from the same trained weights):
- Lattice-zero ablation: fixedpatch 12.321 vs c1 14.258. Zeroing
  the fixed patch signal still costs 2.29 ppl (the fixed signal
  is better than nothing), but zeroing the learned lattice costs
  5.61 — the learned hierarchy carries far more.
- MLP tap (where the lattice does most of its work in c1):
  fixedpatch 11.239 vs c1 13.971. The fixed signal gives the MLP
  tap much less to work with (cost 1.21 vs 5.32).
- TTT tap: 10.032 = val in both runs — still a no-op, as in c1.
- Stack ablation: fixedpatch 13.655 vs c1 8.958. Removing the
  stack costs 3.62 ppl in the fixed run but only 0.31 in c1.
  When the lattice is weak, the model leans hard on the stack;
  when the lattice is learned, the stack barely matters. This
  corroborates the earlier finding that the win is TTT/lattice,
  not the stack — and shows the stack is a backup the model uses
  more when the lattice is weak.
- TTT recon is BETTER in the fixed run (0.654 vs 0.824) while the
  LM is much worse — recon is not the binding constraint
  (consistent with batch 1's ntp finding).
- Gates still move in the fixed run ([0.593, 0.660, 0.610, 0.413,
  0.518]) — the recurrence runs, it is just not content-driven,
  so the control is valid.

## Per-candidate notes

- **e-sleep — dead.** val 8.651 vs 8.647 (+0.004, noise). The
  mechanism DOES engage: sleep_gain 0.0221 (sleep steps reduce
  the slow-state recon loss) and sleep_slow_norm 0.184 (the slow
  state holds something). But it buys nothing on the LM. The
  gain shrank from 0.160 at the 30-step smoke to 0.022 at 200
  steps — as the slow state converges, sleep has less left to
  consolidate. The lattice diagnostics are essentially identical
  to c1 (zero 14.220 vs 14.258, mlp 13.952 vs 13.971, ctrl 8.776
  vs 8.774): sleep does not change the lattice at all. Sleep
  consolidation is real but irrelevant at this scale.
- **f-chunk8 — dead.** val 8.649 vs 8.647 (+0.002, noise).
  Chunk size 8 vs 16 changes nothing; the lattice diagnostics
  are identical to c1. TTT recon improves with smaller chunks
  (0.643 vs 0.824 — more frequent updates reconstruct better)
  but the LM does not move. Chunk size is not a lever.

## Verdict

No candidate from batch 2 is promising. Nothing advances to a GPU
proof test. But batch 2 is not a wasted batch: the fixed-patch
control is the strongest evidence yet that the learned lattice —
not capacity, not a persistent channel — is the mechanism behind
comp101's win over the transformer. That strengthens the preprint
premise (lead with the lattice / test-time training, not the stack)
and closes the H-Net / fixed-hierarchy direction per the brief.

Next ideas queued (not built): TTT-NTP + adaptlr combined (only if
one shows signal alone — neither did, deprioritised), and any fresh
mechanism from the literature search. The loop stays up: add a line
to a new `batchN.txt` and run
`bash scripts/cpu-screen/run_cpu_screen_batch.sh batchN.txt`.
