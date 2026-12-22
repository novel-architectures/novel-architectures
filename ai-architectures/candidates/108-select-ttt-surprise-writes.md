# Candidate 108 — Select-TTT: surprise-weighted fast-weight writes

> Numbering note: originally filed as candidate 104; renumbered to
> 108 on Nov 28, 2026 with the uTTT file (candidate-number race
> with a sibling worker's H-Net candidate 103 — see
> candidates/107-uttt-dense-shared-memory.md). This is the CPU
> screen-track worker's third leg (Nov 28, 2026), from the task queue
> (Select-TTT, arXiv:2610.36794).

## Name
Select-TTT adapted to LM — weight fast-weight writes by prediction
surprise, on comp101+perblock.

## Core mechanism (in plain words)
In-Place TTT writes every chunk with equal strength, so irrelevant
content dilutes query-relevant information in the fast-weight memory.
Select-TTT (Wu et al., arXiv:2610.36794, Oct 2026) scales each chunk's
write strength by its relevance to the user query — read from the
frozen output head as the probability mass a chunk's hidden states
assign to the query tokens, turned into learning-rate multipliers by
a temperature-scaled softmax. No supervision, no new parameters.

## The LM adaptation (no query exists)
An LM has no query, so the adaptation weights writes by PREDICTION
SURPRISE: the per-token reconstruction residual r_t = mean_dv resid^2
— what the fast weight, as of the previous chunk, fails to predict.
Surprising tokens carry the novel information the NEXT chunk will need
to read, so they get a stronger write; routine tokens the memory
already predicts get a weaker one. Weights are relative to the chunk's
own median (w_t = 0.5 + 0.5*tanh((r_t - median_c(r)) / (std_c(r)+eps)),
bounded in (0,1), mean ~0.5), normalised by mean(w) so the total step
size matches the base update. Deliberately NOT a softmax over chunks:
that would let a later chunk's surprise move an earlier chunk's write
(a leak). Only the current chunk's (k, v) and W as of the previous
chunk are used — the same data as the base update.

## Why it could beat a transformer
It changes WHAT the fast weight stores (novel information first)
rather than its size or update rule — orthogonal to every closed leg,
which all changed the memory's form. The paper's evidence is
long-context QA (two benchmarks, two backbones), not perplexity; the
LM screen is the honest test of whether the mechanism transfers.

## What it would fail at
Char-level surprise at 200 steps is noisy — the same worry that killed
the surprise-gated lattice variant (batch 3's surgate tied at 8.652).
If the weights never separate surprising from routine tokens, the
mechanism is a no-op. Also, the paper's relevance signal is about the
QUERY, not surprise; surprise is a proxy, and it may not correlate
with what future tokens need.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. Diagnostics: select_w_mean
(~0.5 by construction) and select_w_frac_high (fraction of tokens
with w > 0.75) — if frac_high is near 0.5 the gate never separates
and the mechanism did not engage.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(select=True)` — per-token weights
  in the chunk loop (see candidate header); zero new params.
- `comp85.py`: `--ttt-select`, base-TTT-modifier guards (exclusive
  with every TTT swap, mixer swap, mheads, every other base modifier,
  proteus/miras/ttcd, uTTT).
- `train_comp85_charlm.py`: `--ttt-select`, `-select` prefix,
  `ttt_select` / `select_w_mean` / `select_w_frac_high` result
  fields. `scripts/leak-check.py`: `--ttt-select`.
- Params at d=64: 488,426 — EXACTLY perblock (zero new params).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,426 EXACT; val 14.2867 (perblock
  14.2867 — differs only in the 5th decimal, as with TTCD's smoke;
  the 30-step val is insensitive to base-layer modifiers);
  select_w_mean 0.502, select_w_frac_high 0.340 (weights DO
  separate); recon 0.629.
- CPU screen, protocol v1: seed 0 val 8.254 / test 8.247 (control
  8.249, +0.005); seed 1 val 8.276 / test 8.224 (control 8.281,
  -0.005). Two-seed mean 8.265 vs perblock mean 8.265 (0.000 — an
  exact tie). Weights engage (w_mean 0.510 / 0.544, frac_high
  0.283 / 0.346); recon improves a lot (0.218 / 0.292 vs perblock
  0.353 / 0.270) while LM ties — another recon/LM dissociation.
- VERDICT: CLOSED (exact tie). Surprise-weighting the writes buys
  nothing on LM at this scale. No GPU proof test.
  Files: `results/cpu-screen-f1-select-perblock.json`,
  `results/cpu-screen-f1-select-perblock-seed1.json`,
  `results/cpu-screen-smoke-f1-select-perblock.json`.
