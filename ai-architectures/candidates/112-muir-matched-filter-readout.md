# Candidate 112 — Muir: matched-filter readout of the fast weight

## Name
Muir transferred to comp101 — re-weight the fast weight's rows at
readout so large-norm (slow-decaying) rows cannot dominate the read.

## Core mechanism (in plain words)
Muir (arXiv:2611.08376, Nov 5, 2026) analyses Gated DeltaNet-2 and
finds state updates are far less sensitive to erasure than to writes,
and — the transferable point — slow-decaying state rows accumulate
much larger norms than fast rows, dominating the unweighted readout
and forcing stronger write-time erasure to suppress interference.
Muir re-weights state rows with a matched-filter readout gate and
reinvests the saved parameters in a wider FFN. Across 166M–1.34B it
lowers perplexity 1.8–2.0% over GDN-2 and 2.5–3.6% over Transformer,
and improves extractive recall. The other Muir pieces (fusing all
gates into one sensitivity-allocated low-rank projection, the wider
FFN, the stable large-chunk parallel update) are GDN-2-specific or
scale-specific; the readout reweighting is the piece that ports to
comp101's TTT read.

## The comp101 mapping
The base TTT read is o = q^T W with W as of the previous chunk — an
unweighted read over the dk rows, exactly the readout Muir says is
dominated by large-norm rows. The faithful minimal, zero-param form:
W_hat[i,:] = W[i,:] / sqrt(1 + ||W[i,:]||^2), applied to W at the
causal read (and the leaky read for consistency). Rows that
accumulated large norms are capped near unit norm so they cannot
dominate; small rows pass through ~unchanged, so near-empty rows
are not noise-amplified the way plain row normalisation would
amplify them. A pure function of W as of the read — no leak, no new
params. Note: the paper's exact gate form was not accessible from
the abstract alone (full text not fetched); this is the zero-param
form of the stated mechanism — if it ties, the direction is closed
rather than the gate's parametrisation being blamed.

## Why it could beat a transformer
It attacks the read, not the write — every closed leg so far changed
the update, the write gate, or the state, while the read stayed
o = q^T W. The paper's mechanism analysis is specific (row-norm
dominance in the readout) and its gains are broad (LM + recall).
The consolidation in the base TTT (slow = 0.9·slow + 0.1·W, blended
back) plausibly creates exactly the slow/fast row-norm split Muir
describes.

## What it would fail at
If the row-norm split is small at this scale (W norms may be
roughly uniform after 200 steps), the reweighting is ~identity and
nothing changes. Or the large-norm rows may carry the signal rather
than interference — capping them would then hurt. The paper's gains
are at 166M+ / long context; at d=64/seq-64 the dominance may not
have developed.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control: val 8.249
(seed 0) / 8.281 (seed 1), mean 8.265. Advance to a GPU proof test
ONLY if the two-seed mean clearly beats 8.265 (gap well beyond seed
noise ~±0.08). A tie closes the leg. Diagnostics: muir_row_scale
(mean row scale applied at eval) — near 1.0 the rows are small and
the reweighting did nothing (mechanism did not engage); well below
1.0 the large rows were capped and the readout is live.

## Prototype plan
- `models.py`: `TTTFastWeightLayer(muir=True)` — saturating row
  reweighting of W at the causal read (and leaky read); zero params.
- `comp85.py`: `--ttt-muir`, base-TTT-modifier guards (exclusive
  with every TTT swap, mixer swap, mheads, every other base
  modifier, proteus/miras/ttcd, uTTT, select, deltaproduct,
  integral, swgdn).
- `train_comp85_charlm.py`: `--ttt-muir`, `-muir` prefix,
  `ttt_muir` / `muir_row_scale` result fields.
  `scripts/leak-check.py`: `--ttt-muir`.
- Params at d=64: 488,426 EXACT (zero new params).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 488,426 EXACT; val 14.287 (perblock
  14.287); row scale 0.99992 — the reweighting is already
  ~identity at 30 steps (W row norms << 1); recon 0.555.
- CPU screen, protocol v1: seed 0 val 8.254 / test 8.247 (control
  8.249, +0.005); seed 1 val 8.281 / test 8.220 (control 8.281,
  +0.000). Two-seed mean 8.268 vs perblock mean 8.265 (+0.003).
  Row scale 0.99999 at BOTH seeds — the mechanism never engages:
  W row norms stay << 1 at this scale, so the reweighting is the
  identity and the model IS the control (recon 0.353/0.271 vs
  perblock 0.353/0.270, identical to 3 decimals).
- VERDICT: CLOSED (exact tie — and a null test, not an engaged
  tie). Muir's premise (large-norm slow rows dominating the read)
  does not exist at d=64/seq-64/200 steps; the row norms never
  grow large enough for any row reweighting to matter. A
  scale-free form (plain row normalisation) would engage, but it
  would amplify near-empty rows and test a different claim than
  the paper's. No GPU proof test.
  Files: `results/cpu-screen-g2-muir-perblock.json`,
  `results/cpu-screen-g2-muir-perblock-seed1.json`,
  `results/cpu-screen-smoke-g2-muir-perblock.json`.
