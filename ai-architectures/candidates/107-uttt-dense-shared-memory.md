# Candidate 107 — uTTT-Dense: one fast-weight memory shared across all layers

> Numbering note: originally filed as candidate 103; renumbered to
> 107 on Nov 28, 2026 after a race with a sibling worker's H-Net
> candidate 103 (candidates/103-hnet-dynamic-chunking.md, filed
> first at 15:31 UTC). Code comments, batch files and this file were
> renumbered 103→107 the same day; logs from the original runs keep
> the old number. This is the CPU screen-track worker's first leg
> (Nov 28, 2026), from the Nov 28 research report §2 (uTTT,
> arXiv:2610.05484, rank 2).

## Name
uTTT-Dense on comp101+perblock — one shared fast-weight memory applied
at every layer, backbone params layer-specific.

## Core mechanism (in plain words)
In the paper every layer owns a private fast-weight memory, so depth
just multiplies memories. uTTT gives all layers ONE shared memory
(uTTT-Dense: the whole shared memory applied at every layer), while
backbone parameters stay layer-specific. The shared memory then recurs
over two dimensions — time and depth — so a write by a deep layer in
one chunk can be read by a shallow layer in the next chunk. At fixed
total state budget this amplifies the load-bearing component (the fast
weight) instead of duplicating it.

## Why it could beat a transformer
It directly amplifies the fast weight at fixed total state — exactly
the constraint at 1–16M params. The paper reports RULER 8.5 → 15.5 at
124M (+2.6 pts over layer-private at equal state/compute), and
uTTT-Dense keeps per-layer compute with 1/8 the state.

## What it would fail at
Retrieval is the paper's evidence, not plain perplexity; the gain may
not show in short-context WikiText-2 ppl. Sharing one memory across
layers that also share/recycle blocks (TRM) could interact badly — the
same memory being written many times per token across depths.

## The comp101 problem, and what was actually built
comp101 has exactly ONE TTT layer (one `TTTFastWeightLayer` in one
block; the other four blocks are TwoHop x2 + SCM x2). Six prior design
docs therefore called uTTT "vacuous" on this base. The faithful
chunk-major form of the paper — for each chunk, apply all layers in
depth order with the shared W persisting — cannot be built on comp101
without a large refactor: the TwoHop / SCM / lattice blocks are
whole-sequence modules with internal sequential state, so they cannot
be stepped chunk-by-chunk.

What was built instead (flag `--ttt-uttt`, Nov 28 2026) is the
layer-major form the base permits: a TTT site is added after EACH of
the five blocks (recall TwoHop x2, the base TTT block, stack SCM x2),
each site with its OWN q/k/v/o projections (layer-specific backbone
params, dk=dv=32, chunk 16, causal read-before-update) but all
reading ONE shared memory — the union of the sites' fast weights.
Concretely, at site l, chunk c, the read is
`q^T (W_l + sum_{l'<l} W_{l'}[c-1])`: the site's own fast weight (past
chunks only) PLUS every earlier site's fast-weight snapshot as of the
previous chunk. Each site writes only its own W_l. Every term in the
read contains writes from chunks < c only, so the construction is
causal by construction (leak gate must still PASS before the screen
counts).

## What this implementation does NOT test (honest limitation)
The deep→shallow direction of the paper is missing: in layer-major
execution a shallow site runs before the deeper sites have written
anything, so no site ever reads a deeper site's writes — information
flows shallow→deep only. The paper's "a deep layer's write read by a
shallow layer in the next chunk" needs chunk-major execution, which
comp101's blocks do not support. A tie here therefore closes the
shared-READ half at this scale, not the full paper. A win would still
be real evidence that cross-layer memory sharing helps.

## What would falsify it (a test that could kill it)
CPU screen, protocol v1 (d=64, seq 64, 200 steps, lr 5e-3, WT2,
seeds 0 and 1) on comp101+perblock. True perblock control (from
`results/cpu-screen-cd-headread-perblock*.json`): val 8.249 (seed 0) /
8.281 (seed 1), mean 8.265. (Note: the brief's "8.360/8.352" is the
STE candidate's numbers, misattributed as the baseline — the real
control files say 8.249/8.281.) Advance to a GPU proof test ONLY if
the two-seed mean clearly beats 8.265 (gap well beyond seed noise
~±0.08). A tie closes the leg.

## Prototype plan
- `models.py`: `TTTFastWeightLayer` gains `uttt_peers` (list of
  earlier sites) + per-chunk W snapshots (`chunk_snapshots`, reset
  each forward). Causal read adds the peers' snapshot[c-1]; W is
  snapshotted after each chunk's update+consolidation. No new
  learned params in the layer itself.
- `comp85.py`: `--ttt-uttt` builds 4 added sites (own projections,
  created LAST so base weights at the same seed are unchanged),
  wires `uttt_peers` in depth order, applies each site as a residual
  branch after its block (`h = h + site(h)`). Requires
  `--causal-ttt`; mutually exclusive with every TTT swap and every
  base-TTT modifier (mheads/adaptlr/twotime/ntp/decay/surgate/
  proteus/miras/ttcd/mix_*).
- `train_comp85_charlm.py`: `--ttt-uttt` flag, `-uttt` name prefix,
  `ttt_uttt` result field. `scripts/leak-check.py`: `--ttt-uttt`.
- Params at d=64: 488,426 + 4 x 8,193 = 521,198 expected (+6.7%;
  the four sites' own projections — inherent to the design, since
  the paper's baseline already has per-layer projections and
  comp101's base has only one TTT).

## Result (fill in only after running it)
- Leak gate: PASS 0.000e+00 at both cuts.
- Smoke (30 steps): params 521,198 EXACT; val 14.256 (perblock
  14.287); peer-read norm 2.151 (shared read live).
- CPU screen, protocol v1: seed 0 val 8.277 / test 8.266 (control
  8.249, +0.028); seed 1 val 8.279 / test 8.231 (control 8.281,
  -0.002). Two-seed mean 8.278 vs perblock mean 8.265 (+0.013).
  Peer norm 1.085 / 1.667. Recon 0.535 / 0.488 (WORSE than
  perblock's 0.353 / 0.270 — the shared read makes the base TTT's
  own reconstruction less clean).
- VERDICT: CLOSED (tie). The shared read engages but buys nothing
  on LM. This closes the shared-READ half of uTTT at this scale;
  the deep-to-shallow direction was never tested (needs chunk-major
  execution — see the honest limitation above). No GPU proof test.
  Files: `results/cpu-screen-f0-uttt-perblock.json`,
  `results/cpu-screen-f0-uttt-perblock-seed1.json`,
  `results/cpu-screen-smoke-f0-uttt-perblock.json`.
