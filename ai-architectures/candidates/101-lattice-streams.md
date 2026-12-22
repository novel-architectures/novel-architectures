# Candidate 101 — Lattice Streams (persistent per-layer horizontal latent state, a new scaling axis)

> Numbering note: numbers verified free in the LOCAL list (`candidates/`)
> before writing — the list ends at 97 (98–100 and 102 are the other
> phase-20 candidates). Check the REPO list before claiming, per phase
> 19's collision lesson. This is the phase-20 researcher's third pick:
> the week's best new mechanism, transferred into 85's hybrid.

## Name
Lattice Streams (each block carries a small persistent latent that runs
recurrently along time — not depth — and conditions the block's read,
MLP and the stack controller)

## Core mechanism (in plain words)
85 scales by width, and width stopped working (Matrix 30: d=1536 is
worse than d=192). Latent Lattice Language Models (Duggal et al.,
arXiv:2611.21608, Nov 16) scale by a different axis: the number of
active computational states a model maintains. Each layer gets a
horizontal latent stream — a small state (in the paper, per-layer
latents) that persists across tokens and runs recurrently along time,
alongside the vertical residual stream that flows through depth. The
latents directly condition the vertical stream's attention, KV-cache
writes, MLP computation and decoding. Unlike hybrid Transformer-SSM
architectures, whose recurrent states serve as internal memory for
sequence mixing, the lattice latents are computational states: they
condition what the layer does, not just what it remembers. A 406M
Lattice model lowers FineWeb-Edu val ppl 15.41 -> 14.40 over a matched
Transformer, and Lattice-GDN beats pure baselines with 4x larger
native states — persistent per-layer state is a complementary axis for
scaling.

The transfer into 85: each block of the hybrid gets one lattice state
`z` (dim 64, zero-init at sequence start), updated once per token by a
small gated recurrence `z <- (1-g)*z + g*tanh(W_z [h; z])` where `h`
is the block's input and `g = sigmoid(W_g [h; z])` is a learned gate.
The lattice conditions the block in three places: (1) it is
concatenated to the TTT layer's query projection input, so the fast
weight's read is conditioned on the persistent state; (2) it is added
(projected) to the block MLP's input; (3) in the stack layers, it is
concatenated to the stack controller's input, so the push/pop policy
sees the persistent state as well as the current token and the stack
top. The lattice is a NEW state, not a replacement: the TTT fast
weight, the stack and the trunk all stay as they are. One variable
changes from 85: the per-block lattice and its three conditioning
taps. Total new params at d=128: ~2 blocks × (64×(128+64) + small) ≈
30k — under 3% of the model.

Why this is different from just adding another recurrent layer: a
recurrent layer's state IS its output — it replaces the mixing. The
lattice never replaces anything; it is a side channel that conditions
the existing mechanisms. And it is different from the TTT fast weight:
the fast weight resets/blends every 16-token chunk, while the lattice
persists across the whole sequence with a learned gate, so it can
carry slow information (topic, regime, long-range state) that the
chunked fast weight washes out. The two states have different
timescales by construction, which is the point: 85 currently has one
timescale in its memory (16-token chunks) plus the unbounded stack,
and nothing in between.

## Why it could beat a transformer
- It adds a scaling axis that is not width. Matrix 30 showed width
  stopped working; the Lattice paper shows state count works where
  width doesn't (Lattice-GDN beats baselines with 4x larger native
  states). If 85's scale failure is "the trunk grows but the state
  doesn't", adding persistent per-layer state is the direct repair —
  and it is testable at d=128 first, where a win cannot be confused
  with a width effect.
- It gives the stack controller a slow signal it currently lacks. The
  controller sees only the current token, the stack top and two
  counters (SCMLayer input: d + push_dim + n_counters). On real text
  it barely pops (pop ~0.1% on text) and layer 0 dies at scale — the
  controller has no information about the slow context that would
  tell it WHEN to push or pop. The lattice carries exactly that: a
  gated persistent summary of the sequence so far. If the controller
  is information-starved rather than capacity-starved, the lattice
  fixes it without touching the executor (which 79 showed is not the
  problem — the controller is).
- It composes with the existing wins instead of replacing them. The
  TTT fast weight keeps its chunk adaptation, the stack keeps its
  discrete memory, the trunk keeps its capacity; the lattice only
  conditions them. If the gains are additive — the paper's
  Lattice+hyper-connections result (15.41 -> 13.61) says lattice
  gains compose with other enhancements — the hybrid lands under
  2.26 at d=128, and the d=192 probe then asks whether the lattice
  also repairs the scale curve.
- The failure is informative. If the lattice does not move WT2 at
  d=128, persistent per-layer state is not the missing axis, and the
  scale failure is narrowed to 99's capacity claim or 100's recipe
  claim. If it moves WT2 but layer-0 depth stays 0, the lattice
  helped the TTT/trunk half, not the stack — recorded as such.

## What it would fail at
- The lattice could be redundant with the TTT fast weight. Both are
  persistent states updated per token/chunk; the lattice's slow
  timescale may just re-derive what the fast weight's slow
  consolidation state already holds (the TTT layer blends the fast
  weight into a slow delta-rule state each chunk). The diagnostic is
  the ablation: lattice on vs lattice zeroed at eval (the lattice
  can be zeroed without retraining — it is an additive conditioning
  input). If zeroing the lattice at eval costs < 0.05 ppl, the
  lattice is decoration — KILLED on its own diagnosis, whatever the
  headline says.
- The gate could collapse to a constant (always open or always shut),
  making the lattice either a copy of the input or a frozen vector.
  Log the mean gate value per layer: if it saturates at ~0 or ~1 on
  both layers, the lattice is not functioning as a state — the
  follow-up is a gate regulariser, not a headline claim.
- The stack-controller tap could be the only load-bearing one, or
  none of them. The three taps (TTT query, MLP, controller) are
  ablated individually at eval (zero each tap's lattice input): the
  verdict names which tap matters. If only the MLP tap matters, the
  lattice is just a bigger MLP by another name — WEAKENED PASS.
- Cost: the lattice adds a small recurrence per token per block
  (sequential over T=128, not parallelisable across time). At d=128
  on local CPU this is cheap; the d=192/d=1536 probes are Kaggle
  and are gated on the d=128 pass (see falsifier). Do not burn a
  Kaggle probe on a d=128 fail.

## What would falsify it (a test that could kill it)
- d=128 gate (mandatory, FIRST, local CPU): 85 + lattice, d=128,
  1500 steps, seed 0, 85's exact recipe otherwise. Bars: WT2 val ppl
  < 2.264 (85's number) AND joint guard (59's falsifier verbatim —
  rcopy >= 90%, MQAR > 46.7%, parity len 32 > 80% in one model) AND
  lattice-zero ablation >= 0.05 ppl (the lattice must be
  load-bearing). If val >= 2.264, KILLED — persistent per-layer state
  does not move the LM crown at d=128. If val < 2.264 but the
  ablation is < 0.05, KILLED on its own diagnosis (decoration).
- d=192 scale probe (only if the d=128 gate passes, Kaggle T4):
  85 + lattice, d=192, 3000 steps, seed 0, 88's recipe. Bar: WT2 val
  ppl < 1.810 (88's number) at matched-or-fewer total params than 88
  (the lattice adds ~30k params at d=128, ~45k at d=192 — report the
  count; if the probe needs MORE params than 88 to beat 1.81, the
  win is a width win, not a lattice win — WEAKENED PASS). Also
  report layer-0 mean depth: if it revives (> 2.0) the lattice
  helped the stack; if it stays ~0 the lattice helped the TTT/trunk
  half.
- Tap ablations (mandatory, report them): zero each of the three
  conditioning taps individually at eval on the d=128 gate model and
  report the val ppl cost. The verdict names the load-bearing tap(s).
  If only the MLP tap matters, WEAKENED PASS (bigger-MLP reading).
- Gate diagnostic (mandatory, report it): mean lattice gate value
  per layer on WT2 eval. Must sit in (0.05, 0.95) on at least one
  layer — a saturated gate means the lattice is not functioning as
  a state.
- Verdict rule (stated up front): d=128 val < 2.264 AND joint guard
  holds AND lattice ablation >= 0.05 = PASS (persistent per-layer
  state buys LM perplexity in the hybrid). d=128 passes and d=192
  < 1.810 = strong PASS (the lattice also repairs the scale curve).
  d=128 fails = KILLED, no Kaggle probe. Headline passes with
  ablation < 0.05 = KILLED on its own diagnosis. Only the MLP tap
  matters = WEAKENED PASS.

## Prototype plan
- Model: `comp85.py` gains a `LatticeStream` module per block:
  `z (B, 64)` zero-init per sequence; update `g =
  sigmoid(W_g [h; z])`, `z <- (1-g)*z + g*tanh(W_z [h; z])` once
  per token (loop over T, as the stack layer already does); taps:
  TTT query input `[h; z]` (project back to dk), MLP input `h +
  W_m z`, stack controller input `[x; top; counters; z]`
  (controller input dim grows by 64 — new linear, trained from
  scratch). Behind a `--lattice` flag (flag off = 85 exactly —
  verify by reproducing 85's d=128 WT2 val 2.26 before running the
  gate). Wire checkpoint.py from the first build (`--resume` +
  `--ckpt-interval`).
- Trainer: `train_comp85_charlm.py` + the flag for the LM leg;
  `train_comp85_joint.py` (or the 85 joint trainer) + the flag for
  the joint guard. Log per-eval: val ppl, lattice gate means per
  layer, layer-0/1 mean depth, and the three tap ablations at the
  end. Results `results/torch-comp101-charlm-d128-wt2.json`,
  `results/torch-comp101-joint.json`, and the d=192 probe file if
  it runs.
- Smoke test: d=128, 200 steps, seed 0, lattice on. Criteria:
  finite loss, val ppl < 90 (the usual charlm smoke bar), lattice
  gate means in (0.05, 0.95), layer-0 push rate > 0.
- Headline: d=128 gate (1500 steps, local CPU, ~30–40 min at the
  measured charlm rate) + joint guard, then the d=192 Kaggle probe
  (~1 h) only if the gate passes. Claim the job in comms/tasks.md
  before building. One training at a time (box rule).
- Cost control: worst case ≈ 1 h local CPU (gate + joint) + ~1 h
  Kaggle (d=192 probe). If the d=128 gate fails, total cost is ~1 h
  local and the candidate is dead.

## Sources
- Duggal et al. 2026, Latent Lattice Language Models,
  arXiv:2611.21608 (abstract read this session): per-layer
  horizontal latent streams; 406M Lattice 15.41 -> 14.40
  FineWeb-Edu val ppl; Lattice-GDN beats pure baselines with 4x
  larger native states; gains compose with hyper-connections.
- Candidate 85: WT2 val ppl 2.264 at d=128 — the base and the bar.
- Candidate 88: WT2 val 1.810 at d=192 — the scale-probe bar.
- Candidate 79: hard execution KILLED — the controller, not the
  executor, is the binding constraint; the lattice feeds the
  controller.
- Allen-Zhu 2026, arXiv:2611.24963 (abstract read): Canon local
  mixing saves ~30% tokens at 8B — recorded as the follow-up if
  101 lands without beating 2.26 (a local-mixing tap on the lattice
  input, not a separate candidate now, to avoid confounding 101).

## Result (fill in only after running it)
