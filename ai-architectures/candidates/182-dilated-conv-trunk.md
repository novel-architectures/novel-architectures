# Candidate 182 — pure dilated causal-convolution trunk (WaveNet/ByteNet-style)

> Big-idea round (Thomas, Dec 7, 2026). Scale rule lifted Dec 7 — the best
> new shape goes straight to a proper/proof-scale test even if it does not
> win small. Design agent, local only, no AWS touched, no screen launched.
> Spend at writing: ~$62.64 / ~$137.36 remaining of the $200 cap.

## Name

Dilated causal-convolution trunk — a WaveNet/ByteNet-style stack of gated
dilated causal convolutions with residual and skip connections, as the
WHOLE model. No attention, no recurrence, no TTT state, no H-Net
hierarchy, no chunking, no router.

## Core mechanism (in plain words)

The model is a stack of 14 causal convolution layers. Each layer looks at
the last few characters through a "dilation" — layer 1 looks at adjacent
chars, layer 2 skips one, layer 3 skips three, and so on, doubling each
time, so the top layer sees ~500 characters back while every layer only
ever touches 3 positions directly. Each layer has a gate (one convolution
decides what passes, another decides how much) and a residual connection,
and every layer also sends a "skip" signal straight to the output head, so
the head sees all scales at once. That is the whole model: characters in,
next-character distribution out. Nothing is stored across positions except
through the convolutions themselves — there is no state to carry, no
attention to attend, no chunk to route.

## Why it could beat the best config

Two separate reasons, both grounded in the run's own measurements — and
both are about the L∞/α bar in DEEP-FORMULATIONS §6, not about another
0.1 of speed.

**1. The horizon match (§5).** The 172 bucket diagnostic says the
effective horizon is ≈ 100 chars and most of the value is in the first
16. Every model in the run so far pays for *unbounded* context: the TTT
state, the H-Net hierarchy, the chunk machinery all spend capacity on
context beyond the useful horizon, and the run's own lesson is that the
extra machinery buys nothing (mixer axis closed in every position,
state-expansion capped, carry-over actively harmful at seq-64). A
dilated-conv trunk has a *fixed* receptive field — it can see exactly
the window and nothing beyond it, by construction. If the useful
horizon really is ~100 chars, a model that spends zero capacity beyond
it should beat a model that wastes capacity there. The receptive field
is the mechanism, and the screen tests it directly (see the ablation
profile below).

**2. The α argument — weight sharing across positions.** Every located
gain in the run is a training-speed advantage (§4), and the speed
limit the run keeps hitting is per-parameter data starvation: 138's
experts each saw only 25% of tokens and starved; 132's slow state got
shut off; 143's matrix collapsed. A convolution shares its weights
across *every* position in *every* step — each filter trains on all
409,600 positions per leg, not on a slice of them. That is the opposite
of the starvation shape: it is the one architecture in the run whose
parameters all see all the data. If any mechanism raises α
(asymptotically faster learning that persists past 800 steps), it is
this one — and 173's gap-decay law is exactly the test that would
show it, because a higher-α model keeps its gap as T grows instead
of watching it decay.

## Why this is NOT a re-proposal of 131 / 141 / 143 / 149 / 150

- **Not 131 (Hyena long convolution as a mixer).** 131 kept the TTT
  state and swapped only the mixer inside comp101 — the long
  convolution was one component among others, and the TTT state did
  the long-range work. 182 has no TTT state at all: the conv stack
  IS the model. The claim is different too: 131 asked "is a long
  conv a better mixer than attention?"; 182 asks "does a model with
  NO state and a FIXED horizon beat a stateful model when the useful
  horizon is ~100 chars?" 131 never tested that question — it could
  not, because its TTT state was still there.
- **Not 141 (Mamba-3 SSM trunk) or 143 (mLSTM matrix trunk).** Both
  are *recurrent-state* trunks — they keep a state that is updated
  per token. 182 has no state. A convolution is not a recurrence:
  it re-reads the raw past at every position instead of compressing
  it into a state, so there is no state to collapse (143's rank
  2.33–2.81 failure cannot happen), no gate to shut (132's failure
  cannot happen), and no carry to pollute (181's failure cannot
  happen). The failure modes of the recurrent family do not apply.
- **Not 149/150 (conv as a component).** The short causal conv
  before Q/K/V was tested twice as a *component* inside H-Net
  (149's GDN conv-off tied, 150's HGRN2 conv-off tied) — and both
  times it was a small add-on to a model whose long-range machinery
  was already there. 182 is the conv as the *whole* model, with the
  long-range machinery removed. A component tie does not predict a
  trunk result: 150's HGRN2-as-a-component also tied inside H-Net
  while beating the control as a trunk (145).
- **Not a mixer swap.** The closed list bans "mixer swaps in any
  position" — swapping one mixer for another inside comp101 or
  H-Net. 182 swaps the *entire trunk family*: there is no mixer
  position left to swap in, because there is no attention, no TTT,
  and no H-Net. If this screen ties, the trunk-family axis closes
  with a measurement; it does not close by assertion from 131.

## What it would fail at

- The perblock control's local attention is hard to beat at short
  horizons (131/141/143 all lost to it), and a conv trunk is a
  *local* model by construction — if local attention already
  extracts everything the first ~100 chars offer, the conv ties.
- The receptive field is fixed: at seq-256 the model sees the whole
  window, but it cannot use *more* than the window, and it cannot
  adapt its horizon per position. If the (small) seq-256 gains of
  the located findings come from adaptive horizon use, the conv
  cannot reproduce them.
- Depth: 14 layers of conv is shallow next to the 8-block encoder +
  deep decoder of 163(c)/169(c). If depth-in-the-fine-stage (161/164)
  is doing work the conv cannot do in 14 layers, the conv loses on
  composition, not on horizon.
- The honest expectation is a KILL: every new trunk family so far
  has tied or lost. The screen's product is the receptive-field
  profile — a question the run has never asked, because every prior
  trunk had infinite or expanding context.

## What would falsify it (a test that could kill it)

- (b) ties or loses to (a) at either screen.
- The ablation profile is flat: (c) (RF 63) ties (b) at seq-256, or
  (d) (RF 29) ties (b) at either screen — the receptive field is not
  the mechanism, the conv is just another trunk that ties.
- The ablation profile is *inverted*: (c) beats (b) at seq-256 (a
  shorter horizon wins — the horizon story is backwards).
- The timescale signature is ≤ 0 (the gain, if any, concentrates at
  seq-64, not seq-256 — the horizon story predicts the opposite).
- The probe's horizon assertion fails: perturbing input beyond the
  receptive field changes the logits (the conv is not causal / not
  horizon-limited as specified).

## Falsifiable prediction

Gaps vs the (a) replication anchor, matched H-Net, protocol v2
(6.2737 seq-64 / 6.9980 seq-256). All gaps are two-seed means.

- (b) beats (a) by **≥ 0.10 at seq-256** with ≤ 0.05 give-back at
  seq-64, AND the receptive-field profile holds: (c) (RF 63) ties
  (b) within 0.05 at seq-64 (its field covers a 64-window) but
  loses to (b) by **≥ 0.10 at seq-256** (its field covers only the
  last 63 chars of a 256-window), AND (d) (RF 29) loses to (b) by
  **≥ 0.10 at both screens** (its field covers neither window).
  Timescale signature (seq-256 gain minus seq-64 gain) > 0.
- If (b) beats (a) by ≥ 0.10 at seq-256 but the ablation profile is
  flat, the win is a conv-trunk win, not a horizon win — recorded
  as a LOCATED FINDING on the trunk, with the horizon claim
  unresolved.

## Architecture (hard requirements)

- **Layers.** 14 causal convolution layers, kernel size 3, channel
  width d (screen scale d = 64, tuned by the impl so (b) totals
  the perblock control within ±20% — see Parameter counts).
- **Dilation schedule (arm (b), primary).** Dilations cycle
  [1, 2, 4, 8, 16, 32, 64] twice (14 layers). Receptive field =
  1 + (3−1)·(127 + 127) = **509 chars** — covers the whole seq-256
  window and the whole seq-64 window, with headroom. The field is
  FIXED: no layer sees beyond 509 chars back, by construction.
- **Gated activation (WaveNet-style).** Each layer computes a filter
  convolution and a gate convolution (both k=3, same dilation) and
  outputs tanh(W_f ∗ x) ⊙ sigmoid(W_g ∗ x). A 1×1 convolution then
  maps back to d channels for the residual.
- **Residual + skip.** Each layer adds its output to its input
  (residual). Each layer also sends a 1×1-projected copy to a skip
  sum; the head reads the SUM of all skips (all scales at once),
  through a 1×1 → ReLU → 1×1 head to logits. No other path to the
  head exists.
- **Causality (hard).** Every convolution is strictly causal
  (position t sees only positions ≤ t). Implementation MUST use the
  explicit lower-triangular Toeplitz multiply (the 131 lesson) —
  never FFT on a complex tensor in a hot loop (the 141 lesson:
  complex exp is ~70× slower on CPU). The leak gate is the proof,
  not the argument: the gate must PASS at 0.000e+00 and a leaky
  control (a conv peeking one position ahead) must FAIL.
- **What is NOT in the model.** No attention of any kind. No
  recurrent state. No TTT update. No chunking, no router, no
  hierarchy, no MoE, no aux loss, no positional encoding (the
  dilations carry position implicitly — a conv at dilation d only
  ever sees fixed offsets). No dropout, no weight decay changes
  (same training recipe as the control: AdamW, same lr schedule —
  the ONLY change is the trunk).
- **Training recipe.** Identical to the control legs (same batch,
  same steps, same lr) — the screen compares trunks, not recipes.
  If the conv trunk diverges at the control lr, the impl runs the
  standard lr probe (the standing fair-scoring rule) and records
  it; the screen runs at the probed lr.

## Arms (protocol v2, tokens-matched, WikiText primary)

- (a) Matched H-Net — control, replication anchor: seq-64 6.2737
  (6.2486 / 6.2989), seq-256 6.9980 (6.9631 / 7.0329) (reproduced
  exactly by every screen since 167).
- (b) Dilated-conv trunk, RF 509 — primary.
- (c) Dilated-conv trunk, RF 63 — receptive-field ablation: 14
  layers, dilations cycling [1, 2, 4] (Σd = 31, RF = 1 + 2·31 =
  63). Same depth, same width, same parameter count as (b) — the
  ONLY difference is the dilation schedule. If the horizon is the
  mechanism, (c) ties (b) at seq-64 and loses at seq-256.
- (d) Dilated-conv trunk, RF 29 — local-only control: 14 layers,
  all dilation 1 (Σd = 14, RF = 1 + 2·14 = 29). Same depth, same
  width, same parameter count as (b). If the horizon is the
  mechanism, (d) loses to (b) at both screens.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly. 21 result files
(5 smokes + 16 legs), filenames `cpu-screen-182-*`. Params:
(c)/(d) are param-identical to (b) by construction (dilation does
not change parameter count); (b) is tuned to the control within
±20% (see below).

## Bars

- Seq-64 bar = re-measured (a) seq-64 mean − 0.5 ppl per screen
  (expected 5.7737).
- Seq-256 bar = re-measured (a) seq-256 mean − 0.5 ppl per screen
  (expected 6.4980 — the 172 correction: 6.9980 − 0.5, NOT the
  stale 6.46 figure from the older (a) mean of 6.96; do not quote
  6.46 as the bar).
- The bars are computed per screen from the landed (a) legs, never
  assumed.

## Verdict rule

- **PASS** if (b) beats (a) by ≥ 0.10 at seq-256 AND (b) beats (a)
  by ≥ 0.10 at seq-64 AND the ablation profile holds ((c) ties
  (b) within 0.05 at seq-64 and loses by ≥ 0.10 at seq-256; (d)
  loses to (b) by ≥ 0.10 at both screens) AND (b) passes BOTH
  per-screen bars. A PASS proposes a GPU proof at d=128/1500
  (bar: beat H-Net 3.713, lr probe first, second seed if within
  ~0.15 — the 128-proof protocol). Near-unreachable by
  construction (needs seq-64 ≤ 5.7737) — the rule form is
  standard, the expectation is not a pass.
- **LOCATED FINDING** if (b) beats (a) by ≥ 0.10 at seq-256 with
  ≤ 0.05 give-back at seq-64 AND the ablation profile holds (the
  horizon is the mechanism), but (b) fails a bar — record which
  screen(s) the horizon win holds at. OR if (b) beats (a) by
  ≥ 0.10 at seq-256 but the ablation profile is FLAT — the finding
  is "conv trunk wins, horizon claim unresolved", with the flat
  profile recorded.
- **KILLED** if (b) ties or loses to (a) at seq-256 (< 0.05), or
  the ablation profile is flat while (b) ties (a) (the receptive
  field is not the mechanism — the conv is just another trunk
  that ties, and the trunk-family axis closes with a
  measurement), or (b) gains ≥ 0.10 at seq-64 but loses ≥ 0.05
  at seq-256 (trade — the 167 reversal shape, in the opposite
  direction from the prediction).
- **INCONCLUSIVE** if (b) beats (a) by 0.05–0.10 at seq-256. No
  third seed owed (156/158 precedent).
- **No PASS branch can fire on a single screen.** Honest
  expectation (stated before the screen): most likely KILLED —
  every new trunk family so far has tied or lost, and the
  perblock control's local attention is hard to beat. The
  screen's product is the receptive-field profile: whether a
  fixed-horizon model beats a stateful model when the useful
  horizon is ~100 chars. A screen that returns "(b) ties (a)
  and the ablation profile is flat" is a decided question, not a
  wasted test (176 precedent).

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-182-screen.sh`;
  seq-64 legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags;
  leaky controls must FAIL (gate not blind), including a
  peeking-conv leaky control (a conv with one future tap) on (b).
  The gate runs on the conv trunk's actual flags — a gate run
  without the conv flags does not count.
- Grad probe PASS (see Implementation). The probe MUST assert the
  horizon: perturbing the input at distance > RF from position t
  does not change the logits at t (within 1e-6), and perturbing
  within RF does change them. This is the probe's decisive
  assertion for this candidate — a conv trunk whose horizon
  assertion fails is not the specified model.
- **Receptive-field reporting (mandatory).** Every leg's result
  JSON carries `receptive_field` (509 / 63 / 29) and the summary
  block prints, per arm and per screen, the (c)-vs-(b) and
  (d)-vs-(b) gaps with the predicted profile alongside (tie at
  seq-64 / loss at seq-256 for (c); loss at both for (d)).
- Smoke30s: control smoke 14.2867 exact; (a) 13.9129 exact; (b)
  recorded, not asserted (new trunk — the smoke value is a
  measurement, not an anchor); (c)/(d) recorded. Step-cost bound
  2.0× vs the (a) control (convs are cheap — a > 2× cost would
  mean a pathological build, e.g. FFT conv; the bound is set from
  the start, not relaxed mid-screen).
- Replication anchors: (a) reproduces 6.2737 / 6.9980 within
  ±0.10. If (a) fails, the screen stops (replication-anchor
  failure, not a kill).
- **Param accounting (mandatory).** The screen script asserts
  from the result JSONs before the legs: (b) totals the perblock
  control (488,426) within ±20% (390,741–586,111); (c) and (d)
  equal (b) exactly (dilation changes no parameter). If (b) lands
  outside ±20%, the verdict is DEFERRED (the standing
  param-accounting rule) — the screen still runs, the numbers
  still land, but no PASS/LOCATED branch fires.

## Implementation (Q-impl-182, local only)

### What is already built (verify, do NOT re-derive)

- Nothing for this trunk. The control trainers
  (`prototypes/torch_lab/train_comp85_charlm.py`,
  `train_hnet_charlm.py`), the screen protocol
  (`scripts/cpu-screen/screen-protocol.sh`), the leak gate
  (`scripts/leak-check.py`), and the probe pattern
  (`probe_141_grad.py`, `probe_143_grad.py`) are reused as-is.

### What was done (Q-impl-182, Dec 7, 2026 ~05:35 EST — DONE, driver-verified pending)

- New module `prototypes/torch_lab/dilated_conv.py`:
  `DilatedConvTrunk` (gated dilated causal conv stack, residual
  + skip, 1×1 head) with an explicit lower-triangular Toeplitz
  causal convolution — each dilated conv is the per-tap
  shifted-stack sum y = Σ_j S_{j·dil} x W_j^T (the Toeplitz
  multiply factored by lag; cross-checked against F.conv1d
  with left padding, max err 5.96e-07, float rounding only).
  NEVER FFT. Module self-test passes: Toeplitz == conv1d,
  causality exactly 0.0, leaky moves logits (0.713), params
  500,713, RFs 509/63/29.
- Flags in the comp101 trainer (`train_comp85_charlm.py`):
  `--conv-trunk` + `--conv-width` (default 56) +
  `--conv-dilations <list>` + `--conv-layers` (default 14) +
  `--conv-leaky`. Pure replacement trunk (same guards as the
  141 hybrid: no `--lattice` / `--causal-ttt` / diffqk; the
  dilation list and the leaky flag imply the trunk; the list
  length must equal `--conv-layers` or the trainer raises).
  Result JSONs carry `conv_trunk`, `conv_width`,
  `conv_dilations`, `conv_layers`, `conv_leaky`,
  `conv_receptive_field`, `last_conv_gate_mean`,
  `last_conv_skip_norm`; the adaptation string records the
  trunk. The default (flags-off) path is untouched —
  verified by the probe's in-process smoke (see below).
- Grad probe `probe_182_grad.py` (modeled on
  `probe_141_grad.py`): PROBE PASS, log
  `logs/probe-182-grad.log`. (b) params 500,713, RF 509;
  (c) 500,713 / RF 63; (d) 500,713 / RF 29. HORIZON assertion
  holds on all three arms: perturbing beyond RF leaves
  logits unchanged at exactly 0.000e+00; perturbing within
  RF moves them ((b) 1.192e-07, (c) 8.941e-08, (d)
  8.941e-08 — small at random init through 14 gated layers,
  nonzero as asserted). Leaky moves logits (0.531). Gate
  mean 0.5025, skip norm 3.2906 at init. All conv grads
  nonzero at step 0 (filter/gate/res/skip layer 0 and 13,
  in-proj, head1, head2, embedding). Loss 7.095 -> 3.891
  same-batch over 5 steps. Flags-off smoke via the trainer:
  val 14.2867 exact (14.286703723200207). Step cost 0.281
  s/step at probe scale.
- Leak gates re-run with the ACTUAL flags for all four arms
  (logs `logs/leak-182-{b,c,d,leaky}.log`): (b) PASS
  0.000e+00, (c) PASS 0.000e+00, (d) PASS 0.000e+00;
  peeking-conv leaky control (`--conv-trunk --conv-leaky`)
  FAILS, worst diff 2.125e-01 (exit 1). The gate is not
  blind, and the PASS lines now print the conv flags
  (`conv-trunk=True conv-width=56 conv-dilations=...`).
- Smoke30s re-measured (result JSONs
  `results/cpu-screen-182-*-smoke30.json`, logs in `logs/`):
  control 14.2867 exact (14.286703723200207, params
  488,426); (a) H-Net 13.9129 exact (13.912883944909236,
  params 875,120, 0.499 s/step steady); (b) 17.1186
  (17.118589381040884, params 500,713, RF 509, gate 0.4290,
  skip 25.7637, 0.163 s/step); (c) 17.5658
  (17.56576770148517, params 500,713, RF 63, gate 0.4428,
  skip 28.2834, 0.163 s/step); (d) 16.7212
  (16.721223989981578, params 500,713, RF 29, gate 0.4658,
  skip 28.3979, 0.167 s/step). Conv arms run 0.19–0.20x
  the H-Net control per step (seconds/steps_executed) —
  well inside the 2.0x bound. A 5-step seq-256 (b) leg also
  runs clean (val 486.0016 cold start, params 500,713,
  RF 509, gate 0.5149, skip 11.1494).
- `scripts/cpu-screen/run-182-screen.sh` (modeled on
  `run-169-screen.sh`, `bash -n` clean): protocol-v2 source +
  `screen_protocol_assert`, flag-presence checks, 5 smokes +
  16 legs = 21 result files, leak gates with actual flags +
  peeking-conv leaky control, grad probe, per-arm smoke
  JSON assertions (dilations, RF, params 500,713, gate in
  (0, 1), skip > 0), param-band + param-equality +
  step-cost checks before the legs, replication anchors
  ((a) 6.2737 / 6.9980 ±0.10), receptive-field reporting in
  the summary block ((c)-vs-(b) and (d)-vs-(b) gaps per
  screen with the predicted profile alongside, timescale
  signature, per-arm gate/skip means, step costs). The
  assertion blocks were verified against the local smoke
  JSONs (all PASS). No preview leg was run — the screen
  decides; the smokes + probe + seq-256 5-step check cover
  the trainer path at both sequence lengths.
- Launch spec sync_files MUST include
  `scripts/cpu-screen/screen-protocol.sh` AND every file
  the impl touched (177/181 lesson — the sync set must list
  EVERY touched file): `prototypes/torch_lab/dilated_conv.py`
  (new), `prototypes/torch_lab/train_comp85_charlm.py`,
  `prototypes/torch_lab/probe_182_grad.py` (new),
  `scripts/leak-check.py`,
  `scripts/cpu-screen/run-182-screen.sh` (new),
  `scripts/cpu-screen/screen-protocol.sh` (dependency, not
  modified). The screen agent must md5-verify the full
  sync list before launch.
- Progress record: `logs/impl-182.md`. Local verification
  only, no AWS touched.

### Parameter counts (d=64, width 56 — measured from the result JSONs)

| arm | dilations | RF | params | vs control 488,426 |
|-----|-----------|----|--------|-------------------|
| (b) | [1,2,4,8,16,32,64]x2 | 509 | 500,713 | +12,287 (+2.52%) |
| (c) | [1,2,4] cycling | 63 | 500,713 | +12,287 (+2.52%) |
| (d) | [1]x14 | 29 | 500,713 | +12,287 (+2.52%) |

Breakdown of (b) 500,713: embedding 73,792 + in-proj 3,640
+ 14 layers x 25,312 (filter 9,464 + gate 9,464 + res 1x1
3,192 + skip 1x1 3,192) + head1 3,192 + head2 65,721.
(c)-(b) = (d)-(b) = 0 exactly. (b) sits inside the ±20%
band (390,741–586,111). (a) matched H-Net: 875,120.

### Spec deviations (a)–(h)

- (a) **Internal width 56, not 64.** The spec fixes the
  screen scale at d=64 and delegates the width tuning to
  the impl ("the exact width and counts are recorded here").
  At width 64 the trunk totals 615,233 (+26% — outside
  the ±20% band), so the trunk runs at internal width 56
  with a 1×1 in-proj from the d=64 embedding and the head
  reading the width-56 skip sum. The trainer's d stays 64
  and the embedding stays d=64; only the conv layers and
  the head run at 56. All three arms share the width, so
  the (c)/(d) comparisons stay unconfounded.
- (b) **The 1×1 head's second 1×1 IS the vocab projection.**
  The spec's head is "1×1 → ReLU → 1×1 to logits": head1
  is width→width, head2 is width→vocab. There is no
  separate mqar_head matrix beyond head2 (`mqar_head` is
  an alias of head2 for trainer-compat; the MTP path that
  would read it is never combined with this trunk).
- (c) **No final LayerNorm.** The spec does not mention
  one, so none was added — the skip sum goes straight to
  head1. Observation (not a fix): the skip-sum norm grows
  from 3.29 at init to ~26–28 by step 30 (a sum of 14
  projections), and the gate mean drifts from 0.50 to
  0.43–0.47 over the same 30 steps. Training is healthy
  (loss falls, grads flow at every layer), so nothing was
  changed; the screen's end-of-training gate/skip means
  are the watch, not the smoke values.
- (d) **Leaky control peeks through the filter conv only.**
  The spec asks for "a conv peeking one position ahead":
  in leaky mode every layer's FILTER conv reads a
  forward-shifted input (x[t+1]); the gate conv stays
  causal. One peeking path is enough — the gate FAILS at
  0.2125, so the control proves what it must.
- (e) **Toeplitz factored by lag.** The spec requires "the
  explicit lower-triangular Toeplitz multiply": each
  dilated conv is implemented as y = Σ_j S_{j·dil} x W_j^T
  (the Toeplitz multiply factored into its three lag
  shifts — exactly lower-triangular, exact zeros before
  the sequence start). Cross-checked against F.conv1d with
  left padding using the flipped kernel (conv1d
  cross-correlates; the flip is a reparametrisation, the
  weights are learned): max err 5.96e-07, float rounding
  only.
- (f) **Probe's flags-off check runs the trainer
  in-process.** Instead of a separate CLI smoke, the probe
  calls `run_charlm85` directly with the screen script's
  control-smoke flags (steps=30, batch 8, seq 64, lr 5e-3,
  warmup 10, lattice + causal-ttt + headread-perblock) and
  asserts the returned val rounds to 14.2867. The result
  lands as `results/probe-182-flags-off-smoke30.json` —
  not one of the 21 screen files, so it cannot confuse the
  collect count.
- (g) **Step-cost measure is seconds/steps_executed.**
  The comp101 trainer writes no `steady_s_per_step`
  (only the H-Net trainer does), so the screen script's
  cost check compares seconds/steps_executed on both
  sides — the conv arms against the H-Net control smoke
  on the same measure. Locally 0.163/0.163/0.167 vs 0.843
  s/step (0.19–0.20x), inside the 2.0x bound.
- (h) **Smoke-scale ordering is a measurement, not an
  anchor.** At 30 steps (d) 16.7212 < (b) 17.1186 < (c)
  17.5658 — the local-only arm reads best cold. No bar
  was set on the smoke values (the spec asserts only the
  control 14.2867 and (a) 13.9129); the screen decides.
  No preview leg was run for the same reason — the
  screen's 800/200-step legs are the measurement.

### Proof-scale test (if the screen passes — scale rule lifted Dec 7)

- d=128, 1500 steps, seq-256, same protocol as the 128 proof (lr
  probe first, full run at that lr, second seed if within ~0.15
  of the bar). Bar: beat H-Net 3.713 (control 3.942).
- The dilation schedule at proof scale is the SAME as the screen
  (RF 509 covers the proof window exactly as it covers the
  screen window — no re-tuning owed). If the proof trainer runs a
  longer window than 256, the impl re-derives the schedule so
  RF ≥ window length and records it; the screen verdict does not
  depend on this.
- Estimated proof cost ~$5–10 (128's proof ran ~4.2h / ~$4.43
  for two seeds + lr probes; the conv trunk is cheaper per step
  than the Engram model). The driver checks the budget before
  launch (spent ~$62.64, remaining ~$137.36).

## NOT included (with reasons)

- **Hyena / long-filter convolution as a mixer (131).** Tested
  and killed as a mixer inside a TTT model. 182 is not a mixer
  swap — it is a trunk with no TTT state. Re-proposing 131's
  exact arm would be a repeat; 182's arms are different models.
- **SSM / selective-scan trunk (141).** Killed as a standalone
  trunk; a stateful trunk. 182 has no state.
- **Matrix / vector mLSTM mixer (143/153/167/168).** Killed or
  located in every position; all recurrent-state mechanisms.
  182 has no recurrent state for a matrix to collapse in.
- **H-Net3 / a third hierarchy stage.** More of the same
  hierarchy — a variation on H-Net, not a new shape. The depth
  findings say the coarse stage has little left to compose
  (enc2 depth decorative, 164/170), so a third stage is
  predicted to tie, and it is not a new architecture.
- **Multi-scale / two-stream conv (130 shape).** 130 killed two
  chunked streams; a two-scale conv stack would be the same
  composition failure in conv form. One stack, one horizon.
- **Attention + conv hybrid.** A hybrid would confound the
  question (is it the conv or the attention?) — the screen's
  product is the pure-conv answer. A hybrid is a follow-up only
  if (b) passes.
- **Gated residual / ReZero on the conv trunk (160).** 160
  killed signed per-block gates on the comp101 trunk; adding
  them to a new trunk in the same screen would confound the
  trunk verdict with the gate verdict.
- **Longer training / double-length screen (173).** 173 closed
  the length direction: gaps shrink on doubling. 182 is tested
  at protocol-v2 lengths only; a longer screen is not owed.
- **Code-domain screen.** 182 is a WikiText-architecture
  candidate; a code secondary is a follow-up only if the
  WikiText screen passes (the code puzzle is a different
  question, and 175 showed the WikiText-best configs already
  transfer to code).
- **Muon / optimiser swap (147/154).** Closed in every scope.
  The conv trunk trains under AdamW, same recipe as the
  control — the screen compares trunks, not optimisers.

## Launch (Q-screen-182)

- Fire-and-forget via `scripts/cpu-screen/run-182-screen.sh`;
  the launch spec's sync_files MUST include
  `scripts/cpu-screen/screen-protocol.sh` and every file the
  impl touched. Est. ~1.5–2.0h screens / ~$1.00–1.50 (the conv
  trunk is cheaper per step than the H-Net arms; spans ~4 driver
  ticks — collect every tick).

## Verdict

(To be filled by the driver when the screen closes.)
