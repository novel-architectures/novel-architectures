# Candidate 183 — vector-quantized chunk bottleneck (VQ-H-Net)

> Big-idea round (Thomas, Dec 7, 2026). Scale rule lifted Dec 7 — the best
> new shape goes straight to a proper/proof-scale test even if it does not
> win small. Design agent, local only, no AWS touched, no screen launched.
> Spend at writing: ~$62.64 / ~$137.36 remaining of the $200 cap.

## Name

Vector-quantized chunk bottleneck — a VQ-VAE-style discrete codebook on
H-Net's chunk representations, on the 169(c) base. Each chunk's
representation is replaced by its nearest codebook vector (K = 512 codes),
trained end-to-end with a straight-through estimator and a commitment
loss. The model must discover a discrete vocabulary of chunk units.

## Core mechanism (in plain words)

H-Net compresses ~4.5 characters into one chunk representation, then
reasons over chunks. Today that representation is a continuous vector —
any point in 64-dimensional space is allowed, so the model never has to
commit to what a chunk *is*. This candidate forces a commitment: after
encoder1 pools a chunk, the representation is snapped to the nearest
entry in a learned codebook of 512 vectors. The rest of the model — the
global stage, the decoder — only ever sees codebook entries. The
codebook itself is learned alongside the model (exponential moving
average), and the gradient flows back through the snapping operation
unchanged (straight-through estimator), plus a small commitment loss
that keeps the encoder's outputs near the codes it uses. The result is
a model whose hierarchy speaks in discrete words — a learned vocabulary
of morpheme- and word-like pieces — instead of a continuous smear.

## Why it could beat the best config

The grounding is the run's own chunking evidence, and it points at
*representations*, not boundaries.

**1. The boundaries are trivial — so the structure must live in the
reps (126/151).** 126 found 95.26% of the entropy-chunker's boundaries
match a bigram baseline: the chunker learned nothing the trivial rule
didn't already do. 151 found the router chunks MORE like the bigram
rule when given pair features (agreement 0.869 vs 0.731) — feeding the
router the signal it already approximates just makes it approximate it
harder. Both kills agree from opposite directions: *where* to cut is
not where the structure lives. But nobody has ever changed *what a
chunk is*: every chunk representation in the run is a continuous
vector that can smear across meanings. A discrete codebook is the one
representational capability the control structurally lacks — it forces
each chunk to be one of K reusable units, which is exactly what a
vocabulary of morphemes/words is. If the discrete vocabulary captures
real linguistic units, the model's asymptote L∞ drops — and per
DEEP-FORMULATIONS §6, lowering L∞ is one of the only two escapes
from the convergence (the other is raising α, which 182 tests).

**2. The codebook cannot starve (138 lesson, inverted).** 138's MoE
failed because each expert saw only 25% of tokens. A codebook is the
opposite shape: every code is shared across all positions, and a
frequently-used code trains on every occurrence. There is no
per-expert data starvation to hit — the failure mode to watch is
the opposite one, codebook collapse (a few codes hogging all the
mass), and the screen has a dedicated diagnostic and kill branch
for it.

**3. The bottleneck is on the representation, not the position
(129 lesson, distinguished).** 129 forced *blank positions* to carry
information and lost — the trunk does not use blank positions well.
183 does not touch positions at all: every chunk still gets its full
representation, just quantized. The information content of the chunk
path is preserved in form (same dimension, same position); only its
*alphabet* changes from continuous to discrete. That is a different
claim from 129's, and the (d) continuous-bottleneck control is the
discriminator that separates "the bottleneck" from "the
discreteness".

## Why this is NOT a re-proposal of 126 / 140 / 128 / 129 / 151

- **Not 126 (entropy chunker) or 151 (router features).** Both are
  about *boundaries* — where to cut. 183 does not touch the router,
  the boundary rule, or the compression ratio: the chunking is
  exactly 169(c)'s, unchanged. It changes what the chunk
  *represents* after it is cut. A boundary kill does not predict a
  representation result.
- **Not 140 (bigram-conditioned input embeddings).** 140 modulated
  the *input embedding* with pair features — conditioning the
  model's input on the previous character. 183 quantizes the
  *chunk representation* deep inside the hierarchy (between
  encoder1 and encoder2), a different position, a different
  mechanism (discrete bottleneck vs FiLM-style modulation), and a
  different claim (a learned vocabulary vs input conditioning).
- **Not 128 (Engram / wtable-distilled external memory).** 128's
  table was a *frozen* distilled store, retrieved but not trained
  as a bottleneck — and the external-memory axis is closed on
  frozen tables / retrieval (kNN-A, chunk retrieval, wtable, copy
  channel 133). The VQ codebook is *trained end-to-end* as a
  bottleneck on the model's own representations: it is not
  retrieved from outside, it is not frozen, and nothing is looked
  up from a datastore. A retrieval kill does not predict a
  bottleneck result.
- **Not 129 (bottleneck-mask fillers).** 129 forced *blank
  positions* to be the channel. 183 quantizes *existing* chunk
  representations at their existing positions. No position is
  blanked, masked, or forced.
- **Not a mixer / depth / bounds variant.** The mixer (HGRN2 +
  vector, 168(d) placement), the depth (8-block encoder + deep
  decoder, 163(c)/169(c)), and the bounds (156) are all inherited
  unchanged from the 169(c) base. The ONLY change is the VQ
  bottleneck on the chunk path. If (c) ties (b), the VQ claim
  dies and the base stands untouched.

## What it would fail at

- **Codebook collapse (the classic VQ failure).** The model may
  use only a handful of codes and ignore the rest — then the
  bottleneck is a ~3-bit channel and the model loses information
  it used to have. The screen measures usage entropy directly and
  kills on it (see the verdict rule).
- **The quantization may cost more than the vocabulary buys.**
  Snapping a continuous rep to the nearest code throws away
  information (the quantization error); if the vocabulary is not
  real — if chunks do not cluster into reusable units at this
  scale — the error dominates and (c) loses to (b).
- **The commitment loss is a non-CE loss term.** 134 showed aux
  losses dilute the trunk gradient. The commitment loss is not a
  prediction loss (it predicts nothing; it only keeps the encoder
  near the codes), and it is small by construction — but if its
  magnitude is comparable to CE, the dilution shape could recur.
  The impl must log its magnitude (it should stay ≪ CE), and the
  (d) control — which carries the same bottleneck shape without
  quantization and without the commitment loss — separates the two.
- The honest expectation is INCONCLUSIVE/small: the realistic
  lever is 0.05–0.15, and the screen's product is deciding
  whether a discrete chunk vocabulary is a real lever at screen
  scale, plus the first codebook-usage measurement in the run.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-256.
- Codebook collapse: usage entropy < 30% of max (log2 512 = 9
  bits; < 2.7 bits) at end of training — the vocabulary is not
  real, it is a few codes.
- (c) ≈ (d) within 0.05 at seq-256 — the bottleneck, not the
  discreteness, is doing whatever is happening (or nothing is).
- The commitment loss magnitude is comparable to CE (≥ 10% of
  the CE loss) — the dilution shape, and the screen's verdict is
  confounded by a loss-side effect, not a representation effect.
- (c) beats (b) at seq-64 only and loses at seq-256 — the
  quantization helps short context by hurting long (a trade).

## Falsifiable prediction

Gaps vs the (b) replication anchor, 169(c), protocol v2 (5.9423
seq-64 / 6.3479 seq-256). All gaps are two-seed means.

- (c) beats (b) by **≥ 0.10 at seq-256** with ≤ 0.05 give-back
  at seq-64, AND codebook usage entropy is **≥ 70% of max**
  (≥ 6.3 of 9 bits — the vocabulary is genuinely used), AND (c)
  beats (d) by **≥ 0.10 at seq-256** (the discreteness, not just
  the bottleneck, is the mechanism).
- The quantization error (mean ||z − e||²) falls over training
  (the encoder commits to the codes) while usage entropy stays
  high — the two diagnostics must move together; error falling
  while entropy collapses is the collapse shape, not a win.

## Architecture (hard requirements)

- **Base.** 169(c) exactly: 168(d) mixed-pass encoder (HGRN2
  pass 1 + vector mLSTM pass 2, enc1-only second pass) + 163
  deep decoder. The (b) arm reproduces 169(c) 5.9423 / 6.3479
  within ±0.10 before anything is added (the impl verifies this
  first, 170 precedent).
- **Where the bottleneck sits.** On the pooled chunk
  representations between encoder1 and encoder2 — the
  representations that feed the global stage. One code per chunk.
  The h_enc1 skip connection to the decoder (165 deviation (a):
  `h_dec = h_up1 + h_enc1`) is UNCHANGED — the fine path stays
  continuous; only the coarse (chunk) path is quantized. The
  decoder therefore sees quantized-derived features through the
  hierarchy and continuous fine features through the skip, and
  the screen measures whether the discrete coarse path helps.
- **The codebook.** K = 512 codes, code dimension = chunk-rep
  dimension (64 at screen scale). Codebook params 512 × 64 =
  32,768 (+2.77% over (b)'s 1,183,952 — under the +20%
  deferral threshold). Updated by exponential moving average
  (decay 0.99, standard VQ-VAE); the exact update rule is
  recorded by the impl. Codes are initialized from the encoder's
  own chunk reps on a warm-up batch (k-means-style init, not
  random — random init invites collapse; the init method is
  recorded).
- **Gradient.** Straight-through estimator: the forward uses the
  quantized rep, the backward passes the gradient through to the
  encoder unchanged. Commitment loss β = 0.25 × ||z −
  sg[e]||², added to the training loss, logged per leg (its
  magnitude must stay ≪ CE — see the falsification list).
- **What is NOT changed.** The router, the chunking, the mixer,
  the depth, the bounds, the decoder, the training recipe (AdamW,
  same lr schedule as (b)). The ONLY change is the VQ bottleneck
  on the chunk path (+ the commitment loss term).

## Arms (protocol v2, tokens-matched, WikiText primary)

- (a) Matched H-Net — control, replication anchor: seq-64 6.2737
  (6.2486 / 6.2989), seq-256 6.9980 (6.9631 / 7.0329) (reproduced
  exactly by every screen since 167).
- (b) 169(c) — replication anchor: seq-64 5.9423 (5.9315 /
  5.9532), seq-256 6.3479 (6.3562 / 6.3396). Best seq-64 config;
  the base.
- (c) (b) + VQ chunk bottleneck, K = 512 — primary.
- (d) (b) + continuous bottleneck — mechanism control: a linear
  projection of the chunk rep to the same dimension and back
  (64→64→64, 8,192 params, no quantization, no codebook, no
  commitment loss) at the exact same place. If (c) beats (d),
  the discreteness is the mechanism; if (c) ≈ (d), the
  bottleneck is.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly. 21 result files
(5 smokes + 16 legs), filenames `cpu-screen-183-*`. Params: (c)
1,216,720 (+2.77% over (b)); (d) 1,192,144 (+0.69%); (c)−(d) =
24,576 (+2.06%) — all within the +20% band, no deferral.

## Bars

- Seq-64 bar = re-measured (a) seq-64 mean − 0.5 ppl per screen
  (expected 5.7737).
- Seq-256 bar = re-measured (a) seq-256 mean − 0.5 ppl per screen
  (expected 6.4980 — the 172 correction: 6.9980 − 0.5, NOT the
  stale 6.46 figure; do not quote 6.46 as the bar).
- The bars are computed per screen from the landed (a) legs, never
  assumed.

## Verdict rule

- **PASS** if (c) passes BOTH per-screen bars AND beats (b) by
  ≥ 0.10 at seq-256 AND beats (d) by ≥ 0.10 at seq-256 AND usage
  entropy ≥ 6.3 bits AND ≤ 0.05 give-back at seq-64. A PASS
  proposes a GPU proof at d=128/1500 (bar: beat H-Net 3.713, lr
  probe first, second seed if within ~0.15 — the 128-proof
  protocol). Near-unreachable by construction (needs seq-64 ≤
  5.7737) — the rule form is standard, the expectation is not a
  pass.
- **LOCATED FINDING** if (c) beats (b) AND (d) by ≥ 0.10 at
  seq-256 with usage entropy ≥ 6.3 bits and ≤ 0.05 give-back at
  seq-64, but (c) fails a bar — record which screen(s) the
  discrete-vocabulary win holds at and whether (c) beats 163(c)
  6.3043 seq-256 / 5.9436 seq-64. OR if (c) beats (b) by ≥ 0.10
  at seq-256 with high entropy but (c) ≈ (d) — the finding is
  "the bottleneck wins, discreteness unresolved", with the flat
  (c)-vs-(d) gap recorded.
- **KILLED** if (c) ties or loses to (b) at seq-256 (< 0.05), or
  usage entropy < 2.7 bits at end of training (codebook collapse
  — the classic VQ failure, recorded as the kill reason, not just
  the val gap), or (c) ≈ (d) within 0.05 at seq-256 while (c)
  beats (b) by < 0.10 (the bottleneck, not discreteness, and the
  gain is sub-threshold), or (c) gains ≥ 0.10 at seq-64 but loses
  ≥ 0.05 at seq-256 (trade).
- **INCONCLUSIVE** if (c) beats (b) by 0.05–0.10 at seq-256 with
  usage entropy ≥ 6.3 bits. No third seed owed (156/158
  precedent). If entropy lands 2.7–6.3 bits (partial use), the
  verdict is INCONCLUSIVE on the vocabulary claim regardless of
  the val gap — the mechanism is half-engaged and the screen
  cannot separate "small vocabulary" from "wrong vocabulary".
- **No PASS branch can fire on a single screen.** Honest
  expectation (stated before the screen): most likely
  INCONCLUSIVE/small — realistic lever 0.05–0.15. The screen's
  product is the codebook-usage measurement plus the decision
  whether a discrete chunk vocabulary is a real lever at screen
  scale.

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-183-screen.sh`;
  seq-64 legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags;
  leaky controls must FAIL (gate not blind), including a
  peeking-codebook leaky control (the codebook reading a future
  chunk's rep) on (c). Quantization is per-chunk and causal by
  construction (a chunk's code depends only on that chunk's rep,
  which depends only on tokens ≤ the chunk end) — the gate is
  the proof, not the argument. The gate runs on the actual flags
  — a gate run without the VQ flags does not count.
- Grad probe PASS (see Implementation). The probe MUST assert:
  the codebook is used (usage entropy > 0 at smoke scale, codes
  move under training); the straight-through gradient reaches the
  encoder (encoder grads nonzero with the bottleneck on);
  flags-off reproduces (b) bit-identically; and the commitment
  loss magnitude is logged and ≪ CE at probe scale.
- **Codebook diagnostics (mandatory).** Every leg's result JSON
  carries `vq_usage_entropy_bits`, `vq_codes_used` (of 512),
  `vq_quant_error` (mean ||z − e||²), and
  `vq_commit_loss` (mean commitment loss), and the summary block
  prints, per arm and per screen, the (c)-vs-(b) and (c)-vs-(d)
  gaps alongside the entropy and error. The instrument check
  (usage entropy computed from the logged code counts vs the
  reported value, within ±0.05 bits) runs in the summary block,
  172 precedent.
- Smoke30s: control smoke 14.2867 exact; (a) 13.9129 exact; (b)
  12.9853 reproduces 169(c) exactly; (c)/(d) recorded, not
  asserted (new mechanism — the smoke value is a measurement,
  not an anchor). Step-cost bound 3.0× vs the (a) control (the
  169(c) base is ~2.5×; VQ adds a nearest-neighbour lookup, so
  the cost should stay ~2.5–2.7×; if it does not, the impl is
  wrong). The bound is set from the start (163 precedent), not
  relaxed mid-screen.
- Replication anchors: (a) reproduces 6.2737 / 6.9980 within
  ±0.10; (b) reproduces 169(c) 5.9423 / 6.3479 within ±0.10. If
  either fails, the screen stops (replication-anchor failure,
  not a kill).
- **Param accounting (mandatory).** The screen script asserts
  from the result JSONs before the legs: (c) − (b) = +32,768
  (+2.77%); (d) − (b) = +8,192 (+0.69%); both within ±20% of
  (b). If either lands outside ±20%, the verdict is DEFERRED
  (the standing param-accounting rule).

## Implementation (Q-impl-183, local only)

### What is already built (verify, do NOT re-derive)

- The 169(c) base: all flag combinations verified by 169/170/171
  (164(c) flags + `--hnet-enc1-vector-mlstm
  --hnet-enc1-vector-mlstm-scope pass2` +
  `--hnet-dec-loop-unshared`). The (b) arm reproduces 169(c)
  exactly — verify FIRST, before anything is added (170
  precedent).
- The screen protocol, leak gate, and probe pattern are reused
  as-is.

### What must change / be done

- New module `prototypes/torch_lab/vq.py`: a `VectorQuantizer`
  (codebook K = 512, EMA update decay 0.99, straight-through
  estimator, commitment loss β = 0.25, usage-count logging),
  wired into `hnet.py` on the pooled chunk reps between
  encoder1 and encoder2 (one code per chunk; the h_enc1 skip to
  the decoder is untouched). Flags in `train_hnet_charlm.py`
  (e.g. `--hnet-vq` + `--hnet-vq-k 512` + `--hnet-vq-beta
  0.25` + `--hnet-vq-continuous` for the (d) control + leaky
  variant for the gate). The codebook init (from the encoder's
  own chunk reps on a warm-up batch) is recorded here by the
  impl agent, with the exact method.
- Grad probe `probe_183_grad.py` modeled on `probe_169_grad.py`:
  (b) reproduces 169(c) numbers exactly first; the codebook-use
  assertions (entropy > 0, codes move, encoder grads nonzero
  with the bottleneck on); flags-off bit-identical to (b);
  commitment-loss magnitude logged; regressions
  `probe_169_grad.py` re-run PASS with identical numbers.
- Leak gates re-run with the actual flags for all four arms
  (PASS 0.000e+00; peeking-codebook leaky control FAILS).
- Smoke30s re-measured for all four arms (control 14.2867 exact,
  (a) 13.9129 exact, (b) 12.9853 = 169(c), (c)/(d) recorded).
- `run-183-screen.sh` modeled on `run-169-screen.sh` (5 smokes +
  16 legs = 21 result files), with the protocol-v2 source line +
  `screen_protocol_assert`, the param assertions, the codebook
  diagnostics in the summary block, and the replication-anchor
  checks. The launch spec's sync_files MUST include
  `scripts/cpu-screen/screen-protocol.sh` AND every file the impl
  touches (177/181 lesson: the sync set must list EVERY touched
  file, and the screen agent must md5-verify the full sync list
  before launch).
- Record the exact parameter counts of all four arms in the
  candidate file, plus spec deviations (a)–(h) as needed. Local
  verification only, no AWS touched.

### Proof-scale test (if the screen passes — scale rule lifted Dec 7)

- d=128, 1500 steps, seq-256, same protocol as the 128 proof (lr
  probe first, full run at that lr, second seed if within ~0.15
  of the bar). Bar: beat H-Net 3.713 (control 3.942).
- The codebook at proof scale is K = 512, same as the screen
  (the vocabulary size is a property of the language, not the
  scale — no re-tuning owed; if the proof shows collapse at
  d=128, that is a finding, not a re-tune).
- Estimated proof cost ~$5–10 (128's proof ran ~4.2h / ~$4.43
  for two seeds + lr probes; the VQ lookup is cheap). The driver
  checks the budget before launch (spent ~$62.64, remaining
  ~$137.36).

## NOT included (with reasons)

- **Router / boundary changes (126/151).** Closed. The chunking
  is 169(c)'s, unchanged — 183 changes what chunks represent,
  not where they are cut.
- **Bigram input conditioning (140).** Closed. Different position
  (input vs chunk path), different mechanism (modulation vs
  discrete bottleneck).
- **Frozen tables / external-memory retrieval (128/133).** Closed.
  The codebook is trained end-to-end as a bottleneck, not
  retrieved from a frozen store.
- **Bottleneck-mask fillers (129).** Closed. No position is
  blanked or forced; existing reps are quantized in place.
- **Mixer swaps in any position.** Closed. The mixer is inherited
  unchanged from 169(c).
- **Decoder-depth / decloop variants (163/169/171).** Measured on
  three bases (depth wins on two, unresolved on one, then killed
  by the paired re-screen). The decoder is inherited unchanged.
- **Enc2 second pass (164/170).** Decorative on both configs.
  Inherited as-is (absent).
- **A second VQ on the decoder path / the fine path.** One
  bottleneck, one place — a second quantization in the same
  screen would confound which one did anything. A decoder-side
  VQ is a follow-up only if (c) passes.
- **Larger codebook (K = 2048 / 4096).** A bigger codebook is a
  capacity knob, and 138 closed capacity at screen scale; K =
  512 is the test of whether discreteness helps at all. A K
  sweep is a follow-up only if (c) passes with high entropy.
- **Gumbel-softmax / soft quantization.** A soft relaxation
  would confound "discreteness" with "a different nonlinearity"
  — the screen's discriminator is hard quantization vs the
  continuous control. Soft VQ is a follow-up only if hard VQ
  passes.
- **Muon / optimiser swap (147/154).** Closed in every scope.
  Same AdamW recipe as (b).
- **Longer training / double-length screen (173).** Closed.
  Protocol-v2 lengths only.
- **Code-domain screen.** 183 is a WikiText-architecture
  candidate; a code secondary is a follow-up only if the
  WikiText screen passes.

## Launch (Q-screen-183)

- Fire-and-forget via `scripts/cpu-screen/run-183-screen.sh`;
  the launch spec's sync_files MUST include
  `scripts/cpu-screen/screen-protocol.sh` and every file the
  impl touches. Est. ~2.0–2.4h screens / ~$1.40–1.90 (same shape
  as 169/170; spans ~4 driver ticks — collect every tick).

## Verdict

(To be filled by the driver when the screen closes.)
