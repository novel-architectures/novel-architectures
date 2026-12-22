# Candidate G219 — Cross-stage value-residual skip (fine-to-decoder, inside the mixer)

> Ported by Cosmo, Dec 9, 2026, from the Gemini agent's design #219
> (Google Drive, "Cosmo-Gemini Comms", candidate-219-value-residual-cross-stage).
> Local number G219; the agent's number is 219. The driver's own candidate
> 201 is the char-LM attachment for 200, so agent numbers are G-prefixed
> locally to avoid collision. No screen launched, no AWS touched.

## Name

Cross-stage value-residual skip: a single gated fine-to-decoder skip
injected inside the deep decoder's mixer value projection — does the
decoder want fine reps *inside* its mixer, where 165 only tried
*around* it?

## Core mechanism (in plain words)

When fine byte representations are pooled into coarse chunks,
processed, and unpooled back to bytes, exact fine-grained byte
identity can be blurred by the coarse bottleneck. Instead of mixing
all residual streams across every layer (Hyper-Connections, closed
in 145), add a single gated value-residual skip from the fine
encoder's output directly into the deep decoder's internal mixer
value projection, giving the decoder clean access to raw local
context while the coarse pathway stays responsible for long-range
context.

## Why this, why now — and the honest prior

- The discriminator is the fusion point, and it is new. 165 tested
  the fine-stage skip as a residual-stream addition at two points:
  the decoder input (c) and the head (d) — both tied, KILLED,
  "already-there shape". 199 tested a local-conv branch at the same
  two points — both tied. G219 injects at a third point neither
  screen tried: inside each deep-decoder layer's mixer, into the
  value projection (v_l), so the skip interacts with the mixer's
  gating/state rather than bypassing it in the residual stream.
  Per-layer injection (every decoder layer) is also a different
  placement shape from 165's single addition at the input.
- The honest prior is that this ties: the 165 decoder-information
  finding ("the decoder is not the constraint") plus 199's extension
  ("the decoder is not starved for exact local n-grams either")
  make the already-there shape the most likely outcome, and the
  agent's own Kill Criterion 2 *is* the 165 shape (ties (b) within
  ±0.02 because the existing residual already carries the signal).
  The screen is worth running anyway because the fusion point is
  genuinely untested and the verdict is clean either way: a tie
  closes the decoder-information line at a third fusion point, a
  win reopens it with an attributable placement.
- Why this is not a repeat of 145 (hyper-connections): 145 widened
  the entire residual stream into N parallel lanes across all
  blocks. G219 is a single targeted value-stream skip across the
  pooling bottleneck, not a widening of the residual stream.
- Why this is not a repeat of 165: different fusion point (inside
  the mixer value projection, per layer) and different interaction
  (modulates the mixer's value input rather than adding to the
  residual stream). The *hypothesis family* (decoder wants more fine
  signal) is the same family 165/199 closed — the *mechanism* is
  not the one they tested.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params for (b) — the impl agent
verifies it, does not re-derive it).

Cross-stage value residual (arm (c) only; (a)/(b) unchanged):

Let h_enc ∈ R^{L×d} be the output of the fine pass-1 encoder
(before chunking/pooling). In each layer l of the deep decoder,
compute the standard mixer value/input v_l = W_{v,l} x_l and add a
learned gated projection from h_enc:

  v_l' = v_l + σ(g_l) ⊙ (W_{res,l} RMSNorm(h_enc))

where g_l ∈ R^d is initialized to -2.0 (σ(-2.0) ≈ 0.12) so training
starts close to 169(c).

Causality: h_enc is strictly causal (computed from positions ≤ t),
so no future leakage occurs. The impl agent verifies this with the
leak gate (see Falsification) — a causal claim is a gate claim, not
an argument.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the late-position buckets are the check
for the agent's Kill Criterion 1 (decoder starving the coarse stage
shows up late).

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) 169(c) + cross-stage value-residual skip in each deep-decoder
layer (gate init -2.0). Trains at seq-64 (800 steps) and seq-256
(200 steps) as separate legs, evaluated at its own length.

Ablation legs (eval-only, 0 steps — see the Implementation note on
the 198 lesson): each trained (c) checkpoint is evaluated a second
time at its own length with the skip forced off (gate → -inf), for
both seeds at both lengths — 8 legs. These legs train for 0 steps:
they load the saved checkpoint and evaluate it with the skip off.
The spec says 0 steps in words, not just in a comment, and the screen
script must pass 0 steps to these legs and assert `steps_executed ==
0` in the summary (the 198 lesson: run-198-screen.sh passed 50/600
steps to its eval-only legs by mistake, the summary assert caught it,
and the screen had to be repaired).

Porting note: the agent's spec did not define an ablation arm; the
off-ablation legs are a porting addition per the run's 128 lesson
(the ablation proves the mechanism — a component that ties its
ablation is decoration, the 130 lesson). The agent's Kill Criterion 2
(the skip is inert) is only decidable with them.

Diagnostic legs (not verdict arms): the Δ(T) retention check — (b)
and (c) each run one extra seq-64 leg at 1600 steps (2× the screen
length), both seeds, to measure whether the (c)-vs-(b) gap persists
when training doubles. Diagnostic only.

File count: 5 smokes + 12 training legs + 8 skip-off ablation
eval-only legs at 0 steps + 4 diagnostic extension legs = 29 result
files.

## Bars (protocol v2, computed per screen)

- Seq-64 bar: re-measured (a) seq-64 mean - 0.5. Expected 5.7737
  (from (a) 6.2737).
- Seq-256 bar: re-measured (a) seq-256 mean - 0.5. Expected 6.4980
  (from (a) 6.9980).
- The 6.46 figure in older specs is stale (172 lesson: it came from an
  older (a) mean of 6.96); the script computes 6.4980 from the
  re-measured (a). Do not quote 6.46 as the bar.

## Verdict

Decisive quantities (two-seed means, per-seed gaps alongside): (1)
the (c)-vs-(b) gap at seq-256 (positive = (c) beats (b)); (2) the
(c)-vs-(b) gap at seq-64 (positive = (c) beats (b); a loss is a
give-back); (3) the skip-off ablation gap at seq-256 (off-minus-
trained — positive = the skip carries val; the 199 spec-bug note:
write it off-minus-trained, the physically meaningful direction);
(4) the late-position bucket gap at seq-256 (buckets 3–4, (c) vs
(b) — negative = the decoder is starving the coarse stage). The
cross-screen comparisons read ONLY if (a)/(b) reproduce within
±0.10 (the anchor guard).

Porting note: the agent's win criterion is "beats 169(c) on both
screens by >= 0.05". The run's standard bands apply (0.05–0.10 =
inconclusive, < 0.05 = tie), because a 0.05 gap at screen scale is
inside seed noise (189 precedent: seed spread 0.110). The agent's
≥0.05 is therefore read as the inconclusive band, not a win.
Nothing else in the agent's criteria was changed.

- PASS: (c) beats (b) by >= 0.10 at BOTH screens AND passes both
  bars (seq-64 <= 5.7737, seq-256 <= 6.4980), with the skip-off
  ablation gap >= 0.05 at seq-256 (the skip carries the win — the
  128 rule). Propose GPU proof (Kaggle first, Dec 7 rule — AWS only
  if Kaggle cannot run it; d=128, 1500 steps, bar beat H-Net 3.713).
  Honest expectation: low (165/199 decoder-information line).
- LOCATED FINDING (in-mixer fine signal): (c) beats (b) by >= 0.10
  at seq-256 AND the give-back at seq-64 is <= 0.05 AND the skip-off
  ablation gap is >= 0.05 at seq-256 AND the late-position buckets
  do not worsen (no coarse starvation). The fusion point is
  attributable; the in-mixer placement is the difference, not the
  skip in general. Note whether it also passes the seq-256 bar.
- KILLED (decoder is not the constraint, third fusion point): (c)
  ties (b) within ±0.02 at seq-256 (the agent's Kill Criterion 2 —
  the 165 already-there shape: the existing residual already
  carries sufficient fine-stage signal), OR (c) loses to (b) by
  > 0.05 at either screen with both seeds agreeing, OR the
  late-position buckets worsen by > 0.05 at seq-256 (the agent's
  Kill Criterion 1 — the decoder leans on h_enc as a shortcut and
  starves the coarse stage of gradient). If (c) ties (b) but its
  ablation gap is >= 0.20, record the 133 shape (load-bearing skip
  that loses) instead of a plain tie.
- INCONCLUSIVE: a decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if a gap lands
  within 0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE
  rather than firing a located branch on a threshold-margin smaller
  than seed noise. If (c) beats (b) by >= 0.10 but its ablation gap
  is < 0.05, the claim is KILLED (the win is unattributed — the 130
  decoration shape) even though (c) won; record the win as
  unattributed and propose no GPU proof on it.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; (c) param
count exceeds (b) + 10% (branch cap — the skip is one projection
per decoder layer plus a gate vector, far under the cap; if the
build exceeds it, the verdict defers); skip-off (gate → -inf) does
NOT reproduce (b) bit-identically at smoke scale (init logit diff
must be 0.0 — a skip-off that changes the logits is a wiring bug,
the 138 experts-1 precedent; note the gate inits at -2.0, not 0,
so the smoke identity check is run with the gate forced to -inf,
not at init); the leak gate passes at gate → -inf but the
gate-filled run is skipped (160 lesson — a zero-init mechanism
makes the gate vacuous at init, so the gate MUST be run with the
gate filled to a mid-training value); the leaky control passes the
gate (blind gate); step cost > 3.0x the (a) smoke (operational
bound — the 163/183 lesson: if the instance re-measure contradicts
the bound by > 10%, re-base the bound from the instance
measurement, do not kill on the estimate); the (b)-(a) yardstick
lands wildly outside the v2 screens' measured range (-0.3314 /
-0.6501, ±0.15 band — a measurement the screen cannot explain,
record and defer, do not verdict on a broken yardstick); the chunk
statistics move wildly (mean chunk length changes by > 1.0 vs (b)
at either screen — the skip never feeds the router, so a move that
big is a wiring bug, not a mechanism); the ablation eval-only legs
execute steps (assert `steps_executed == 0` — the 198 lesson).

## What 165 / 199 / 145 just measured (why this is not a repeat)

- 165 measured the fine-stage skip as a residual-stream addition at
  the decoder input (c) and the head (d) — both tied. G219 injects
  at a third point neither arm tried: inside each decoder layer's
  mixer value projection, per layer.
- 199 measured a local-conv branch at the same two fusion points
  as 165 — both tied — and closed the decoder-information line for
  local detail. G219 carries the same fine signal (h_enc) but at a
  new fusion point with a different interaction (modulates the
  mixer's value input rather than adding to the residual stream).
- 145 measured hyper-connections (N parallel residual lanes across
  all blocks) and closed the static-HC axis. G219 is a single
  targeted value-stream skip, not a widening of the residual stream.

## Implementation notes for the impl agent

- New flags for the value-residual skip (impl agent names them):
  per-layer W_{res,l} + gate g_l init -2.0, injected into the
  decoder mixer value projection. The (b) arm must reproduce
  169(c) bit-identically at smoke scale with the skip forced off.
- Grad probe modeled on probe_199_grad.py: gate moves from -2.0 in
  5 steps, skip output norm nonzero, with the gate filled to a
  mid-training value fine-tune loss falls in 5 steps, skip-off
  gate → -inf init logit diff vs (b) is 0.0 bit-identical, skip
  params recorded.
- Leak gates incl. a gate-filled run (160 lesson) + leaky control
  (h_enc peeking one position ahead) FAILS.
- Smoke: (b) exact per the 199 precedent (ctrl 14.2867 / H-Net
  13.9129 / (b) 12.9701 local); (c) smoke recorded.
- Write run-G219-screen.sh modeled on run-199-screen.sh (29 files:
  5 smokes + 12 training legs + 8 skip-off ablation eval-only legs
  at 0 steps + 4 diagnostic extension legs at 1600 steps seq-64
  for (b)/(c), 2 seeds), keep summary None-guards (190 lesson),
  test_eval_loss never test_perplexity (186 lesson), fatal smoke
  asserts (188 lesson). Local verification only, no AWS touched, no
  screen launched.

## Verdict (filled by the driver after the screen)

## Result
