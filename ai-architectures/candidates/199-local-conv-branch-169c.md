# Candidate 199 — Local-conv parallel branch on 169(c): an RF29 detail path beside the chunked encoder

> Design batch 199, Dec 9, 2026 (~15:30 EST). Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> ONE screen-shaped candidate this round (199) plus one toy-prototype
> candidate (200) — see logs/design-199.md for why these two survive
> scrutiny and what was rejected.

## Name

Local-conv parallel branch on 169(c): a never-chunked RF29 detail path
running beside the chunked encoder — does exact local context buy
anything the stateful fine reps blur away?

## Core mechanism (in plain words)

H-Net's encoder chunks the character stream and the decoder reads chunk
reps plus fine reps. The fine reps (`h_enc1`) are per-character, but they
are produced by a *stateful* mixer (HGRN2) whose per-character output mixes
long-range state — within-chunk order is blurred by the state, and the
chunking itself discards it. This candidate adds a second, stateless path:
a single depthwise causal convolution with a 29-character receptive field,
running on the raw character stream in parallel with the encoder and fused
into the decoder side with a zero-init gate. It never chunks, never
recurs, never attends — it is a pure function of the last 29 characters.
If the decoder is starved for exact local n-grams, the branch buys
perplexity exactly where local order matters; if the stateful fine reps
already carry everything the head can use, the branch ties and the
decoder-information question closes for local detail too.

## Why this, why now

- This is the one positive trunk-family signal in the run that was never
  used as a component. 182's RF29 arm beat matched H-Net at seq-256 by
  0.283 while tying seq-64 — the only fixed-horizon signal besides H-Net
  itself — and the RF profile ran monotone: shorter horizon was better
  at both screens ((d) RF29 > (c) RF63 > (b) RF509). 141's short-kernel
  ablation won by 0.156 over the long kernel. The useful horizon is
  short, and it has only ever been tested as a *trunk* (182), where it
  still failed both bars. This screen tests it as an *addition* to the
  best config, not as a replacement for it.
- The decoder side is the right place because 165 settled the
  information question for chunked reps and left the local-detail
  question open. 165 showed the decoder is not information-starved for
  fine *chunked* reps: adding raw `h_enc1` at the decoder input (a
  reweighting) and at the head (genuinely new reps) both tied (b)
  within 0.05. But `h_enc1` is a stateful representation — it is the
  same kind of signal the decoder already has, passed through the same
  mixer. A stateless local conv is a different *kind* of signal at the
  same two fusion points, so 165's tie does not predict this screen.
- The counter-evidence is named first, because it is strong, and it is
  the run's own composition lesson. 135 put the best readout on the
  best trunk and tied; 150 put the best mixer inside the best model
  and beat matched H-Net by only 0.074/0.152. Compositions of two good
  things tie-or-barely-beat more often than they add. And 150's conv-off
  arm tied the primary by 0.009 — the short causal conv *inside* HGRN2
  is not the ingredient there. The honest prior is that the branch ties
  (the composition lesson) and the most likely outcome is KILLED. The
  screen is designed to fail cleanly and attributably if so: the
  conv-off ablation legs decide whether a tie is a dead branch or a
  load-bearing branch that loses (the 133 shape).
- The second counter-consideration: 140's bigram conditioning already
  bought the pair signal as input modulation (+0.109/+0.081, killed)
  and showed the pair information is real but worth ~0.1. A 29-char
  conv is a stronger local signal than a 1-pair modulation, but it is
  the same *family* of claim (local context helps), and 140's ~0.1 is
  the honest ceiling to expect. The screen's located branch is set at
  ≥0.10 for exactly that reason — a win has to clear what the pair
  signal already showed, not just beat zero.

## Mechanism (exact)

Base is 169(c) — the best measured WikiText config (seq-64 5.9423 /
seq-256 6.3479): 164(c) flags (`--hnet-hgrn2-enc-only
--hnet-hgrn2-bounds --hnet-hgrn2-enc-loop --hnet-hgrn2-enc-loop-unshared
--hnet-hgrn2-enc-loop-stack enc1 --hnet-enc1-vector-mlstm
--hnet-enc1-vector-mlstm-scope pass2 --hnet-dec-loop-unshared`).
WikiText only — no code corpus, no union vocab. All arms use the
WikiText-vocab build (1,183,952 params for (b) — the impl agent
verifies it, does not re-derive it).

The branch (both (c) and (d), same construction, different fusion
point): one depthwise causal convolution, kernel 29, dilation 1 —
receptive field 29 characters exactly, the 182 (d) horizon — with the
WaveNet-style gated activation from 182's layers (filter conv and gate
conv, `tanh(W_f * x) ⊙ sigmoid(W_g * x)`), followed by a 1x1 pointwise
projection back to the model width. It runs on the raw character
embeddings in parallel with the encoder and never feeds the router —
chunking is untouched, so the chunk statistics must reproduce (b)'s
(see Falsification). The branch output is added through a learned
scalar gate `g`, init 0: `h + g * conv(h)`. Branch params: depthwise
(width x 29) + pointwise (width x width) + gate — roughly 73k at the
169(c) width, ~6% of (b). Hard cap: branch params ≤ 10% of (b); if the
build exceeds that, the verdict defers (161's param rule: +32.8%
params bought +0.034 at seq-256, so the 0.10 bar already exceeds 3x
the param price at ≤10% — the threshold stands as written).

- Arm (c) branch at the decoder input: the branch output is added to
  `h_enc1` where the decoder input is formed (`h_dec = h_up1 +
  h_enc1 + g * conv(h)` — the 165 (c) fusion point, but the fused
  signal is local-conv reps, not a reweighting of `h_enc1`).
- Arm (d) branch at the head: the branch output is added to the
  decoder output pre-head (the 165 (d) fusion point — the one place
  fine reps had never reached in 165's test, now fed with local
  reps instead of chunked ones).
- Arms (a)/(b): standard protocol-v2 legs (800 steps seq-64 / 200
  steps seq-256, batch 8, one cosine per leg) — re-measured in-screen
  as usual.

Eval is on WikiText valid throughout (the run's bar), with the 172
bucket reporting (four position buckets, same eval batches as the
screen val) on every leg — the bucket profile is the secondary
falsifier (see Verdict), so it is mandatory, not optional. The
high-MI / low-MI CE split from 140 is reported on every (c)/(d) leg
(reuse 140's MI computation — do not re-derive it): it is the primary
mechanism check. The early-in-chunk split (mean CE on the first 2
positions after a chunk boundary vs the rest, from the router
boundaries at eval) is reported as a secondary. The conv-off ablation
legs (see Arms) are the load-bearing check: zeroing the branch at eval
must move val if the branch is doing the work (128 lesson — the
ablation proves the mechanism; 130 lesson — a component that ties its
ablation is decoration).

Why two fusion points in one candidate: the 150 placement-arms
precedent — one mechanism, two positions, separable ablations. The
(c)-vs-(d) separation is itself a located reading (placement), and
testing both now costs 8 legs, not a second screen. The two arms do
not confound each other: each is measured against the same (b), and
each carries its own gate and its own ablation legs.

## Arms

(a) Matched H-Net, re-measured in-screen (protocol v2, tokens-matched:
800 steps seq-64 / 200 steps seq-256, batch 8). Anchors 6.2737 /
6.9980 (re-measured per screen; bars computed from the re-measure).

(b) 169(c) replication (the best WikiText config, same flags as the
base above). Anchors 5.9423 / 6.3479.

(c) 169(c) + local-conv branch fused at the decoder input
(`h_enc1` fusion point), gate init 0. Trains at seq-64 (800 steps)
and seq-256 (200 steps) as separate legs, evaluated at its own
length.

(d) 169(c) + local-conv branch fused at the head (decoder output
pre-head), gate init 0. Same leg shape as (c).

Ablation legs (eval-only, 0 steps — see the Implementation note on
the 198 lesson): each trained (c)/(d) checkpoint is evaluated a
second time at its own length with the branch forced off (gate = 0),
for both seeds at both lengths — 8 legs. These legs train for 0 steps:
they load the saved checkpoint and evaluate it with the branch off.
The spec says 0 steps in words, not just in a comment, and the screen
script must pass 0 steps to these legs and assert `steps_executed ==
0` in the summary (the 198 lesson: run-198-screen.sh passed 50/600
steps to its eval-only legs by mistake, the summary assert caught it,
and the screen had to be repaired).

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
the winning arm's gap vs (b) at seq-256 (positive = the arm beats
(b)); (2) the same arm's give-back vs (b) at seq-64 (positive = the
arm beats (b); a loss is a give-back); (3) the (c)-vs-(d) placement
gap at seq-256; (4) the conv-off ablation gap at seq-256 (trained
val minus branch-off val — positive = the branch carries val);
(5) the mechanism check: high-MI-position CE gain minus low-MI
gain, in nats. The cross-screen comparisons read ONLY if (a)/(b)
reproduce within ±0.10 (the anchor guard).

- PASS: the winning arm beats (b) by >= 0.10 at BOTH screens AND
  passes both bars (seq-64 <= 5.7737, seq-256 <= 6.4980). Propose GPU
  proof (Kaggle first, Dec 7 rule — AWS only if Kaggle cannot run it;
  d=128, 1500 steps, bar beat H-Net 3.713). Honest expectation: ~0%
  (the composition lesson + 140's ~0.1 ceiling).
- LOCATED FINDING (local detail): the winning arm beats (b) by
  >= 0.10 at seq-256 AND the give-back at seq-64 is <= 0.05 AND the
  conv-off ablation gap is >= 0.05 at seq-256 (the branch carries at
  least half the win — the 128 rule) AND the mechanism check fires
  (high-MI gain exceeds low-MI gain by >= 0.05 nats). The local-detail
  claim is a real, attributable win at this placement. Note whether
  it also passes the seq-256 bar.
- LOCATED FINDING (placement, fires alongside whichever (c)/(d)
  branch applies): (c) and (d) separate by >= 0.10 at seq-256, one
  arm meeting the local-detail branch and the other tying (b) at
  < 0.05 — the placement is attributable; the fusion point is the
  difference, not the branch.
- LOCATED FINDING (win without the mechanism): the winning arm beats
  (b) by >= 0.10 at seq-256 with no give-back and an ablation gap
  >= 0.05, but the mechanism check fails (high-MI minus low-MI gain
  within ±0.05 nats) OR the win is late-concentrated (buckets 3-4 CE
  improves relative to bucket 2 by >= 0.03 nats, the 176 signature —
  a late-concentrated win contradicts a local mechanism even when
  val wins). The win is real; the local-detail story is refuted.
  Record it as such, not as a local-detail win.
- KILLED (local detail is not the bottleneck): both arms tie or lose
  to (b) at seq-256 (< 0.05), or an arm loses to (b) by > 0.05 at
  either screen with both seeds agreeing. The 165 decoder-information
  finding extends to local detail: the decoder is not starved for
  exact local n-grams either. If an arm ties (b) but its ablation gap
  is >= 0.20, record the 133 shape (load-bearing branch that loses)
  instead of a plain tie.
- INCONCLUSIVE: a decisive gap lands in the 0.05-0.10 band at a
  screen; no third seed (156/158 precedent). If a decisive gap is
  smaller than the seed spread, the paired re-screen (171-paired
  precedent, common-init pairing) is the resolution, not a third
  seed. Pre-registered tie-break (163d lesson): if a gap lands
  within 0.02 of the 0.10 threshold, the verdict reads INCONCLUSIVE
  rather than firing a located branch on a threshold-margin smaller
  than seed noise. If the winning arm beats (b) by >= 0.10 but its
  ablation gap is < 0.05, the branch claim is KILLED (the win is
  unattributed — the 130 decoration shape) even though the arm won;
  record the win as unattributed and propose no GPU proof on it.

Falsification list (screen stops, verdict deferred, not killed): (a)
replication anchors fail; (b) vs 169(c) anchors ±0.10; (c)/(d) param
counts exceed (b) + 10% (branch cap); conv-off (gate = 0) does NOT
reproduce (b) bit-identically at smoke scale (init logit diff must be
0.0 — a gate-0 branch that changes the logits is a wiring bug, the
138 experts-1 precedent); the leak gate passes at gate = 0 but the
gate-filled (0.5) run is skipped (160 lesson — a zero-init mechanism
makes the gate vacuous at init, so the gate MUST be run with the gate
filled to a mid-training value); the leaky control passes the gate
(blind gate); step cost > 3.0x the (a) smoke (operational bound — the
163/183 lesson: if the instance re-measure contradicts the bound by
> 10%, re-base the bound from the instance measurement, do not kill
on the estimate); the (b)-(a) yardstick lands wildly outside the v2
screens' measured range (-0.3314 / -0.6501, ±0.15 band — a measurement
the screen cannot explain, record and defer, do not verdict on a
broken yardstick); the chunk statistics move wildly (mean chunk length
changes by > 1.0 vs (b) at either screen — the branch must not
re-chunk the model; it never feeds the router, so a move that big is
a wiring bug, not a mechanism); the ablation eval-only legs execute
steps (assert `steps_executed == 0` — the 198 lesson).

## What 182 / 140 / 141 / 150 / 165 just measured (why this is not a repeat)

- 182 measured the conv trunk at three receptive fields and found the
  RF profile monotone (shorter better) with RF29 beating matched
  H-Net by 0.283 at seq-256 — but as a *trunk* it still failed both
  bars, so the trunk-family axis closed with a measurement. 199 does
  not re-test the trunk: the branch is one layer, not a 14-layer
  stack, and it is added to 169(c), not substituted for it. A changed
  verdict reads as a component effect, not a trunk effect.
- 140 measured bigram conditioning as input modulation (+0.109 /
  +0.081, killed) and built the high-MI/low-MI diagnostic this screen
  reuses. 199's branch is not input conditioning: it runs in parallel
  with the encoder and fuses at the decoder side, and its claim is
  about within-chunk order lost to chunking, not about the input
  embedding. 140's ~0.1 is the ceiling this screen must clear.
- 141 measured the short-kernel ablation winning by 0.156 over the
  long kernel inside an SSM trunk that lost. The short-kernel win is
  supporting evidence for the horizon, not a closure: nothing in 141
  tested a short conv as an additive branch on the best config.
- 150 measured the short causal conv *inside* HGRN2 as not-the-
  ingredient (conv-off tied by 0.009). 199's branch is in a different
  position (parallel to the encoder, fused at the decoder side) and
  the conv is the whole branch, not a sub-component of a mixer — the
  position is the claim, and 150's null is at a different position.
- 165 measured the decoder-information question for chunked fine
  reps and tied at both fusion points used here. 199 uses the same
  two fusion points with a different signal (local-conv reps, never
  chunked). If both arms tie, the finding extends 165: the decoder
  is not starved for local detail either.

## NOT-included list

- A conv *trunk* (182 re-run at another RF): the trunk axis closed
  with a measurement; a different RF is tuning a loser. The RF
  question is only worth asking as a component, which is this
  candidate.
- A long-conv branch (RF 509 / 63): the RF profile says shorter is
  better; the branch takes the best measured horizon (29). A longer
  branch is a worse bet by the run's own curve, not an open cell.
- A branch feeding the router: the router axis is closed (151 — the
  router can be steered and it buys nothing), and a branch that
  re-chunks the model confounds the local-detail claim with a
  chunking change. The branch deliberately never feeds the router.
- A second conv layer / deeper branch: confounds horizon with depth
  (161/164 saturation precedent — depth saturates fast). One layer,
  one horizon; if it wins, depth is the follow-up.
- The 182 (d) trunk + 169(c) encoder composition: confounds a trunk
  swap with a component addition. The branch is the additive claim;
  the trunk stays 169(c).
- Bigram-embedding input conditioning (140 re-run): closed as a
  screen-scale win; the branch is not input conditioning.
- Mixer swaps in any position (131/141/143/149/150/167): closed.
  Nothing is swapped here — the mixers stay HGRN2/vector, the conv
  is added beside them.
- LR-shape variations, optimiser changes: CLOSED (140/146
  precedent). One schedule shape (protocol v2), no sweep.

## Implementation

- Reuse everything verified: the 169(c) build (flags above, verify
  1,183,952 params, do not re-derive), the 182 gated-activation
  recipe and causality requirements (strictly causal, explicit
  lower-triangular Toeplitz multiply per the 131 lesson — never FFT
  on a complex tensor in a hot loop, the 141 lesson), the 140
  high-MI/low-MI diagnostic (reuse, do not re-derive), the probe
  pattern from 194/198 (`probe_199_grad.py` — re-run for the (c)/(d)
  builds, do not re-derive the (b) build), leak gates, smokes,
  `run-198-screen.sh` structure. New trainer flags are the branch
  itself (`--local-conv-branch {dec-input|head}` or equivalent) plus
  a branch-off eval flag for the ablation legs — the impl agent
  designs the flag names and records them; the screen script must
  invoke the ablation legs with 0 steps in words, not just in a
  comment (198 lesson).
- The probe must verify: gate moves 0 -> nonzero in 5 steps (the
  132 shape — a probe that passes at step 0 means nothing if the
  gate shuts; report the gate value after 5 steps and the branch
  output norm); with the gate filled to 0.5, fine-tune loss falls in
  5 steps; conv-off (gate = 0) init logit diff vs (b) is 0.0
  (bit-identical build); branch params <= 10% of (b) (record the
  exact counts); leak gate PASS at 0.000e+00 with the gate filled to
  0.5 (160 lesson) and the leaky control (conv peeking one position
  ahead) FAILS; router connected at the branch fusion (superchunks
  >> 1 — the branch never feeds the router, so the chunk stats must
  reproduce (b)'s).
- Smoke windows: (b) is the known 169(c) build — smoke 12.9701 local
  (12.9758 instance). (c)/(d) gate-0 smokes must equal (b) exactly
  (12.9701 local) — that is the bit-identical check, not a window.
  There is no gate-open smoke window to set (the gate is 0 at init,
  so a gate-open smoke is the gate-0 smoke); the branch's engagement
  is proven by the probe, not the smoke. If the instance re-measure
  contradicts a local value by > 0.10, re-base from the instance
  measurement (190 precedent), do not kill on the estimate.
- Screen script modeled on run-198-screen.sh (29 files): control
  smoke30, H-Net smoke30, leak gates all arms (gate-filled 0.5 for
  (c)/(d)), leaky controls FAIL, grad probe + gate-movement + branch
  -output-norm + (c)/(d) gate-0 smokes (= (b) exactly), then Screen A
  (seq-64) + Screen B (seq-256), arms (a)/(b)/(c)/(d), seeds 0 + 1,
  plus the 8 branch-off ablation eval-only legs at 0 steps. Keep the
  summary None-guards (190 lesson), `test_eval_loss` never
  `test_perplexity` (186 lesson), fatal smoke asserts (188 lesson),
  and the eval-only `steps_executed == 0` assert (198 lesson — the
  assert text must name the legs). Leg count: (a) 4, (b) 4, (c) 4,
  (d) 4 training legs + (c)-off 4 + (d)-off 4 ablation eval-only legs
  = 24 legs + 5 smokes = 29 files.
- Expected screen cost: ~2 h / ~$1.30-1.80 on the CPU instance
  (16 training runs, same shape as 194/198 plus 8 fast eval-only
  legs). No Kaggle, no GPU.

## Screen

`scripts/cpu-screen/run-199-screen.sh` (modeled on
run-198-screen.sh, CPU-instance fire-and-forget path): control
smoke30, H-Net smoke30, leak gates all arms, leaky controls FAIL,
grad probe + gate-movement + branch-output-norm + (c)/(d) gate-0
smokes, then Screen A (seq-64) + Screen B (seq-256), arms
(a)/(b)/(c)/(d), seeds 0 + 1, 29 result files (5 smokes + 16
training legs + 8 ablation eval-only legs at 0 steps). GATED on
Q-impl-199 being driver-verified DONE. No generation step, no
Kaggle, no feasibility gate — the only gates are the standard ones
(probe, leak, smokes, anchors) plus the branch-engagement checks.

Follow-up: if the local-detail branch fires, the next question is
whether a second conv layer (depth at the same horizon) or a shorter
horizon (RF ~13) extends it, and whether the branch stacks with the
code curriculum (190) — both only after 199 adjudicates the branch
itself; if the placement branch fires, the losing fusion point is
closed and the winning one is the component's home; if KILLED, the
decoder-information line closes for local detail as well as chunked
reps (165 + 199), and the next design comes from outside the
decoder/encoder entirely.

## Sources

- 182 screen: KILLED (trunk), RF29 arm beats matched H-Net by 0.283
  at seq-256, ties seq-64; RF profile monotone shorter-better
  (LESSONS.md Dec 7).
- 140 screen: KILLED (bigram conditioning +0.109/+0.081, input
  modulation; high-MI/low-MI diagnostic) (LESSONS.md Dec 2).
- 141 screen: KILLED (SSM trunk; short-kernel ablation wins by
  0.156) (LESSONS.md Dec 3).
- 150 screen: KILLED (HGRN2 enc/dec; conv-off ties by 0.009)
  (LESSONS.md Dec 3).
- 165 screen: KILLED (fine-stage skip ties at both fusion points)
  (LESSONS.md Dec 4).
- 135 screen: KILLED (lattice readout; stage2 read share 0.02-0.05,
  ablation ~0) (LESSONS.md Dec 2).
- 194/196/198 screens: length-curriculum line closed — order gap
  real, give-back structural, order needs 50/50 dose (LESSONS.md
  Dec 9).
- 128 lesson: ablations prove the mechanism (LESSONS.md Dec 1).
- 130 lesson: read mass without an ablation gap is decoration
  (LESSONS.md Dec 2).
- 160 impl lesson: zero-init gates make the leak gate vacuous at
  init — run it filled (LESSONS.md Dec 4).
- 163d: LOCATED FINDING at the threshold (margin 0.0008) — the
  pre-registered tie-break in this spec's Verdict is the lesson
  applied (LESSONS.md Dec 5).

## Verdict (filled by the driver after the screen)

## Result
