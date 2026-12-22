# Candidate 186 — nGPT-normalized H-Net (nH-Net)

> Design batch 185–186, Dec 7, 2026. Local only, no AWS touched, no
> Kaggle push, no screen launched. SMALL batch, deliberately (Thomas,
> Dec 3): one well thought out experiment beats a million random tests.
> Big-idea round continues (Thomas, Dec 7): whole new architectures,
> not tweaks. Scale rule lifted Dec 7 — a best new shape goes straight
> to a proper/proof-scale test even if it does not win small.

## Name

nGPT-normalized H-Net: the whole model reparameterized onto the
hypersphere — every weight matrix kept at unit length, every hidden
state normalized, each block's contribution dialled by a learned
scalar — with the optimiser untouched.

## Core mechanism (in plain words)

Every model in this run is trained the same way: AdamW, fixed
learning rate, ordinary weights. The weights drift wherever the
gradients push them, and the effective step size — how much a
gradient actually moves the model's behaviour — wobbles from layer
to layer and step to step. This candidate changes the *geometry*
of the model instead of the *update rule*: every weight matrix is
re-scaled to unit length every forward pass, every hidden state is
put on a sphere, and each block's output is mixed into the residual
stream through a learned scalar that starts small and grows only
as far as training wants it. The optimiser stays AdamW at the same
learning rate — nothing about *how* weights move changes, only the
space they move in. The claim is that a normalized geometry makes
each step count for more, so the model learns faster: it should
reach in 100 steps what the control reaches in 200. That is a
different claim from "better final loss" — it is a claim about
learning *speed*, and the screen measures speed directly.

## Why this, why now

- The run's own evidence says the bottleneck at screen scale is
  optimisation, not capacity. Candidate 138: experts genuinely
  specialise (overlap 0.048–0.068) and the model still loses —
  "the model is undertrained, not capacity-limited, at screen
  scale... at this scale the bottleneck is optimisation, not
  capacity". Every capacity lever since has confirmed it: more
  experts, wider feedforward, bigger states — all dead.
- The update-rule fix for that bottleneck has now failed twice.
  Candidate 147 (Muon on comp101): loses by 0.215 at seq-64,
  wins by 0.192 at seq-256, fails both bars; lr probe monotone,
  0.04 the edge. Candidate 154 (scoped Muon on H-Net): loses at
  both screens, and Muon-everywhere DIVERGES at seq-64 and breaks
  the router's chunking (mean chunk length = seq length).
  "Muon is closed in every scope." If the bottleneck is
  optimisation and the update rule cannot fix it, the remaining
  lever on the same bottleneck is the *landscape* — the model's
  parameterization. No candidate in the run has ever changed it.
- DEEP-FORMULATIONS §6 sets the bar for any future mechanism: it
  must lower L∞, raise α (asymptotically faster learning that
  persists past 800 steps), or attack a wall piece > 0.13 that is
  unmeasured. This candidate is a direct test of criterion #2
  (raise α): nGPT's published claim is faster convergence at the
  same compute. And 173 showed the opposite sign for every
  measured lever — gaps *shrink* with longer training — so a
  candidate that claims α must show the speed signature
  (val@100), not just a 200-step tie. The screen is built around
  that signature.
- Why this is NOT 147/154 (read before calling it a repeat): those
  changed the *optimiser* — how weights are updated. This changes
  the *model* — what the weights are. AdamW, its betas, its weight
  decay, the learning rate, and the cosine schedule are all
  identical to the control. The only thing that moves is the
  forward pass's normalization. If this kills, the landscape axis
  closes with the update-rule axis, and the "bottleneck is
  optimisation" story loses its last untried lever at screen
  scale. That is a useful kill, not a re-test.

## Mechanism (exact)

Base is the matched H-Net trunk (a) — NOT 169(c), same deviation
as 184/185: the claim is cleanest on the trunk itself, and a pass
here queues 169(c)+nGPT as the follow-up candidate.

Only when --hnet-ngpt is on, following nGPT (Loshchilov et al.,
2024) as specified here (the impl agent must confirm the axes
against the paper and record any deviation in the candidate file):

- Every weight matrix is row-normalized in the forward pass:
  W_eff = W / ||W||_2 per output row (each output neuron's weight
  vector has unit L2 norm). The parameter W itself is unconstrained
  and trained by AdamW as today — the normalization is applied when
  the matrix is used, not stored. Applies to the token embedding
  rows, every linear layer in the encoders / global stage /
  decoder, and the LM head (tied to the normalized embedding).
- Every hidden state is L2-normalized per token (over the feature
  dimension) after each block — the state lives on the hypersphere.
  There is NO RMSNorm or LayerNorm anywhere in the (b) build; the
  normalization replaces them.
- Residual mixing is learned per block: h <- Norm(h + α_l ·
  block(h)), with α_l a learned scalar per block, initialized to
  0.1. α is the only new parameter per block (one scalar each).
- Attention uses QK-norm: Q and K row-normalized, logits scaled
  by 1/sqrt(d) as today. The attention *operation* is unchanged.
- Diagnostics stashed per forward (last-forward values, read at
  leg end after the final val eval): per-layer α values, mean
  weight norms (must be 1.0 by construction — a check, not a
  hope), hidden-state norms (must be 1.0 by construction), val@100
  (from --eval-every 100 — the speed signature is read off the
  100-step eval, as in 147/154).

Causality: normalization is per-token (hidden states) and
per-matrix (weights). No pooling across time positions, no
cross-position operation of any kind. The leak gate runs as
usual; the leaky control is the standard H-Net leaky control
(which must FAIL — it proves the gate is not blind), since this
candidate adds no new information-flow path.

## Arms

- (a) matched H-Net, standard head, 875,120 params (control,
  re-measured in this screen, AdamW lr 5e-3).
- (b) (a) + full nGPT normalization (primary): all matrices
  normalized, no norms, learned α per block, QK-norm,
  875,120 + n_blocks scalars (≈ 875,130 — record the exact count).
  Screened at its best probe lr (see Implementation — lr probe).
- (c) (a) + nGPT normalization on embeddings + LM head only
  (geometry control): the blocks keep their RMSNorms and
  unnormalized weights. (c)-vs-(b) separates the input/output
  geometry from the block geometry — if (c) ≈ (b), the gain (if
  any) lives in the embedding/head, not in the blocks.

## Bars (protocol v2, computed per screen)

- seq-64 bar = (re-measured (a) seq-64 800-step two-seed mean)
  - 0.5 (5.7737 expected).
- seq-256 bar = (re-measured (a) seq-256 200-step two-seed mean)
  - 0.5 (6.4980 expected — the 172 correction, never 6.46).
- Replication anchors: (a) must reproduce 6.2737 (seq-64) and
  6.9980 (seq-256) within +/-0.10 or the screen stops.
- Config to beat: 163(c) 6.3043 seq-256 / 5.9436 seq-64 — the
  best measured config at either screen. (b) beating 163(c)
  would make it the new best config, not just a pass.

## Verdict

- PASS: (b) passes BOTH bars AND (b) beats (a) by >= 0.10 at
  seq-256 AND val@100(b) <= val@200(a) at seq-256 (the speed
  signature — nGPT's core claim, measured, not assumed).
  Propose GPU proof (Kaggle first, Dec 7 rule — AWS only if
  Kaggle cannot run it; d=128, 1500 steps, bar beat H-Net
  3.713) and queue 169(c)+nGPT as the follow-up candidate.
- LOCATED FINDING: (b) beats (a) by >= 0.10 at a screen but
  fails a bar (record which screen); or the val@100 signature
  fires (val@100(b) <= val@200(a) at seq-256) without a
  200-step win — an efficiency finding, which under the lifted
  scale rule justifies a proof-scale test as a follow-up
  candidate (speed is measured at proof scale, not screen
  scale); or (c) ≈ (b) (gap < 0.05) — the gain is in the
  embedding/head geometry (geometry finding).
- KILLED: (b) ties/loses to (a) (gap < 0.05) at both screens;
  or (b) beats (a) by >= 0.10 but val@100(b) is *worse* than
  val@100(a) at seq-256 (the mechanism's own signature is
  absent — the win, if any, is not a speed win); or (b)
  diverges at both probe lrs (the parameterization is unstable
  at screen scale — record the probe numbers, do not re-probe
  endlessly).
- INCONCLUSIVE: the decisive gap lands in the 0.05–0.10 band;
  no third seed (156/158 precedent).

Falsification list (screen stops, verdict deferred, not
killed): (a) replication anchor fails; flags-off is not
bit-identical to (a); the standard H-Net leaky control passes
the gate (blind gate); step cost > 3.0x the (a) smoke
(operational bound — the 183 lesson: if the instance
re-measure contradicts the bound by > 10%, re-base the bound
from the instance measurement, do not kill on the estimate);
α collapses to ~0 at leg end on every (b) leg (the blocks are
switched off — instrument failure, not a result); mean weight
norms ≠ 1.0 at leg end (the normalization is not applied —
impl bug, stop).

## What 181–184 just killed (why this is not a repeat)

- 181 cross-window state carry-over (code domain): carrying the
  raw recurrent state across windows actively hurts at seq-64.
  This candidate does not touch the state or the window order.
- 182 dilated-conv trunk: every arm worse than (a) at both
  screens. This candidate keeps the S4D trunk and changes only
  the parameterization.
- 183 VQ chunk bottleneck: quantization hurts; the continuous
  bottleneck is inert. This candidate does not quantize or
  bottleneck anything — normalization is not a bottleneck.
- 184 pointer-copy head: the head engages and buys nothing. This
  candidate normalizes the head's weights but adds no copy
  channel; the falsifiable claim is about learning speed, not
  copying. If (b) wins without the val@100 signature, the KILLED
  branch fires (see Verdict) — the speed claim is load-bearing,
  not decorative.

## NOT-included list

- No optimiser change: AdamW, same betas, same weight decay,
  same cosine schedule as (a). Muon anywhere in this candidate
  would make it a 147/154 repeat and is NOT included.
- No learning-rate schedule change beyond the probe: (b) runs at
  its best probe lr (5e-3 or 1e-2), (a) at 5e-3 — the probe is
  recorded, not hidden (147 precedent).
- No architecture change: same blocks, same depths, same widths,
  same chunking, same router, same global stage. The ONLY change
  is the normalization in the forward pass plus one scalar α per
  block.
- No gradient-clipping change, no dropout change, no weight-decay
  change.
- No state carry-over (181), no chunk quantization (183), no copy
  channel (184), no aux loss.

## Implementation

Two new flags: --hnet-ngpt (full normalization), --hnet-ngpt-
embed-only (embeddings + head only; mutually exclusive with
--hnet-ngpt). Model: HNet2StageModel, normalization applied in
the forward pass as specified above; the impl agent must confirm
the normalization axes against the nGPT paper (row-wise L2 on
weight matrices, per-token L2 on hidden states, learned α per
block init 0.1, QK-norm) and record any axis choice that differs
from the paper as a deviation — do not silently pick a different
convention. Trainer: run_hnet + CLI pass-through, result-JSON
fields (hnet_ngpt, hnet_ngpt_embed_only, ngpt_alpha_mean,
ngpt_alpha_per_layer, ngpt_weight_norm_mean,
ngpt_hidden_norm_mean, val_at_100), diag capture from the val
eval. Gate: scripts/leak-check.py --hnet2 --hnet-ngpt must PASS;
the standard H-Net leaky control must FAIL (no new information
path exists to gate). Probe: prototypes/torch_lab/probe_186_grad.py
— (a) reproduction (params 875,120, 5-step loss with warmup),
flags-off bit-identical to (a), normalization engages (weight
norms 1.0, hidden norms 1.0, α grads nonzero, encoder grads
nonzero), (b) param count recorded, loss decreases over 5 steps.
LR PROBE (part of impl verification, 147 precedent): smoke30 for
(b) at lr 5e-3 and lr 1e-2 (plus 2e-3 only if both look wrong);
record all three numbers in the candidate file and set the
screen lr for (b) to the best probe lr. (c) runs at (b)'s lr.

## Screen

scripts/cpu-screen/run-186-screen.sh (modeled on
run-183-screen.sh, standard AWS CPU-instance fire-and-forget
path): control smoke30 (comp101 perblock, must reproduce
14.2867), H-Net smoke30 (must reproduce 13.9129), leak gates
(a), (b), (c) must PASS, standard leaky control must FAIL, grad
probe + lr probe re-check, (b)/(c) smoke30s (normalization
diagnostics present, step-cost bound 3.0x vs the (a) smoke),
then Screen A (seq-64, 800 steps) + Screen B (seq-256, 200
steps), arms (a)/(b)/(c), seeds 0 + 1, --eval-every 100 (the
val@100 signature needs the 100-step eval), protocol-v2
tokens-matched (409,600 chars/leg). 16 result files (4 smokes +
12 legs). Expected ~1.5–2h / ~$1.00–1.50 on the CPU instance.
Sync set must list EVERY file the impl touches (181 lesson —
the launch spec's sync list is hand-maintained and still the
most common launch failure mode); the screen agent must
md5-verify the full sync list on the instance before launch.

## Verdict (to be filled by the driver)
