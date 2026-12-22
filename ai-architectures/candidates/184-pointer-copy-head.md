# Candidate 184 — pointer-copy head on the H-Net trunk

> Design batch 184, Dec 7, 2026. Local only, no AWS touched, no
> Kaggle push. Single-candidate batch, deliberately (Thomas, Dec
> 3): one well thought out experiment. The run stalled ~7h (the
> 163(c) Kaggle proof queued, last CPU screen 183 killed Dec 7
> ~09:12 EST); this is the screen that gets CPU screening moving
> again, run on the local VM (4 CPU, no AWS spend — see the
> compute note below).

## Name

Pointer-copy head: the LM head gets a second channel that can
copy a recent token verbatim.

## Core mechanism (in plain words)

A character LM spends a large share of its effort re-predicting
characters it has just seen: repeated words, names, formatting,
`the`, indentation, closing brackets. The model today can only
reproduce those by storing them in its recurrent state and
recomputing them through the head. This candidate gives it a
direct channel instead: at each position the model attends over
the last W input characters, and the final distribution is a
mixture of the ordinary LM distribution and a copy distribution
that puts probability on exactly the characters that appeared in
the window, weighted by attention. A learned per-position gate
λ decides how much to copy. It is the pointer-generator
mechanism (Pointer Networks / CopyNet), applied at the head of
H-Net — no trunk change, no new loss term, the CE on the mixed
distribution trains the whole thing end to end.

## Why this, why now

- The run has been *measuring* copy potential without building
  the mechanism: the trainer's copy probe (candidate 155) on the
  matched H-Net control scores copy_probe_acc 0.3521 overall
  (frequent 0.4147, rare 0.0356, near ≤32 chars 0.3653, far >32
  0.116) against a unigram baseline of 0.1899 — on val sequences
  built with one repeated sentence. The model already gets a
  third of repeated tokens right with no copy channel at all,
  and it is weakest exactly where a copy channel reaches
  furthest (far 0.116 vs near 0.365). There is headroom, and it
  is measured, not assumed.
- Nothing in the run has tried a copy / pointer mechanism. The
  nearest relatives are dead for other reasons: kNN-LM (a
  retrieval bolt-on, not a learned channel, and it did not lead
  to an architecture), the hard stack/recall wiring (load-bearing
  but not a copy distribution), multi-token prediction (hurts,
  +0.727 — a different claim: predicting the future, not
  copying the past).
- The mechanism is falsifiable in one screen: if the copy head
  cannot beat the control, copying is not the missing piece at
  this scale; if only the short window helps, the win is local
  repetition, not long-range copy; if λ collapses to ~0, the
  mechanism never engaged and the screen is not a fair test.

## Mechanism (exact)

At each position t, after the decoder, let h_t be the decoder
output (char resolution) and x the input ids. Logits come from
the shared head as today; then, only when --hnet-copy is on:

- Query q_t = W_q h_t, keys k_j = W_k h_j, d_k = 32, scores
  (q_t · k_j) / sqrt(32) over j in [t-W+1, t] (W = 64 default).
  Softmax over j gives α_{t,j}.
- Copy distribution p_copy[t, v] = Σ_{j≤t, x_j=v} α_{t,j}
  (scatter-add of the attention weights onto the vocab via the
  input ids).
- Gate λ_t = sigmoid(w_g · h_t + b_g), w_g zero-init, b_g = -2.0
  (λ ≈ 0.12 at init — the head starts close to the control and
  the gate can grow).
- p_final = (1-λ) · softmax(logits_lm) + λ · p_copy; the forward
  returns log p_final. The trainer's CE on log-probs is exactly
  -log p_final[target] (logsumexp of a normalized distribution
  is 0), so no trainer loss change is needed and every existing
  consumer of the logits (eval, copy probe argmax) is unchanged
  in form.
- Diagnostics stashed per forward (last-forward values, read at
  leg end after the final val eval): mean λ, copy_target_mass
  (mean p_copy at the true next token), copy_acc (fraction of
  positions where argmax p_copy is the target).

Causality: position t's copy attends only to j ≤ t, keys are
decoder states that depend only on x_{≤j}, and the scatter uses
only x_j for j ≤ t. The leaky control (--hnet-copy-leaky) lets
the window run to j ≤ t+1 — it reads the target token itself —
and must FAIL the leak gate.

## Arms

Base is the matched H-Net trunk (a) — NOT 169(c). Deviation
from the 167–183 convention, recorded: the screen runs on the
local VM (see compute note), where a 169(c) arm costs ~2.3x the
control per step; the copy question is cleanest on the trunk
itself, and a pass here queues 169(c)+copy as the follow-up
candidate. Arms:

- (a) matched H-Net, standard head, 875,120 params (control,
  re-measured in this screen).
- (b) (a) + copy head, window 64, +4,161 params (879,281,
  +0.48%): W_q 64x32, W_k 64x32, gate w 64 + b 1.
- (c) (a) + copy head, window 8, same +4,161 params: the
  short-copy control. (b)-vs-(c) is the long-vs-local copy
  separation — if (b) ≈ (c), the win (if any) is local
  repetition, not long-range copy; if (c) beats (b), the long
  window hurts.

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

- PASS: (b) passes BOTH bars AND (b) beats (c) by >= 0.10 at
  seq-256 AND the copy engages at leg end (mean λ >= 0.05 and
  copy_acc > unigram 0.1899 on the final eval). Propose GPU
  proof (d=128, 1500 steps, bar beat H-Net 3.713) and queue
  169(c)+copy as the follow-up candidate.
- LOCATED FINDING: (b) beats (a) by >= 0.10 at a screen but
  fails a bar (record which screen); or (b) beats (a) by >=
  0.10 with (b) ≈ (c) (gap < 0.05) — copy helps, window does
  not (local-copy finding); or (b) beats 163(c) at a screen
  without passing a bar.
- KILLED: (b) ties/loses to (a) (gap < 0.05) at both screens;
  or (c) beats (b) by >= 0.10 at a screen (long window hurts);
  or λ collapses (mean λ < 0.01 at leg end — dead mechanism,
  the screen is not a fair test of copying).
- INCONCLUSIVE: the decisive gap lands in the 0.05–0.10 band;
  no third seed (156/158 precedent).

Falsification list (screen stops, verdict deferred, not
killed): (a) replication anchor fails; flags-off is not
bit-identical to (a); the leaky control passes the gate (blind
gate); step cost > 2.0x the (a) smoke (operational bound, the
163 lesson: re-base from measurements, do not kill on the
estimate); copy_target_mass is 0.0 at leg end on every (b) leg
(the head never puts mass on the target — instrument failure,
not a result).

## What 181–183 just killed (why this is not a repeat)

- 181 cross-window state carry-over (code domain): (b) beat (a)
  at seq-256 (5.2197 vs 5.9018) but lost at seq-64 (4.6139 vs
  4.8559 bar 4.3559) — carryover hurt at short context, line
  closed. Copy is within-window, not cross-window, and does not
  touch the recurrent state.
- 182 dilated-conv trunk: every arm worse than (a) at both
  screens (best (d) 6.3139/6.7152 vs (a) 6.2737/6.9980) — the
  trunk swap is dead. Copy keeps the trunk and changes only the
  head.
- 183 VQ chunk bottleneck: (c) 6.2198/6.4384 lost to (b)
  5.9423/6.3479 at both screens, (d) ≈ (b) — quantization
  hurts, bottleneck inert. Copy touches neither the chunk reps
  nor the bottleneck.

## Implementation

Three new flags: --hnet-copy, --hnet-copy-window W (default
64, >= 1), --hnet-copy-leaky (needs --hnet-copy). Model:
HNet2StageModel, copy projections created LAST in __init__ (so
shared weights are bit-identical to (a) at the same seed; the
projections draw RNG after every shared weight). Trainer:
run_hnet + CLI pass-through, result-JSON fields (hnet_copy,
hnet_copy_window, hnet_copy_leaky, copy_lambda_mean,
copy_target_mass, copy_acc), diag capture from the val eval.
Gate: scripts/leak-check.py --hnet2 --hnet-copy [--hnet-copy-
window W] must PASS; --hnet-copy-leaky must FAIL. Probe:
prototypes/torch_lab/probe_184_grad.py — (a) reproduction
(params 875,120, 5-step loss with warmup), flags-off
bit-identical to (a), copy engages (λ in (0.02, 0.30) at init,
copy_target_mass > 0, copy params get nonzero grads, encoder
grads nonzero), (b)/(c) param counts 879,281, loss decreases
over 5 steps.

## Compute note (deviation, recorded)

The screen runs on the local VM (./venv/bin/python, 4 CPU,
OMP_NUM_THREADS=4) instead of the AWS CPU instance: the
spawning task forbids spending money, and the AWS screen path
costs ~$1.40–1.90 per batch from the credit pool. Locally the
(a) smoke reproduces 13.9129 exactly at 0.8 s/step (verified
Dec 7 ~16:50 EST), so the local build is the verified build and
the screen is a valid protocol-v2 screen: same token budget,
same bars, same anchors, only the machine differs. Expected
~1.5–2h for 4 smokes + 12 legs. Result files:
results/cpu-screen-184-*.json (16 files).

## Screen

scripts/cpu-screen/run-184-screen.sh (local runner, modeled on
run-183-screen.sh): control smoke30 (comp101 perblock, must
reproduce 14.2867), H-Net smoke30 (must reproduce 13.9129),
leak gates (a), (b) W64, (c) W8 must PASS, leaky (b)/(c) must
FAIL, grad probe, (b)/(c) smoke30s (copy diagnostics present,
params 879,281, step-cost bound 2.0x vs the (a) smoke), then
Screen A (seq-64, 800 steps) + Screen B (seq-256, 200 steps),
arms (a)/(b)/(c), seeds 0 + 1, --eval-every 100.
