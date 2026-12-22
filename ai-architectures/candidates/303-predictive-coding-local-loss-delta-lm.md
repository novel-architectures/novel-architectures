# Candidate 303 — Predictive-coding local loss delta
# (designed Dec 18, 2026 ~09:30 EST, driver, behind 302)

## What previous results taught (standing rule Dec 17)
Content-side additions keep failing because extra state content is
noise the model must fight (300: shuffled slots beat real slots;
301/299 write-backs added nothing over shuffled). What has not been
tested except by 298 (running, recall pressure on S) is training
signal: LM loss reaches early blocks only through 6 blocks of delta
state, so local representations get weak, delayed credit. 303 adds
dense local credit assignment — each block must predict where the
representation is going next — without adding any content path at
inference. If 298 wins, objective axis is alive and 303 is the
second objective form; if 298 fails, 303 still tests a different
target (future representation, not past association).

## Core mechanism (plain words)
Plain 263 FLA trunk unchanged at inference. Training only: shared
low-rank prediction head (d255 -> 64, ~16k params, dead in plain)
applied at each block output h_i(t) predicts the final-layer hidden
state at t+1, projected to 64 dims by a fixed random projection,
stop-gradient target. Loss per block mean 1-cos(pred, target),
averaged over 6 blocks; total = CE + lambda*predloss, lambda set
once in pre-leg by grad-norm sanity (lambda*||g_aux||/||g_ce|| in
0.10-0.30 at init, 298 precedent), no sweep. Prediction horizon
t+1 only, locked.

## Novelty, honestly
Predictive coding / local predictive losses and future-representation
prediction are published families; no invention claimed. Tested claim
is narrow: dense per-block future-hidden prediction on the pure delta
shape vs plain FLA 3.5083, inference path untouched. Prior-art audit
required before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) predcode: plain delta + local predictive loss as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083
  (head params exist dead, param-matched).
- (d) shuffledpred control: identical head/lambda/compute; targets
  batch-rolled (shift 1) — same regularization pressure, prediction
  content destroyed.
PASS (plain-predcode) > 0.05 AND (shuffledpred-predcode) > 0.02.
Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3); timing
abort if candidate >0.29 s/step (VERIFY_ONLY first); leak gate:
targets are training-loss only, inference logits causal, leak 0.0,
and target at t+1 never enters logits at <=t (future-swap gate);
equiv gate: lambda=0 reduction == plain <1e-5; diagnostic either
way: per-block prediction cosine error at end (mechanism check —
LM win without lower pred error than control is not the mechanism).
Step-1500 early-kill T=0.00 applies. Param-match all arms.

## Stability risks
Representation collapse toward predictable-but-useless hidden states
(cosine loss + stop-grad target + LM loss anchor; log hidden rms and
pred error per block); aux dominating early training (lambda bounded
by grad-ratio sanity); target leakage through shared head (head is
loss-only, never in inference path, future-swap gate).

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-303 behind 302.
