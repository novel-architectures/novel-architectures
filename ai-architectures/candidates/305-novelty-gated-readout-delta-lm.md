# Candidate 305 — Novelty-gated readout delta
# (designed Dec 18, 2026 ~14:20 EST, driver, behind 304)

## What previous results taught (standing rule Dec 17)
Twenty-one kills: adding content/capacity/aux pressure to plain 263
never pays (293 ring, 300 slots shuffled>real, 298/303 aux learned
its task yet LM worse). What has not been tested is reallocating
the EXISTING readout by how novel the current key is: when k_t is
near-duplicate of recent keys, S already holds that association and
reading it at full strength double-counts; when k_t is novel, the
read is the only retrieval chance. 297 re-reading failed, but that
added compute; 305 only scales the one read by a novelty signal
computed from keys themselves, no new content, no aux loss.

## Core mechanism (plain words)
Plain 263 shape, FLA bf16 all arms. Per head, novelty n_t =
1 - max_{i in [t-16,t)} cos(k_t,k_i) (causal window 16, k already
L2-normed). Readout o_t scaled by g_t = sigmoid(a_h + b_h*n_t),
a_h/b_h learned per head per block (48 params), init a=2,b=0 so
g~0.88 near-plain at init. q/k/v/beta/alpha/write unchanged.
Diagnostic: b_h sign/magnitude + g vs novelty correlation either
way (win with b~0 is not the mechanism).

## Novelty, honestly
Novelty/surprise gating exists in memory literature (281 gated the
WRITE by surprise, +0.0052 killed); gating the READ by key-space
novelty in a delta-rule state is our slice, no invention claimed.
Prior-art audit required before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) noveltyread: as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083
  (a/b params exist dead, param-matched 1,876,641 all arms).
- (d) shufflednovelty control: identical gate/compute; novelty
  signal batch-rolled — same gate distribution, content destroyed.
PASS (plain-noveltyread) > 0.05 AND (shufflednovelty-noveltyread)
> 0.02. Per-arm lr probes 600 exact schedule (1.25e-3/2.5e-3/5e-3);
timing abort candidate >0.29 s/step; leak 0.0 (window strictly
past); equiv gate b=0,a large == plain <1e-5; shuffle bites gate
diff >1e-4; step-1500 early-kill T=0.00. Est AWS ~$1.2.

## Stability risks
Gate collapse to constant (b diag); readout suppression starving
early training (init near-plain); window cos cost (timing gate).

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-305 behind 304.
