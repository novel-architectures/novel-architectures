# Candidate 306 — Self-keying write delta
# (designed Dec 18, 2026 ~14:20 EST, driver, behind 305)

## What previous results taught (standing rule Dec 17)
Addressing tweaks around a learned-from-x key all failed: slot
addressing 286 (-0.0253), erase-address decoupling 295 (-0.2736,
tied control identical), B,C-bias 292 (learned=frozen). Every one
kept k as a projection of the input stream. Untested rule: the
write address is derived from the VALUE being stored, so S is
indexed by content itself — retrieval q must learn to ask in
value-space. 291 VSA binding (bind(k,v), no delta correction)
lost to delta correction, but kept x-derived keys; 306 keeps the
delta correction and changes only where k comes from.

## Core mechanism (plain words)
Plain 263 shape, FLA bf16 all arms. Per block, shared P (32x64,
2,048 params/block, 12,288 total): k_t = normalize(P v_t) per head
(v dv64 -> dk32), replacing Wk output for the WRITE/read key in
the delta scan (same k used erase+read inside scan, as plain).
q from x unchanged, v/beta/alpha/gate/Wo unchanged. Wk params
exist dead in candidate/control (param-matched); P dead in plain.
All arms 1,888,881 params. Diagnostic: cos(k, Wk-derived key)
either way — win with k~x-key is not the mechanism.

## Novelty, honestly
Content-addressed memory is published (NTM/DNC lineage); deriving
the delta-rule write key from the value inside a pure delta LM at
this shape is our slice, no invention claimed. Prior-art audit
required before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) selfkey: k=normalize(P v) as above.
- (c) plain: decisive plain 263 FLA bf16, must replicate ~3.5083
  (P dead, Wk live; param-matched).
- (d) shuffledvalue control: identical P/compute; k derived from
  batch-rolled v — same key distribution, content link destroyed.
PASS (plain-selfkey) > 0.05 AND (shuffledvalue-selfkey) > 0.02.
Per-arm lr probes 600 exact schedule; timing abort >0.29 s/step;
leak 0.0; equiv gate P path bypassed == plain <1e-5; shuffle
bites k diff >1e-3; step-1500 early-kill T=0.00. Est AWS ~$1.2.

## Stability risks
q/k space mismatch early (lr probe; P init small-std so k starts
near-random unit — recorded risk, no warm-start rescue); key
collapse if v low-rank (key-cos diag); dead-Wk gradient absence
asserted, not a bug.

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-306 behind 305.
