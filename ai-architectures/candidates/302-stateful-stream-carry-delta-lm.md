# Candidate 302 — Stateful stream-carry training delta
# (designed Dec 18, 2026 ~09:30 EST, driver, behind 298)

## What previous results taught (standing rule Dec 17)
Eighteen straight kills (279-301 batch) say changing what the state
contains or how it is read/written inside a 256-char window earns
nothing: gates, erase variants, slots, ring, spectral, two-hop, and
the whole latent trio (301/299/300) all failed, shuffled controls
matching or beating real content. Every one of those legs shared an
untested assumption: state resets to zero every sequence and training
windows are random independent slices. The model is never trained to
use context older than 256 chars, and every eval window starts
mid-document with an empty state it must refill. 302 changes the
state lifecycle, not the rule: carry S across contiguous windows
during training so long-range use is actually trained. 298 (running)
tests objective pressure inside the window; 302 tests the window
boundary itself.

## Core mechanism (plain words)
Plain 263 FLA trunk unchanged, no added params. Training data as
32 parallel streams: each batch row advances through contiguous
256-char windows; per-layer state S is carried across steps
(detached between windows, truncated BPTT), via FLA initial_state /
output_final_state. Each stream restarts at a random offset with
probability 1/8 per step (and on wrap), so zero-state starts stay in
distribution for reset eval. Eval primary: standard random-window
reset eval, directly comparable to plain FLA 3.5083. Diagnostic:
contiguous-stream eval (carry across ordered val windows) reported
for all arms either way.

## Novelty, honestly
Stateful truncated-BPTT training is published in RNN practice
generally; no invention claimed. Tested claim is narrow: stream-carry
training of the pure delta shape at 263 geometry vs reset training,
with data order held identical in the control. Prior-art audit
required before any paper claim.

## Falsification (pre-registered)
d255 H4 dk32 dv64 seq256 batch32, 3000 steps, 2 seeds:
- (b) streamcarry: as above.
- (c) plain: decisive plain 263 FLA bf16 reset training, must
  replicate ~3.5083.
- (d) shuffledcarry control: identical streams, windows, restart
  schedule; carried state batch-rolled (shift 1) at each step —
  same data order and state statistics, wrong stream's state.
  Isolates state content from contiguous-data-order effects.
PASS (plain-streamcarry) > 0.05 AND (shuffledcarry-streamcarry)
> 0.02 on reset eval. Per-arm lr probes 600 exact schedule
(1.25e-3/2.5e-3/5e-3); timing abort if candidate >0.29 s/step
(VERIFY_ONLY first; expected ~plain + state copy); leak gate: carried
state depends only on earlier windows of the same stream (unit test:
perturb later window, earlier logits unchanged; restart rows get
zero state exactly), leak 0.0; equiv gate: carry disabled ==
plain <1e-5; diagnostic: stream-eval ppl and reset-eval bucket CE
(first-quarter bucket should gain most if mechanism is real).
Step-1500 early-kill T=0.00 applies. No added params.

## Stability risks
State magnitude drift over long carries (log state fro vs carry age;
restart prob bounds age, grad clip 1.0, lr probe); train/eval
mismatch on reset eval (restart prob 1/8 keeps ~12.5% zero-state
windows; bucket diagnostic decides); stream position bugs leaking
future text (causality unit gate + restart offset audit in pre-leg).

## Status
DESIGNED Dec 18, 2026 driver. Queued Q-proof-302 behind 298.
Scrap reserves reviewed same day (S-344 EFLA needs ||k||>=1.5, ours
L2-normed =1; S-340/S-342/S-319 published-core/tweak reserves) —
none folded, weaker than this batch.
