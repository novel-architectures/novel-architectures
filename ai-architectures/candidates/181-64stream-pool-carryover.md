# Candidate 181 — cross-window state carry-over under the 64-stream pool protocol (code-domain-first)

> Design batch 181, Dec 6, 2026. Local only, no AWS touched, no screen
> launched. Single-candidate batch, deliberately (169/170/171/172/175/
> 176/177/178/179 precedent): one well thought out experiment (Thomas, Dec 3).
>
> This is candidate 179's mechanism re-specified under a different
> protocol. 179 itself stays protocol-blocked: deviation (f) showed
> 8-stream sequential training does not reproduce random-window training,
> deviation (g) (re-spread K=25 + dual eval) was chosen as the repair,
> and deviation (h) measured that the repair FAILED its own 200-step
> diagnostic at K=25 (+0.1768/+0.1863 nats) and at the K=10 fallback
> (+0.1609/+0.1753), bar ≤ +0.10. The 64-stream pool is the measured
> lead out of that failure — it PASSED the same diagnostic ((a) 7.1418,
> (b) 6.7013 — gaps −0.022/−0.012 nats). But the pool is NOT the spec's
> chosen repair, its seq-256 diagnostic, smokes, and leak re-runs were
> never completed, and its verdict machinery was never built. This spec
> builds it: new spec, new tripwire/bar reasoning, and the dual-eval /
> bucket machinery re-thought for 64 streams. 179's file, spec, and
> screen script are left exactly as they are — 179 is closed as
> protocol-blocked, 181 is a new candidate, and Q-screen-179 stays
> BLOCKED (its script still asserts the superseded 8-stretch smoke
> anchors and must not be launched as-is).
>
> This is a CODE-domain-first design, same as 179: designed on code,
> screened on code, with a WikiText check as the secondary. The WikiText
> screen-scale search is converged (DESIGN-174-scrutiny.md,
> DEEP-FORMULATIONS.md §5) — no WikiText hypothesis survives — so the
> new mechanism is built for the domain where the run has an open wall,
> not for the domain where the wall is decomposed into pieces smaller
> than 0.13.

## Name

Cross-window state carry-over, 64-stream pool protocol: the model
remembers the previous window, trained on 64 rotating streams.

## Core mechanism (in plain words)

Same mechanism as 179, unchanged: every screen in this run trains and
evaluates on isolated windows — a 64-char window starts with a zero
recurrent state, predicts, and throws the state away. On code that
means every window starts mid-function with no enclosing scope: which
function it is inside, which names are defined, what the last few lines
did — all of it is before the window, and the state can never hold any
of it, no matter how many steps the model trains, because the boundary
erases it by construction.

This candidate stops erasing it. Training and eval both run on 64
parallel document streams in round-robin rotation; each stream consumes
consecutive windows of the same text in order, and the recurrent state
carries across the window boundary within a stream — the final state of
window k is the initial state of window k+1. The state is reset only at
the start of a leg and when a stream wraps to the start of the corpus
(or hits a file boundary, if the loader tracks one). Nothing else
changes: same mixer, same state structure, same loss, same tokens per
leg, same steps. The only difference between arms is what the state
holds at the start of a window — nothing, the true previous window, or
a wrong previous window.

What changes vs 179 is ONLY the batching protocol that makes the
carry testable at all. 179's 8 fixed stretches overfit (deviation (f)):
200 steps on the same 8 stretches adapts the model to those stretches
(train loss lower, held-out worse, +0.336/+0.378 nats). The pool
decouples pool size N from batch B=8: each step takes the next 8
streams in rotation, each stream advances one window per visit, and a
stream is revisited once every 8 steps. A leg still covers 409,600
chars, protocol v2 exactly — but the model trains on 64 stretches
instead of 8, and no stretch is ever visited twice in a row.

## Why it could beat the best config

- **The code wall is the run's largest unclosed wall, and it sits at
  seq-64.** On code (175, two-seed means): (b) 169(c) 4.3220 at seq-64
  vs the code bar 3.9976 — a 0.3244 wall, nearly twice WikiText's 0.169
  (169(c) 5.9423 vs bar 5.7737). At seq-256 on code the wall is already
  closed: (b) 4.9041 passes the code bar 5.0822 by 0.1781. So the code
  question is a SHORT-context question — exactly the scale where a
  64-char window holds ~2–4 lines of Python and the enclosing scope
  is always outside it. The mechanism fires where the wall is.
  (179's reasoning, unchanged — the wall has not moved since.)
- **The cold start is real and measured — on WikiText. On code its
  size is unmeasured, and there is a reason to think it is bigger.**
  The 172 bucket diagnostic (WikiText, seq-64, two-seed means) shows
  bucket 1 (positions 0–15) is the worst bucket for every arm:
  control (a) [1.9286, 1.7704, 1.8322, 1.8142], mean 1.8364 — bucket 1
  carries +0.092–0.109 nats of excess over a quarter of positions.
  DEEP-FORMULATIONS §5 caps eliminating that at ~0.14 ppl on
  WikiText. But a WikiText window's missing context is recoverable
  in ~16 chars — a code window's missing context is NOT recoverable
  in-window at all: the enclosing function and its defined names sit
  hundreds of chars back, and no position inside the window can
  reconstruct them. The §5 cap is a WikiText cap. This screen
  measures the code position-bucket profile for the first time (the
  172 instrument, on code), so the cold-start piece on code gets
  sized by measurement, not assumed. (179's reasoning, unchanged.)
- **The hard mass on code is exactly the positions that depend on
  enclosing scope.** The 178 content buckets (two-seed means, code,
  seq-64) decompose the (b) 1.4637-nat overall CE as: text positions
  1.4411, other-code positions 1.4917, post-switch code 1.2858. Text
  is easier than code, post-switch code is the easiest split in the
  run — the wall lives in plain code positions (1.49 nats, ~72% of
  positions), the positions whose prediction depends on which
  function you are in and which names exist. 177 showed scope exits
  are easy too (post-exit CE 1.1746 nats vs overall ~1.46). The
  remaining code-specific piece is the scope itself — and scope is
  precisely what a window cannot contain and a carried state can.
  (179's reasoning, unchanged.)
- **The claim is L∞-shaped, not a speed claim (DEEP-FORMULATIONS
  §6).** A reset-state model structurally cannot hold pre-window
  information at eval, at any step count — the boundary erases it.
  Carry-over removes a structural erasure, giving the model a
  capability the control lacks. §4's gap-decay objection (173: gaps
  shrink with more training) does not apply: carry-over adds zero
  tokens per leg (409,600 chars, protocol v2 exactly) — it changes
  what the state can hold per token, not how many tokens the model
  gets. (179's reasoning, unchanged.)
- **The base is the best code config measured.** (b) is 169(c) on
  code (4.3220 / 4.9041), which beats comp101 on code by 0.3616 /
  0.4281 (175). The mechanism is added to the config that already
  wins on code, not to a weak base where any change looks good.
- **The pool is the only protocol that has passed the diagnostic
  the repair had to pass.** Re-spread failed it twice (+0.18 at K=25,
  +0.18 at K=10 — the gap barely moves with K, so smaller K is not
  the fix). The pool passed it at both arms with the sign negative.
  That is a measurement, not an argument: the pool is the lead
  because it is the only batching that reproduces random-window
  training at 200 steps, and the carry-over question cannot be asked
  until the batching reproduces random-window training.
- **Honest sizing (stated before the screen).** If the code
  bucket-1 excess matches WikiText's ~0.10 nats over a quarter of
  positions, the max is ≈ 4.32 × (1 − exp(−0.10/4)) ≈ 0.11 ppl. If
  the unrecoverable-scope component is real, it could reach ~0.2.
  Realistic lever 0.05–0.15 — the same honest band as 177/178/179.
  This candidate does NOT claim to close the 0.3244 code wall; it
  claims to test whether the window boundary is a real piece of it.
  A screen that returns "(c) ties (b) and bucket 1 does not move" is
  a decided question, not a wasted test (176 precedent) — it would
  close the last state-lifecycle axis and leave the code wall with
  no unmeasured piece at all.

## The pool protocol — what was measured, what was not

The pool idea survives scrutiny as its own design only if the
incomplete verification is stated plainly. Here it is, from the
result JSONs (re-read this batch) and
`candidates/179-64stream-pool-alternative.md`:

**Measured (stands, NOT re-derived — the impl verifies, not re-runs,
the probe):**

- 200-step trend diagnostic, code, seed 0, OMP=3, seq-64 (script
  `/tmp/diag179-g64.sh`, log `logs/diag179-g64.log`, all four legs
  exit 0): (a) sequential-pool val 7.1418 (CE 1.9660) vs random
  7.3008 (CE 1.9880), total gap **−0.0220 nats**; (b) 6.7013 (CE
  1.9023) vs 6.7800 (CE 1.9140), total gap **−0.0117 nats**. Both
  within the ±0.10-nat criterion, and negative. Compare the
  8-stream build (+0.336/+0.378) and re-spread K=25 (+0.1768/
  +0.1863) and K=10 (+0.1609/+0.1753).
- Decomposition of the total gap (same saved checkpoints evaluated
  both ways, `eval_179_seq_vs_random.py` with N=64): training
  penalty (a) +0.0599 / (b) +0.0713 nats (the pool-trained model is
  that much worse under the SAME random eval); val eval-sampling
  offset (a) −0.0820 / (b) −0.0830 nats (sequential eval reads
  easier on val); test eval offset (a) +0.0162 / (b) +0.0136 nats.
  Test-split totals: (a) +0.079 / (b) +0.061 nats.
- Probe PROBE PASS on the pool build (`logs/probe-179-grad-g64.log`):
  (b) reproduces 169(c) exactly (params 1,183,952/1,064,111; 5-step
  11.392→6.609 WikiText / 10.608→5.750 code); derangements valid for
  seeds 0/1 over 0..63; random-mode assembly mismatches: none;
  lookahead diff 7.427e+00; (b)-sequential 5-step code 10.608→5.661
  (final gap −0.089 vs random, within ±0.50), WikiText 11.392→6.537
  (−0.071); (c)/(d) code 5.661/5.623. Flags-off bit-identical.
- The pool code is still in the trainer (`_SeqStreams` round-robin,
  per-row `last_warm`, derangement over N, `seq_eval_batches` in
  the result JSON) — verified present this batch by grep, inactive
  under the respread default.

**NOT measured (the gaps this spec closes before the screen, or
states as unmeasured):**

- Seq-256 200-step diagnostic: NEVER ran. Script
  `/tmp/diag179-g64-256.sh` launched, leg 1 ((a) seq) killed at
  21:36 EST in the kill wave (see below); legs 2–4 never ran.
  Seq-256 offsets are NOT measured — do not assume the seq-64
  offsets apply there. At seq-256 each pool stream gets only 25
  visits per leg (200 steps × 8 / 64), so the seq-256 chain depth
  equals re-spread's K=25 cap, not the seq-64 100-window chain.
  The seq-256 diagnostic is a PRE-SCREEN GATE in this spec (the
  impl runs it; if it fails, the screen does not proceed).
- Smoke30s under the pool protocol: NEVER ran. Script
  `/tmp/smokes179-g64.sh` killed at the ctrl leg, 21:36 EST. The
  smoke JSONs on disk are still the OLD 8-stream values. The impl
  re-measures them; the screen script asserts the re-measured
  values, never the 8-stream ones.
- Leak gates under the pool protocol: NOT re-run. (The leak-check
  cuts are self-contained crafted B=2 batches and do not use
  `_SeqStreams`, so the pool change alone does not touch the gate
  path — but this was not re-verified after the respread edit, and
  the spec requires the re-run.)
- The 800-step total is NOT measured. The 200-step total gap is
  small by CANCELLATION (+0.06 training penalty vs −0.08 val eval
  offset), not by the training effect vanishing — and the test
  split shows the cancellation breaking the other way (+0.061/
  +0.079 totals). The screen's tripwire is the check that catches
  it if the cancellation breaks at 800 steps. This spec does not
  hide the cancellation: the tripwire reads random eval (training
  only), the bars read sequential eval (within-regime), and the
  offset is reported per leg (see "Tripwire and bar reasoning").
- WikiText behaviour under the pool: unmeasured. The secondary's
  anchors use the same nats-form tripwire as the primary.

**The kill wave, 21:36 EST Dec 6 (02:36 UTC Dec 7) — cause unknown.**
At 21:36:17 EST every 179-trainer process on the VM died with exit
143 (SIGTERM) in the same minute: the pool agent's diag256 leg 1 and
ctrl smoke, and the repair agent's 30-step zz-test — and both driver
scripts then vanished with no DONE lines. No OOM (oomKills 0), no
command of mine sent a kill. Possibly a broad `pkill -f 179` or a
runtime reap. Do not assume; if it recurs, check `ps` first and look
for who holds the kill. LESSONS.md lesson: do not dispatch two agents
on overlapping repairs of the same candidate without a single owner —
they will edit the same trainer, the same probe, and the same spec,
and their background jobs will contend for 1.5 shared CPUs and get
killed together. Q-impl-181 is the single owner of the 179/181
trainer path until its verification is driver-verified DONE.

**Why the pool works — the hypothesis, stated as a hypothesis.**
Stretch count does not explain the measurements, so it is not the
variable. Penalty by stretch count: 8 stretches +0.32 nats,
256 stretches (re-spread K=25) +0.18, 64 stretches (pool) +0.06.
Re-spread has 4× the pool's stretches and 3× its penalty — the
ordering is wrong for a stretch-count story. What differs is
per-step diversity and visit spacing: the pool touches all 64
stretches every 8 steps and never visits the same stretch twice in
a row — between two consecutive windows of one stream, the model
trains on 7 other stretches' windows (56 windows). Re-spread visits
each stretch 25 times massed consecutively inside a block, then
jumps — the adaptation signature (train loss lower, held-out worse)
happens inside each block. The pool's spaced revisits wash the
adaptation out between visits. This is the mechanism-of-the-fix
hypothesis; the diagnostic is the check, not the proof — and the
screen's tripwire is the check at 800 steps.

**Chain depth, honestly.** Pool chains are 100 windows at seq-64
(6,400 chars — about a whole Python file's worth of scope) and 25
windows at seq-256. That is SHORTER than the original 8-stream
design's 800-window chains and LONGER than re-spread's 25-window
cap. The bucket-1 diagnostic needs one preceding window, so 100 is
more than enough for the stated prediction. If (c) ties, the
follow-up question is whether longer chains matter — but the
800-window design is untestable (it overfits), so 100 is the longest
honest chain available. The probe logs carried-state norms across the
chain (windows 1 / 2 / 5 / 10 / 25 / 50 / 100 at seq-64) and asserts
no NaN/inf and norms within an order of magnitude of window 1 — a
new assertion the re-spread probe never had to make, because its
chains capped at 25.

## Tripwire and bar reasoning (the new part — read this first)

The pool protocol cannot reuse 179's tripwire and bars as written,
and the reasons are arithmetic, not preference:

- **179's screen tripwire (±0.10 ppl on random eval) is unusable
  under the pool.** The measured 200-step training penalty is
  +0.06/+0.07 nats. At val ~4.3 (800 steps) that is ≈ +0.26/+0.30
  ppl — it would trip a ±0.10 ppl band even if the penalty never
  grows. Ppl bands shrink as val falls; the penalty is in nats.
  The tripwire is therefore restated in NATS: (b) random-eval vs
  4.3220/4.9041 within ±0.10 nats, (a) vs 4.4976/5.5822 within
  ±0.10 nats. Same ±0.10 number as the 200-step diagnostic bar, now
  applied at 800 steps. The measured 200-step penalties (+0.06/
  +0.07) pass it with 0.03–0.04 nats of headroom — tight, and
  honestly so: the tripwire is the check that catches the penalty
  growing at 800 steps.
- **Bars must be within-regime, not crossed with the random-eval
  anchors.** The sequential-eval offset on val is −0.08 nats
  (sequential eval reads easier) — that alone is ≈ 0.35 ppl at val
  ~4.3, larger than the bar margin and larger than the verdict
  threshold. If (c)'s sequential-eval val were checked against a
  bar from random-eval (a), a (c) that merely tied (b) would pass
  the bar on the offset alone, with zero carry benefit. So: bar =
  re-measured (a) SEQUENTIAL-eval mean − 0.5 ppl, computed per
  screen from the landed (a) legs, exactly the protocol-v2 form but
  read on the verdict eval. Both (a) and (c) are read on the same
  128 sequential windows, so the offset cancels in the bar check
  exactly as it cancels in the (c)-(b) gap.
- **The honest cost of within-regime bars.** Pool-(a) carries the
  +0.06-nat training penalty, so the within-regime bar sits ≈ 0.26
  ppl higher (easier) than the standard bar (3.9976 → ≈ 4.26 at
  seq-64). A PASS under the pool is therefore slightly inflated vs
  a standard-regime PASS. Three mitigations, all stated here: (1)
  the tripwire bounds the regime penalty at ≤ +0.10 nats — the
  inflation is capped; (2) the PASS rule ALSO requires (c) beat
  (b) by ≥ 0.10 at seq-64 with (d) tying or losing — the (c)-(b)
  gap is a within-regime comparison, unaffected by where the bar
  sits; (3) a pool PASS proposes a GPU proof on code in the
  STANDARD regime (random-window training), which is the downstream
  check that settles whether the gain survives outside the pool.
  The LOCATED FINDING branch — the realistic outcome — rests
  entirely on the within-regime gaps, not on the bar.
- **Offset-adjusted anchors are REJECTED (the pool file's
  suggestion, not adopted).** The pool file proposed anchors =
  random anchors adjusted by the measured 200-step offsets
  (seq-64: (a) 4.4976 × exp(−0.0220) = 4.3997, (b) 4.3220 ×
  exp(−0.0117) = 4.2718). That bakes a 200-step-measured offset
  into an 800-step bar — but the offset FLIPS SIGN across splits
  (−0.082 on val, +0.015 on test). An offset that flips sign is
  sampling noise, not a correction. Within-regime bars do not
  adjust by noise: they read (a) and (c) on the same eval, so the
  offset cancels instead of being estimated.
- **The verdict gaps are sequential-eval gaps, all arms on the
  same 128 windows** — the offset is a property of the eval windows
  and applies to every arm equally, so it cancels. The per-leg
  `val_eval_offset_nats` = ln(val_seq) − ln(val_random) is reported
  for every arm (expected ≈ −0.08 nats on val; the sign and size
  are reported, not tripwired — the offset is noise, and
  tripwiring on noise would stop a good screen for a sampling
  artifact).

## Why this is NOT a re-proposal of 132 / 139 / 148 / 176 / 173 / 177 / 178 — and not of re-spread

The mechanism distinctions are 179's, unchanged — the mechanism is
179's, so the distinctions carry over exactly:

- **Not 148 (chunkwise TTT, closed).** 148 updated fast WEIGHTS at
  test time. 181 updates no weights anywhere. The carried object is
  the recurrent ACTIVATION state; no test-time training, no fast
  weights, no chunking.
- **Not 139 (learned state reset, closed) and not 177 (scope-exit
  decay, closed).** 139's gate learned a flat ~25% flush; 177's
  deterministic decay halved the state at scope exits and proved
  inert. 181 NEVER forgets: no flush, no decay, no attenuation at
  any position. Persistence across a boundary instead of erasure at
  one. If 177's lesson ("the state already overwrites fast enough")
  transfers, (c) ties (b) and the screen decides that; but the
  transfer is not assumed, because overwriting within a window and
  erasing between windows are different claims.
- **Not 132 (two-level fast-weight memory, closed).** 132's slow
  state was a second TIMESCALE consolidated every 8 tokens behind
  a learned gate the model shut (|gate| < 0.011). 181 has one state,
  one timescale, no consolidation, no learned gate to shut. The
  carry is deterministic and computed from the input order; there
  is nothing for the optimizer to close.
- **Not 176 (position-weighted loss, closed) and not 136 (focal,
  closed).** The loss is untouched — same CE, same per-position
  weights (uniform), training and eval. This candidate changes what
  the state carries, not what the loss counts.
- **Not 173 (length, closed).** 173 doubled the tokens per leg and
  the gaps shrank. 181 keeps the tokens per leg exactly at 409,600
  (protocol v2) — the window count, the step count, and the chars
  per leg are all unchanged.
- **Not dynamic evaluation (a protocol question, DESIGN-174).**
  Dynamic evaluation takes gradient steps on the eval prefix. 181
  takes no gradient steps at eval — the state update is the model's
  ordinary forward.
- **Not re-spread (deviation (g), FAILED).** Re-spread caps the
  carry chain at 25 windows by resetting state every K steps, and
  it failed its own diagnostic at both K values — the gap barely
  moves with K (+0.177 at K=25, +0.161 at K=10), so smaller K is
  not the fix. The pool keeps one uninterrupted carry chain per
  stream for the whole leg (100 windows at seq-64) and passed the
  diagnostic. A PASS under one is not a PASS under the other, and
  the two designs must not be merged (the pool file's warning,
  kept).
- **Not offset-adjusted anchors.** See "Tripwire and bar reasoning"
  — the offset flips sign across splits, so it cannot correct an
  anchor. Within-regime bars instead.

## What it would fail at

- The model already recovers everything it needs within ~16 chars
  of a window (the 172 bucket shape holds on code too) → bucket 1
  does not move, (c) ties (b), KILLED. The screen decides this, not
  the spec.
- Warm state anywhere helps, content or not: (d) matches (c) → the
  gain is a nonzero initial state, not the preceding window's
  content → the content claim is KILLED (the warm-state observation
  is recorded, see "Verdict rule"). The follow-up would then be a
  learned init, not a re-test of carry-over.
- Wrong-content state actively pollutes: (d) loses to (b) while (c)
  ties (b) — carry-over is content-sensitive but the true content
  does not help at this scale → KILLED, with the pollution finding
  recorded.
- The pool training penalty grows at 800 steps: the tripwire fires
  (random-eval (b) more than +0.10 nats above 4.3220) → the screen
  STOPS with no verdict — a protocol finding, not a mechanism
  result. The 200-step penalty (+0.06/+0.07) leaves only 0.03–0.04
  nats of headroom, so this is a live risk, stated before the screen.
- The carried state drifts out of the trained range over a
  100-window chain (norms grow or collapse past window 25) → the
  screen measures drift, not carry; the probe's chain-norm
  assertion (windows 1 / 2 / 5 / 10 / 25 / 50 / 100) is the check
  that catches it before the screen, and if it fails the screen
  does not proceed.
- The state does not survive the boundary in usable form (the
  carried state is dominated by the most recent chars, which the
  new window re-derives in a few positions anyway) → bucket 1
  moves < 0.05 nats and (c) ties (b); the follow-up would be
  carrying a compressed summary instead of the raw state, not a
  re-test of the raw carry.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-64 on code (sequential-eval gaps).
- (c) ≈ (d) within 0.05 at seq-64 on code (no content effect — the
  carry helps wherever it comes from, so the preceding-window story
  is wrong).
- (c) gains at seq-64 but loses ≥ 0.05 at seq-256 (a trade, the 167
  reversal shape — the carry helps short context by hurting long).
- Bucket 1 does not improve while (c) ties (b): the cold-start
  story has no location.
- The tripwire fires: pool training at 800 steps does not reproduce
  random-window training within ±0.10 nats — the protocol fails,
  and the mechanism stays untested (a protocol finding, not a kill).

## Falsifiable prediction

Gaps vs the (b) replication anchor, 169(c) on code, 64-stream pool
protocol + dual eval (4.3220 seq-64 / 4.9041 seq-256, random-window
values — the sequential-eval anchor is re-measured by the screen
itself). All gaps below are sequential-eval gaps vs (b)
sequential-eval; the tripwire and bars are defined in "Tripwire and
bar reasoning" above.

- (c) beats (b) by **≥ 0.10 at seq-64** (4.3220 → ≈ 4.22 on the
  random-eval scale) with **≤ 0.05 give-back at seq-256**, AND (d)
  ties (b) within 0.05 at seq-64 or loses to (b) (the content, not
  the warmth, is the mechanism), AND the position bucket moves:
  bucket-1 CE (positions 0–15) improves by **≥ 0.05 nats** vs (b)
  while buckets 2–4 move ≤ 0.02 nats.
- (d) ties (b) at both screens (within 0.05) — a warm but
  wrong-content state buys nothing, as the state-pollution lines
  predict — or loses to (b), which is even stronger separation.

## Pool batching (the protocol — replaces 179's "Sequential batching")

- **Current behaviour (verified in the code).** Training draws
  `lm.batch(batch, seed=1000 + step)` — a fresh random window per
  step, seeded by step. Eval draws `lm.batch(batch, seed=90000 + i,
  split=split)` — 10 fresh random batches. Every window starts
  with a zero recurrent state; the state never crosses a batch
  boundary. No candidate has ever changed this.
- **New behaviour, all arms identically — training: 64-stream pool,
  round-robin rotation.** N = 64 parallel streams; each step takes
  the next 8 streams in rotation (B = 8), each stream advances one
  window per visit. Every stream consumes consecutive windows of the
  same text in order; the state carries across window boundaries
  within a stream exactly as 179 specified. A leg covers 409,600
  chars total, protocol v2 exactly: seq-64, 800 steps × 8 streams
  × 64 chars; seq-256, 200 steps × 8 × 256 chars. The model trains
  on 64 stretches per leg (6,400 chars each at seq-64, 6,400 at
  seq-256 — 25 windows × 256 chars), each visited 100 times at
  seq-64 (25 times at seq-256), once every 8 steps. No re-spread:
  `--hnet-seq-respread-k 0` — the respread default must be fixed
  first (see Implementation, deviation (a)). Stream start offsets
  are uniform across the split, seeded per leg, logged
  (`stream_offsets` lists the 64 start offsets in order).
  Invocation: `--hnet-seq-streams 64 --hnet-seq-respread-k 0`.
- **New behaviour — eval: dual eval, both numbers in every result
  JSON.** (1) Random eval, the standard 10 random batches:
  `val_perplexity` — the anchor/tripwire eval. (2) Sequential eval:
  max(10, 2·N//B) = 16 batches, 128 windows, every stream visited
  twice, half the eval windows warm: `val_seq_perplexity` plus the
  bucket fields — the verdict eval. The FIRST visit of each stream
  is cold for every arm (state starts at zero) — 64 of 128 eval
  windows — so the warm-window-only bucket-1 diagnostic is reported
  alongside the all-window buckets: `val_bucket1_warm_ce` is bucket
  1 over SECOND-VISIT windows only (64 windows), per-row from
  `_SeqStreams.last_warm` (the 179 definition — windows 2–10 of
  each stream — does not map onto a 2-visit eval and is superseded
  here). The per-leg eval-sampling offset `val_eval_offset_nats` =
  ln(val_seq) − ln(val_random) is reported for every arm (expected
  ≈ −0.08 nats on val, the measured pool offset; it cancels in the
  verdict gaps, which are all sequential-eval gaps between arms
  under the same eval). The result JSON gains `seq_eval_batches`
  (= 16).
- **State lifecycle.** (b): state reset to zero at every window
  (the current behaviour, on pool windows). (c): the final
  recurrent state of window k becomes the initial state of window
  k+1 within a stream, in training and eval identically; the state
  sits stored while the stream is idle between its visits (N/B − 1
  = 7 steps) and is restored on revisit. (d): the same carry
  machinery, but each stream receives the final state of a
  DIFFERENT stream — a fixed derangement of all 64 streams, seeded
  per leg, logged; the probe asserts no stream receives its own
  state, for seeds 0/1 over 0..63. Reset to zero at leg start, and
  on corpus wrap (or at a file boundary, if the loader tracks one —
  the impl logs every reset event with its cause; zero wraps are
  expected inside a leg, since a leg covers 6,400 chars per stream
  and the splits are far larger).
- **Fairness tripwire (restated in nats — see "Tripwire and bar
  reasoning").** (b) under RANDOM eval must reproduce 169(c)-on-code
  4.3220 / 4.9041 within ±0.10 nats, and (a) under random eval must
  reproduce 4.4976 / 5.5822 within ±0.10 nats. If either fails, the
  screen STOPS with no verdict — the pool did not reproduce
  random-window training at 800 steps, and that is a protocol
  finding to investigate, not a mechanism result. The tripwire is a
  pure training check: the sequential-eval number is reported with
  its offset, not tripwired. If the tripwire fires, the driver
  decomposes it from the recorded numbers: random-eval (b)
  reproducing the anchors while sequential-eval (b) misses means
  the miss is eval sampling; random-eval (b) missing too means the
  miss is training (the pool penalty grew at 800 steps, and 181
  stays blocked).

## Carry definition (hard requirements)

- **What is carried.** ALL recurrent mixer states in the 169(c)
  config: the encoder1 HGRN2 state (pass 1, the raw-char state),
  the pass-2 vector mLSTM state, and the decoder lattice mixer
  states. The mechanism is "the state persists across the window
  boundary", and the state is the model's memory — carrying a
  subset would confound "carry-over helps" with "which state
  matters". A subset carry is a follow-up if (c) fires, not part
  of this screen. (179's definition, unchanged — the carried object
  is the same; only the batching changed.)
- **How it is carried.** The trainer holds one state object per
  stream (64 of them); after each forward it stores the model's
  final recurrent state; before the next forward on the same stream
  it restores it — including across the 7-step idle gap between
  visits. The model exposes a get/set state interface (already
  built for 179, verified Dec 6 ~20:42 EST); default off =
  bit-identical to the current behaviour (the probe asserts
  flags-off equality on identical windows). No parameters are
  added: (c)/(d) add 0 params over (b), exactly like 177/178/179.
- **Where it applies.** Every recurrent state, training and eval
  identically (it is part of the forward, not a training-only
  intervention). The (a) control arm is NOT carried — (a) is the
  control as measured in 175 (reset state, pool windows).

## Arms (protocol v2, tokens-matched, code corpus primary)

- (a) Matched H-Net on code, 64-stream pool batching, reset state —
  control, replication anchor: seq-64 4.4976 (4.4920 / 4.5031),
  seq-256 5.5822 (5.5999 / 5.5645) (175, random-window eval — the
  sequential re-measurement is reported with its offset, see the
  tripwire; the random-eval number is the tripwire check).
- (b) 169(c) on code, 64-stream pool batching, reset state —
  replication anchor: seq-64 4.3220 (4.3328 / 4.3111), seq-256
  4.9041 (4.8727 / 4.9355) (175). Best code config measured; the
  base.
- (c) (b) + cross-window state carry-over, 64-stream pool — primary.
- (d) (b) + cross-window carry-over from a permuted stream
  (wrong-document state), fixed derangement of all 64 streams per
  leg — mechanism control.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly, `--lm-data code`
on every primary leg (175 precedent). 21 primary result files (5 smokes
+ 16 legs), filenames `cpu-screen-181-*`. Params: (c)/(d) add 0 over
(b) (1,064,111 code); (d)−(c) param delta 0 by construction.

**Secondary WikiText check (verdict-neutral, same screen).** Arms (b)
and (c) on WikiText, 8 legs (2 arms × 2 seqs × 2 seeds) + 3 smokes,
filenames `cpu-screen-181-wt-*`. Same flags, same pool machinery +
dual eval — on prose the streams are consecutive WikiText windows.
Anchors: (b) 169(c) 5.9423 / 6.3479 (random eval); control (a) is NOT
re-run on WikiText (reproduced exactly by every screen since 167:
6.2737 / 6.9980). Honest expectation: small — DEEP-FORMULATIONS §5
caps the WikiText cold-start piece at ~0.14 ppl, and the secondary
exists to test whether carry-over reaches that cap, not to pass
anything. The WikiText legs are reported, never verdict-bearing; a
WikiText regression does not change a code verdict and a WikiText gain
does not create one. The WikiText tripwire uses the same nats form
((b) random-eval within ±0.10 nats of 5.9423/6.3479); WikiText pool
behaviour is otherwise unmeasured.

## Bars

- Code seq-64 bar = re-measured (a) code seq-64 SEQUENTIAL-eval mean
  − 0.5 ppl (within-regime — see "Tripwire and bar reasoning").
  Expected ≈ 4.26 (standard-regime bar 3.9976 + the ≈ +0.26 ppl
  pool penalty); the exact value is computed per screen from the
  landed (a) legs, never assumed.
- Code seq-256 bar = re-measured (a) code seq-256 SEQUENTIAL-eval
  mean − 0.5 ppl (expected ≈ 5.34; same computation, same caveat).
- WikiText secondary bars (reference only, not verdict-bearing):
  5.7737 / 6.46, on the standard random-eval anchors.

## Verdict rule (code screen only — all gaps sequential-eval unless stated)

- **PASS** if (c) passes BOTH within-regime code bars AND beats (b)
  by ≥ 0.10 at seq-64 AND (d) ties (b) within 0.05 at seq-64 or
  loses to (b). A PASS proposes a GPU proof on code in the STANDARD
  regime (random-window training) — the downstream check on the
  pool's bar inflation (see "Tripwire and bar reasoning"). Near-
  unreachable by construction (needs 0.3244 at seq-64 on the
  standard scale) — the rule form is standard, the expectation is
  not a pass.
- **LOCATED FINDING** if (c) beats (b) by ≥ 0.10 at seq-64 with ≤ 0.05
  give-back at seq-256 AND (d) ties (b) within 0.05 at seq-64 or
  loses to (b). The bucket signature is reported with the finding:
  if bucket-1 CE improves ≥ 0.05 nats vs (b) with buckets 2–4 moving
  ≤ 0.02, the finding is "located at window cold start"; if the
  bucket does not separate, the finding is "the carry helps,
  localization unresolved" — still a located finding about the
  carry (the (d) control is the decisive discriminator), with the
  bucket non-movement recorded. The warm-only bucket 1 (second-visit
  windows) is reported alongside: a warm-only improvement with a
  flat all-window bucket 1 would mean the first-visit cold windows
  dilute the effect, not that the effect is absent.
- **KILLED** if (c) ties or loses to (b) at seq-64 (< 0.05), or (c)
  ≈ (d) within 0.05 at seq-64 while (c) beats (b) (warm state, not
  content — record the warm-state observation for the design
  record; the follow-up would be a learned init, not a re-test),
  or (c) gains ≥ 0.10 at seq-64 but loses ≥ 0.05 at seq-256 (trade
  — the 167 reversal shape). A (d)-loses-to-(b) outcome with (c)
  tying (b) is also KILLED (content-sensitive, no gain at this
  scale), with the pollution finding recorded.
- **INCONCLUSIVE** if (c) beats (b) by 0.05–0.10 at seq-64. No third
  seed owed (156/158 precedent).
- **NO VERDICT (screen stops)** if the tripwire fires — (a) or (b)
  random-eval outside ±0.10 nats of its anchor. That is a protocol
  finding, recorded in the candidate file and LESSONS.md, not a
  kill of the mechanism. 181 stays blocked and the next design
  decides from the recorded random-eval / sequential-eval split
  whether the miss is training or eval sampling.
- **No PASS branch can fire on the WikiText secondary.** Honest
  expectation (stated before the screen): most likely INCONCLUSIVE /
  small — realistic lever 0.05–0.15, and the screen's product is the
  decision whether the window boundary is a real lever on code plus
  the first code wall decomposition by position. A screen that
  returns "(c) ties (b) and bucket 1 does not move" is a decided
  question, not a wasted test (176 precedent).

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-181-screen.sh`; seq-64
  legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags
  (pool flags: `--hnet-seq-streams 64 --hnet-seq-respread-k 0` plus
  the carry flags); leaky controls must FAIL (gate not blind),
  including the future-state carry leaky control (state built from
  the window after the gate window) and the vector/HGRN2 leaky
  controls on (c)/(d). The carried state contains only past-window
  chars by construction — the gate is the proof, not the argument.
  The gates were NOT re-run under the pool protocol (see "what was
  not measured") — the re-run is part of Q-impl-181, not assumed.
- Grad probe PASS (see Implementation — the probe is restored to
  the pool assertions, adds the seq-256 diagnostic gate and the
  100-window chain-norm assertion).
- **Position-bucket reporting (mandatory, 172 instrument pattern,
  on code for the first time):** every primary leg's result JSON must
  carry BOTH evals — `val_perplexity` (random eval) and
  `val_seq_perplexity` (sequential eval) plus `val_eval_offset_nats`
  = ln(val_seq) − ln(val_random) — and, on the sequential eval,
  `val_bucket1_ce` … `val_bucket4_ce` (mean CE on positions
  0–15 / 16–31 / 32–47 / 48–63 at seq-64, quarters at seq-256),
  `val_bucket1_warm_ce` (bucket 1 over SECOND-VISIT windows only —
  64 windows, per-row `last_warm`; the 179 windows-2–10 definition
  is superseded by the 2-visit pool eval), `val_bucket_n`,
  `stream_offsets` (the 64 start offsets in order),
  `stream_wrap_count`, `seq_eval_batches` (= 16), computed on the
  same sequential eval batches as the screen val, and the summary
  block must print, per arm and per screen, the (c)-vs-(b)
  and (d)-vs-(b) movements on all four buckets plus the warm-only
  bucket 1, all on the sequential eval. The instrument check
  (position-weighted mean of the four buckets vs sequential val CE
  within ±0.05 per leg) runs in the summary block, 172 precedent.
  The WikiText secondary legs carry the same fields (report the
  counts, do not assert on them).
- **Tripwire check in the screen script (mandatory).** After the
  (a)/(b) legs land, the script computes the random-eval tripwire
  ((b) vs 4.3220/4.9041, (a) vs 4.4976/5.5822, ±0.10 nats) and
  STOPS with no verdict if it fires — the legs already run are
  kept and reported as the protocol finding. The bars are computed
  from the landed (a) SEQUENTIAL-eval means (within-regime), never
  from the random-eval anchors. The script must not contain the
  superseded 8-stretch smoke anchors (18.8605 / 20.3158) anywhere.
- Smoke30s: code control smoke 15.0259 exact (175 — no 14.2867 on
  code); (a)/(b) smoke anchors are RE-MEASURED by the impl under
  the pool protocol and the script asserts the re-measured values
  within ±0.20 — the on-disk values (18.8605 / 20.3158) are the
  8-stretch protocol and are superseded (a 30-step pool smoke
  covers ~3–4 visits per stream; the re-measured values are
  expected between the random-window values 14.4027 / 14.4691 and
  the 8-stretch values, closer to random). The (b) smoke runs on
  pool windows (state reset per window for (b)); (c)/(d) smokes
  recorded, not asserted (new state dynamics change smoke val by
  construction; record the values), as are the sequential-eval
  smoke values for all arms. WikiText secondary smokes: (b)
  re-measured the same way (random-window value 12.9853 local, for
  reference). Step-cost bound 3.0× vs the (a) control on each corpus
  (carry-over is a state save/restore, ~0 added compute, so the
  cost should stay ~169(c)'s ~2.3–2.6×; if it does not, the impl
  is wrong).
- Replication anchors (random eval, nats-form tripwire): code (a)
  reproduces 4.4976 / 5.5822 within ±0.10 nats; code (b) reproduces
  169(c)-on-code 4.3220 / 4.9041 within ±0.10 nats; WikiText (b)
  reproduces 5.9423 / 6.3479 within ±0.10 nats. If any fails, the
  screen stops (the tripwire above). The sequential-eval (b) number
  is reported with its offset, not anchored — and the bar is read
  off the sequential-eval (a), not the random-eval anchor (see
  "Tripwire and bar reasoning").

## Implementation (Q-impl-181, local only)

### What is already built (verify, do NOT re-derive)

- The pool batching in `prototypes/torch_lab/train_hnet_charlm.py`:
  round-robin `_SeqStreams` (N > B, next B streams per step),
  per-row `last_warm`, derangement over N, `seq_eval_batches` in
  the result JSON. Verified present this batch by grep; the probe
  is the check that it still works after the respread edit.
- The carry plumbing from 179 (verified Dec 6 ~20:42 EST): state
  get/set interface in `hnet.py` covering ALL recurrent mixer
  states in the 169(c) config, carry flags, (d) derangement,
  bucket instrument, leak-check carry path with the crafted
  two-window batch and the future-state leaky control. NOT
  re-derived.
- The pool probe assertions as measured (`logs/probe-179-grad-g64.log`):
  derangements valid seeds 0/1 over 0..63, random-mode assembly
  check over one full rotation (8 batches, 9th batch init vs
  stored states), (b)-sequential 5-step gaps within ±0.50.
- The 200-step diagnostic results and checkpoints:
  `results/cpu-screen-179-{a,b}-{seq,rand}200-g64.json`,
  `checkpoints/cpu-screen-179-{a,b}-seq200-g64-final.pt`,
  `logs/diag179-g64.log`, `prototypes/torch_lab/eval_179_seq_vs_random.py`
  (accepts N as a third arg).

### What must change / be done

- `prototypes/torch_lab/train_hnet_charlm.py`: fix the landmine
  (deviation (a)) — `--hnet-seq-respread-k` defaults to 25 while
  the validation raises when respread_k is truthy and no streams
  are given, so EVERY random-mode hnet training run through the
  CLI now exits 1 unless `--hnet-seq-respread-k 0` is passed
  explicitly. Change the CLI/`run_hnet` default to 0 (the
  `_SeqStreams` constructor default is already 0). This is a
  one-line fix with a run-wide effect — record it as a deviation
  and verify no other caller depends on the 25 default (the
  re-spread design is dead; its only caller was the 179 repair).
  Pool invocation after the fix: `--hnet-seq-streams 64
  --hnet-seq-respread-k 0` (pass k=0 explicitly anyway — the
  screen script must not depend on the default).
- `prototypes/torch_lab/probe_179_grad.py` → restore as the 181
  probe (rename to `probe_181_grad.py` or keep the 179 name with a
  header stating it is the pool build — the impl decides, and
  records the choice; the file on disk is currently the RESPREAD
  version and its assertions do NOT apply to the pool): restore
  the pool assertions from the g64 log (N=64/batch 8, derangement
  over 0..63 seeds 0/1, random-mode assembly over one full
  rotation), PLUS the new checks — the 200-step diagnostic gate at
  seq-64 AND seq-256 (see below), and carried-state norms across a
  100-window chain (windows 1 / 2 / 5 / 10 / 25 / 50 / 100 at
  seq-64; 1 / 2 / 5 / 10 / 25 at seq-256), asserting no NaN/inf
  and norms within an order of magnitude of window 1.
- **The 200-step diagnostic gate (the impl's falsifiable check, run
  by the probe before the screen):** pool training, code, seed 0,
  OMP=3, (a) and (b) at seq-64 AND seq-256, random-eval vs the
  random-trained references. Seq-64 references are 7.3008 / 6.7800
  (already measured). Seq-256 references are NOT measured — the
  impl measures them first with random-mode legs at seq-256, 200
  steps (this needs the landmine fix). Bar ≤ +0.10 nats each arm,
  each seq. If any of the four fails, STOP and report — the pool
  does not reproduce random-window training at that seq, the
  screen does not proceed, do not weaken the bar. The probe logs
  the train-vs-eval decomposition for each (same saved weights
  evaluated both ways, `eval_179_seq_vs_random.py` with N=64).
- `scripts/leak-check.py`: re-run the gates with the actual pool
  flags for all four arms (PASS 0.000e+00; leaky controls incl.
  future-state carry must FAIL). No new leaky control is owed —
  the carry path is already gated (179, Dec 6 ~20:42 EST) — but
  the re-run is mandatory because the gates were never run under
  the pool protocol and the trainer has been edited twice since
  (respread + the landmine fix).
- Smoke30s re-measured under the pool protocol on code and
  WikiText (the on-disk values are the superseded 8-stretch
  numbers). Ctrl smokes stay exact (15.0259 code / 14.2867
  WikiText — the ctrl is random-window, unaffected by the pool).
- `scripts/cpu-screen/run-181-screen.sh`: modeled on
  `run-179-screen.sh` (21 primary files) PLUS the 11-file WikiText
  secondary leg set (same script, `--lm-data` per leg set). 32
  result files total. Pool flags on every leg
  (`--hnet-seq-streams 64 --hnet-seq-respread-k 0`), 16-batch
  sequential eval, new smoke anchors from the re-measurement,
  tripwire check in the script (stops with no verdict if it
  fires), within-regime bars computed from the landed (a)
  sequential-eval means. The launch spec's `sync_files` must
  include `screen-protocol.sh`, `train_hnet_charlm.py` (changed
  file), `hnet.py` (changed file, if the state plumbing is
  touched), `probe_181_grad.py`, and `scripts/leak-check.py` — AND
  any other file the state plumbing touches (177 lesson: the 177
  impl edited lattice.py/hgrn2.py and the launch spec never synced
  them, so attempt 1 ran pre-177 copies and the decay silently
  never applied — the same class of bug as 161 attempt 2 /
  171-paired; the impl agent must list every touched file in the
  sync set and the driver verifies md5 on the instance before
  launch). Single owner: Q-impl-181 owns the 179/181 trainer path
  until driver-verified DONE — check `ps` before starting any
  long local job, and do not run concurrently with any other 179
  job (kill-wave lesson, 21:36 EST Dec 6).

### Grad probe (modeled on probe_179_grad.py, pool build)

**Must end PROBE PASS.** (b)-pool reproduces 169(c) within the
screen's anchor tolerance on both corpora: params 1,183,952
(WikiText) / 1,064,111 (code); 5-step losses 11.392 -> 6.609
(WikiText) / 10.608 -> 5.750 (code) (178 probe values — the pool
re-measurement is expected within ±0.10 of these in val terms; the
probe asserts the loss trajectory, not the exact 5-step numbers,
if pool batching shifts them — the ±0.10 reproduction stays as
the SCREEN's tripwire on 800-step val means, where the draw noise
averages out). (c)/(d) add 0 params over (b); flags off is
bit-identical to flags on with carry-over disabled. Carry
assertions: the carried state is nonzero after window 1 (state norm
> 0, logged); (c) window-2 logits differ from (b) window-2 logits
on identical windows (max |logit diff| > 0); the (d) permutation
is a derangement over all 64 streams (no stream receives its own
state, asserted for seeds 0/1); a second consecutive window with
carry-over differs from the same window evaluated cold; 5-step
training on code and WikiText with nonzero mixer grads and falling
loss. Chain-norm logging: carried-state norms across a 100-window
chain (windows 1 / 2 / 5 / 10 / 25 / 50 / 100), no NaN/inf, norms
within an order of magnitude of window 1. The 200-step diagnostic
gate (seq-64 AND seq-256, bar ≤ +0.10 nats each arm, random-eval)
runs as part of the probe — if it fails, the screen does not
proceed. Honest note (from the pool probe): at 5-step scale (c)
cannot differ from (b) in training — no stream is revisited within
5 steps (first revisit is step 8); the carry evidence at probe
scale is the window-2 assertions; the carry fires in the 200-step
diagnostic (12 visits/stream at seq-64 by step 100).

### Leak gates

All four arms PASS at worst diff exactly 0.000e+00 with their actual
(pool) flags; leaky controls FAIL (gate not blind), including the
future-state carry leaky control (state built from the window after
the gate window) and the vector/HGRN2 leaky controls on (c)/(d).

### Smoke30s

Code (`--lm-data code`): ctrl 15.0259 exact; (a)/(b) assert the
RE-MEASURED values under the pool protocol within ±0.20 — the
on-disk values 18.8605 / 20.3158 are the 8-stretch protocol and are
superseded (the re-measured values are expected between 14.4027 /
14.4691 and 18.8605 / 20.3158, closer to random); (c)/(d) recorded,
not asserted, as are all sequential-eval smoke values. WikiText:
ctrl 14.2867 exact, (a)/(b) re-measured the same way
(random-window values 13.9129 / 12.9853 for reference). Step costs
inside the 3.0× bound on both corpora.

### Parameter counts (d=64)

- (a) matched H-Net: 755,279 code / 875,120 WikiText.
- (b) 169(c): 1,064,111 code / 1,183,952 WikiText.
- (c) carry-over: 1,064,111 code / 1,183,952 WikiText — adds 0
  over (b).
- (d) random-stream carry: 1,064,111 code / 1,183,952 WikiText —
  adds 0 over (b); (d)−(c) param delta 0 by construction.

### Spec deviations

- (a) [TO BE FILLED by Q-impl-181] The respread-k default landmine
  fix: `--hnet-seq-respread-k` default 25 → 0 in the CLI/`run_hnet`
  defaults. Record what was verified about other callers.
- (b) [TO BE FILLED by Q-impl-181] Probe restoration: what was
  restored from the pool build, what is new (seq-256 diagnostic,
  100-window chain norms), probe file name.
- (c) [TO BE FILLED by Q-impl-181] Seq-256 random-trained
  references (200-step) and the diagnostic gate numbers (four
  legs, nats gaps vs bar).
- (d) [TO BE FILLED by Q-impl-181] Leak-gate re-run numbers under
  pool flags; smoke re-measurements; run-181-screen.sh verification
  (bash -n, protocol-v2 assert, 32 files, tripwire check present,
  no 8-stretch anchors).

### Stale vs current verify/probe files

- CURRENT (stands, NOT re-derived): `logs/probe-179-grad-g64.log`
  (PROBE PASS on the pool build); `logs/diag179-g64.log` (200-step
  seq-64 diagnostic, all four legs exit 0);
  `results/cpu-screen-179-{a,b}-{seq,rand}200-g64.json` (the
  diagnostic references — random values 7.3008 / 6.7800 are the
  gate's reference at seq-64);
  `checkpoints/cpu-screen-179-{a,b}-seq200-g64-final.pt`;
  `prototypes/torch_lab/eval_179_seq_vs_random.py` (N arg);
  the 179 carry plumbing, get/set interface, derangement, bucket
  instrument, and leak-check carry path (verified Dec 6 ~20:42 EST).
- SUPERSEDED / DOES NOT APPLY: `results/cpu-screen-179-{ctrl,a,b,c,d}-smoke30.json`
  (code) and `results/cpu-screen-179-wt-{ctrl,a,b,c}-smoke30.json`
  (WikiText) hold the 8-stretch values — code (a) 18.8605, (b)
  20.3158, (c) 20.3414, (d) 20.9879; WikiText (a) 13.9421, (b)
  13.2136, (c) 13.1508. Never asserted by run-181-screen.sh.
  `run-179-screen.sh` (superseded 8-stretch anchors, BLOCKED —
  must not be launched). The respread probe
  (`probe_179_grad.py` as currently on disk) is the respread build,
  not the pool build.
- STALE / DOES NOT EXIST: no `verify-181` files yet — verification
  is the probe + leak gates + smokes + diagnostic gate listed above.
  No screen leg files exist yet (`cpu-screen-181-*-seq64/seq256`
  legs) — the screen was NOT launched. The seq-256 random-trained
  200-step references do not exist yet — the impl measures them.

## NOT included (with reasons)

- Re-spread revival (K=25, K=10, or any other K) — FAILED its own
  diagnostic at both measured K values (+0.177/+0.186 and
  +0.161/+0.175 nats, bar ≤ +0.10), and the gap barely moves with K,
  so no K is the fix. The pool supersedes it as the batching, and
  the two designs test different things (25-window capped chains vs
  100-window uninterrupted chains) and must not be merged.
- Re-baselined sequential anchors (compare (c)-seq vs (b)-seq
  against bars recomputed from a sequentially-trained (a) WITHOUT
  a tripwire on the training effect) — the deviation-(g) objection
  stands for a fully re-baselined design: bars computed from a
  degraded control are easier to pass, so a PASS would be inflated.
  181 keeps the tripwire (random-eval, ≤ +0.10 nats) AND reads the
  bars within-regime — the combination, not the re-baseline alone.
  The residual inflation (≈ +0.26 ppl on the bar) is stated in the
  spec and checked downstream by the standard-regime GPU proof.
- Eval-only carry (train random, eval with carry) — the follow-up
  if the 181 screen ties: a tie cannot separate "needs training to
  use it" from "pre-window context doesn't help" — a weaker test of
  the claim. Recorded as the follow-up, not a competitor in the
  same screen (deviation (g) precedent).
- Learned-init / BOS priming (a learned initial state instead of
  zero) — a warm-state-only claim, capped by §5 at ~0.14 ppl on
  WikiText. The (d) arm of this screen decides whether warm state
  alone helps; a learned init is the follow-up if (d) fires, not a
  competitor in the same screen. (d) has not fired.
- Carrying only the encoder1 state, or only the decoder state — a
  placement split, and the wrong one to spend the screen on: the
  mechanism is "the state persists", and splitting it confounds
  the carry claim with a placement claim (150's placement lesson:
  test one change per screen). Follow-up if (c) fires.
- Carrying a compressed summary instead of the raw state — the
  follow-up if the raw state does not survive the boundary in
  usable form. No evidence yet that it doesn't (never tested) —
  premature.
- Longer windows / more steps as the lever — 173 closed the length
  direction (gaps shrink); this candidate changes what the state
  carries per step, not how many steps it gets.
- Dynamic evaluation / test-time gradient steps — a protocol
  question (DESIGN-174), not a screenable architecture candidate;
  no weight updates at eval here.
- Chunk-boundary-aligned windows / data-ordering curriculum —
  data curation, not an architecture candidate (178 NOT-included
  precedent). The streams consume the corpus in order as given;
  reordering the corpus is out of scope.
- State carry-over on the comp101 trunk — comp101's attention has
  no recurrent state to carry; the mechanism is H-Net-state-specific
  by construction. (The (a) control is matched H-Net and stays
  reset-state, as measured in 175.)
- Eval re-spread (re-spreading the eval to 2-window blocks) — fixes
  the eval offset but makes 50% of eval windows cold, diluting the
  measured (c)-(b) gap by ~half; the honest sizing (~0.11 ppl max)
  would land in the INCONCLUSIVE band by construction
  (deviation-(g) reasoning, unchanged).
- Surprise-only writes (SOM) — the write-gating idea is measured,
  not open: 148's surprise-gated chunk writes were alive and still
  bought nothing (post-boundary +0.10–0.12 nats, overall val moves
  0.001). Gating when the state updates is a different claim from
  how long the state lives, but the run has already shown a surprise
  gate does not move val at this scale (179 NOT-included precedent).
- Selective SSM as H-Net's global-stage replacement (141 salvage)
  and the vector-state mLSTM mixer as global-stage mixer (143
  salvage) — closed: mixer in any position (task closed list); the
  mixer axis is closed in every position (131/141/143/167). Bigram-
  conditioned H-Net router (140 salvage): no run diagnostic sizes a
  router bottleneck, and 126 shows 95.26% of chunk boundaries
  already match a bigram baseline. Focal loss as a fine-tuning phase
  (136 salvage): a loss-weighting variant; 176's lesson rules out
  new weightings of the same loss as the next design. GPU proof of
  169(c)/163(c): not a design candidate (180 precedent).
- Any second candidate in this batch — deliberately single. The
  options for a second slot were all follow-ups that need 181's
  verdict first (eval-only carry needs a tie; learned init needs
  (d) to fire; subset/summary carry need (c) to fire or to fail in
  a specific way) or axes the 180 batch already rejected with
  reasons unchanged (mixer swaps, bigram router, focal fine-tune).
  A filler second candidate would violate the Dec 3 principle: one
  well thought out experiment beats a million random tests.
