# Candidate 179 — cross-window state carry-over (code-domain-first)

> Design batch 179, Dec 6, 2026. Local only, no AWS touched, no screen
> launched. Single-candidate batch, deliberately (169/170/171/172/175/
> 176/177/178 precedent): one well thought out experiment (Thomas, Dec 3).
>
> This is a CODE-domain-first design: designed on code, screened on code,
> with a WikiText check as the secondary. The WikiText screen-scale search
> is converged (DESIGN-174-scrutiny.md, DEEP-FORMULATIONS.md §5) — no
> WikiText hypothesis survives — so the new mechanism is built for the
> domain where the run has an open wall, not for the domain where the wall
> is decomposed into pieces smaller than 0.13.
>
> Lead from the 178 close: content-partitioned state was KILLED — (c)
> loses to (b) at both code screens and ties the random-switch control
> (d) within 0.05 at seq-64, and the post-switch-code bucket signature
> improved only 0.0097/0.0068 nats (needed ≥ 0.05). 177 (scope-exit
> decay) and 178 (content partition) both die against their random
> controls: the interventions themselves are inert, not mis-targeted.
> Content mixture is closed. This candidate touches the one piece of
> state lifecycle no candidate has ever touched: the reset boundary
> between windows.

## Name

Cross-window state carry-over: the model remembers the previous window.

## Core mechanism (in plain words)

Every screen in this run trains and evaluates on isolated windows — a
64-char window starts with a zero recurrent state, predicts, and throws
the state away. The next window starts cold again. On code that means
every window starts mid-function with no enclosing scope: which function
it is inside, which names are defined, what the last few lines did —
all of it is before the window, and the state can never hold any of it,
no matter how many steps the model trains, because the boundary erases
it by construction.

This candidate stops erasing it. Training and eval both run on 8
parallel document streams; each stream consumes consecutive windows of
the same text in order, and the recurrent state carries across the
window boundary within a stream — the final state of window k is the
initial state of window k+1. The state is reset only at the start of a
leg and when a stream wraps to the start of the corpus (or hits a file
boundary, if the loader tracks one). Nothing else changes: same mixer,
same state structure, same loss, same tokens per leg, same steps. The
only difference between arms is what the state holds at the start of a
window — nothing, the true previous window, or a wrong previous window.

The point is persistence, not forgetting. 177 attenuated the state and
the decay proved inert; 178 froze a second state and the partition
proved inert. 179 never attenuates or partitions anything: it lets the
one state live longer than one window.

## Why it could beat the best config

- **The code wall is the run's largest unclosed wall, and it sits at
  seq-64.** On code (175, two-seed means): (b) 169(c) 4.3220 at seq-64
  vs the code bar 3.9976 — a 0.3244 wall, nearly twice WikiText's 0.169
  (169(c) 5.9423 vs bar 5.7737). At seq-256 on code the wall is already
  closed: (b) 4.9041 passes the code bar 5.0822 by 0.1781. So the code
  question is a SHORT-context question — exactly the scale where a
  64-char window holds ~2–4 lines of Python and the enclosing scope
  is always outside it. The mechanism fires where the wall is.
- **The cold start is real and measured — on WikiText. On code its
  size is unmeasured, and there is a reason to think it is bigger.**
  The 172 bucket diagnostic (WikiText, seq-64, two-seed means) shows
  bucket 1 (positions 0–15) is the worst bucket for every arm:
  control (a) [1.9286, 1.7704, 1.8322, 1.8142], mean 1.8364 — bucket 1
  carries +0.092–0.109 nats of excess over a quarter of positions.
  DEEP-FORMULATIONS §5 caps eliminating that at ~0.14 ppl on
  WikiText. But a WikiText window's missing context is recoverable
  in ~16 chars (the bucket profile improves steeply to position 16
  and then flattens) — a code window's missing context is NOT
  recoverable in-window at all: the enclosing function and its
  defined names sit hundreds of chars back, and no position inside
  the window can reconstruct them. The §5 cap is a WikiText cap.
  This screen measures the code position-bucket profile for the
  first time (the 172 instrument, on code), so the cold-start piece
  on code gets sized by measurement, not assumed.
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
- **The claim is L∞-shaped, not a speed claim (DEEP-FORMULATIONS
  §6).** A reset-state model structurally cannot hold pre-window
  information at eval, at any step count — the boundary erases it.
  Carry-over removes a structural erasure, giving the model a
  capability the control lacks (simultaneous access to the current
  window and the preceding windows' state). §4's gap-decay objection
  (173: gaps shrink with more training, −0.1204/−0.1611/−0.0881 at
  seq-64 on doubling) does not apply: carry-over adds zero tokens
  per leg (409,600 chars, protocol v2 exactly) — it changes what
  the state can hold per token, not how many tokens the model gets.
- **The base is the best code config measured.** (b) is 169(c) on
  code (4.3220 / 4.9041), which beats comp101 on code by 0.3616 /
  0.4281 (175). The mechanism is added to the config that already
  wins on code, not to a weak base where any change looks good.
- **Honest sizing (stated before the screen).** If the code
  bucket-1 excess matches WikiText's ~0.10 nats over a quarter of
  positions, the max is ≈ 4.32 × (1 − exp(−0.10/4)) ≈ 0.11 ppl. If
  the unrecoverable-scope component is real, it could reach ~0.2.
  Realistic lever 0.05–0.15 — the same honest band as 177/178. This
  candidate does NOT claim to close the 0.3244 code wall; it claims
  to test whether the window boundary is a real piece of it. A
  screen that returns "(c) ties (b) and bucket 1 does not move" is
  a decided question, not a wasted test (176 precedent) — it would
  close the last state-lifecycle axis and leave the code wall with
  no unmeasured piece at all.

## Why this is NOT a re-proposal of 132 / 139 / 148 / 176 / 173 / 177

Six closed axes are adjacent and the distinctions are the whole
design, so each is stated exactly:

- **Not 148 (chunkwise TTT, closed).** 148 updated fast WEIGHTS at
  test time (a SwiGLU fast-weight memory with a Muon step per chunk
  boundary). 179 updates no weights anywhere — train or eval. The
  carried object is the recurrent ACTIVATION state, which the mixer
  already carries across positions within a window; 179 extends the
  same state's life across the window boundary. No test-time
  training, no fast weights, no chunking.
- **Not 139 (learned state reset, closed) and not 177 (scope-exit
  decay, closed).** 139's gate learned a flat ~25% flush; 177's
  deterministic decay halved the state at scope exits and proved
  inert — forgetting anywhere costs the same as forgetting at exits.
  179 NEVER forgets: no flush, no decay, no attenuation at any
  position. It is the opposite operation — persistence across a
  boundary instead of erasure at one. If 177's lesson ("the state
  already overwrites fast enough") transfers, (c) ties (b) and the
  screen decides that; but the transfer is not assumed, because
  overwriting within a window and erasing between windows are
  different claims: 177 says erasing does not help, 179 asks
  whether keeping does.
- **Not 132 (two-level fast-weight memory, closed).** 132's slow
  state was a second TIMESCALE consolidated every 8 tokens behind a
  learned gate the model shut (|gate| < 0.011). 179 has one state,
  one timescale, no consolidation, no learned gate to shut. The
  carry is deterministic and computed from the input order; there
  is nothing for the optimizer to close. The failure mode 132 died
  by cannot occur here by construction.
- **Not 176 (position-weighted loss, closed) and not 136 (focal,
  closed).** The loss is untouched — same CE, same per-position
  weights (uniform), training and eval. This candidate changes what
  the state carries, not what the loss counts. 176: "the next design
  must find a new mechanism, not a new weighting of the same loss."
- **Not 173 (length, closed).** 173 doubled the tokens per leg and
  the gaps shrank. 179 keeps the tokens per leg exactly at 409,600
  (protocol v2) — the window count, the step count, and the chars
  per leg are all unchanged. The only thing that changes is the
  state at the start of each window.
- **Not dynamic evaluation (a protocol question, DESIGN-174).**
  Dynamic evaluation takes gradient steps on the eval prefix before
  predicting. 179 takes no gradient steps at eval — the state update
  is the model's ordinary forward, the same computation it already
  performs within a window. The screen uses the standard protocol
  (same tokens, same steps, same bars); the one deliberate deviation
  is window ORDER (sequential vs random), applied identically to all
  arms with a fairness tripwire (see "Sequential batching").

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
- Sequential batching itself moves the numbers: (b)-sequential does
  not reproduce (b)-random within ±0.10 → the screen stops, no
  verdict (see "Sequential batching"). A batching effect is a
  protocol finding, not a mechanism verdict.
- The state does not survive the boundary in usable form (the
  carried state is dominated by the most recent chars, which the
  new window re-derives in a few positions anyway) → bucket 1
  moves < 0.05 nats and (c) ties (b); the follow-up would be
  carrying a compressed summary instead of the raw state, not a
  re-test of the raw carry.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-64 on code.
- (c) ≈ (d) within 0.05 at seq-64 on code (no content effect — the
  carry helps wherever it comes from, so the preceding-window story
  is wrong).
- (c) gains at seq-64 but loses ≥ 0.05 at seq-256 (a trade, the 167
  reversal shape — the carry helps short context by hurting long).
- Bucket 1 does not improve while (c) ties (b): the cold-start
  story has no location.

## Falsifiable prediction

Gaps vs the (b) replication anchor, 169(c) on code, sequential
batching (4.3220 seq-64 / 4.9041 seq-256):

- (c) beats (b) by **≥ 0.10 at seq-64** (4.3220 → ≈ 4.22) with
  **≤ 0.05 give-back at seq-256**, AND (d) ties (b) within 0.05 at
  seq-64 or loses to (b) (the content, not the warmth, is the
  mechanism), AND the position bucket moves: bucket-1 CE (positions
  0–15) improves by **≥ 0.05 nats** vs (b) while buckets 2–4 move
  ≤ 0.02 nats.
- (d) ties (b) at both screens (within 0.05) — a warm but
  wrong-content state buys nothing, as the state-pollution lines
  predict — or loses to (b), which is even stronger separation.

## Sequential batching (the one deliberate protocol deviation)

- **Current behaviour (verified in the code).** Training draws
  `lm.batch(batch, seed=1000 + step)` — a fresh random window per
  step, seeded by step. Eval draws `lm.batch(batch, seed=90000 + i,
  split=split)` — 10 fresh random batches. Every window starts
  with a zero recurrent state; the state never crosses a batch
  boundary. No candidate has ever changed this.
- **New behaviour, all arms identically.** 8 parallel streams; row
  i of every batch is the next consecutive window of stream i
  (stream i starts at a spread offset across the split, logged).
  Each stream advances by seq_len per step: 800 × 64 = 51,200 chars
  per stream per seq-64 leg, 200 × 256 = 51,200 per seq-256 leg —
  409,600 chars/leg total, protocol v2 exactly. Eval: 8 streams ×
  10 consecutive windows over the val split (80 windows, the same
  count as now), deterministic offsets seeded by the leg seed.
  The FIRST window of each stream is cold for every arm (state
  starts at zero) — 8 of 80 eval windows, so the warm-window-only
  bucket-1 diagnostic (windows 2–10) is reported alongside the
  all-window buckets.
- **State lifecycle.** (b): state reset to zero at every window
  (the current behaviour, on sequential windows). (c): the final
  recurrent state of window k becomes the initial state of window
  k+1 within a stream, in training and eval identically. (d): the
  same carry machinery, but each stream receives the final state
  of a DIFFERENT stream — a fixed derangement of the 8 streams,
  seeded per leg, logged; the probe asserts no stream receives its
  own state. Reset to zero at leg start and on corpus wrap (or at
  a file boundary, if the loader tracks one — the impl logs every
  reset event; zero wraps are expected inside a leg, since a leg
  covers 51,200 chars per stream and the splits are far larger).
- **Fairness tripwire.** (b)-sequential is the anchor, not
  (b)-random: (b) must reproduce 169(c)-on-code 4.3220 / 4.9041
  within ±0.10, and (a)-sequential must reproduce 4.4976 / 5.5822
  within ±0.10. If either fails, the screen STOPS with no verdict
  — sequential batching alone moved the numbers, and that is a
  protocol finding to investigate, not a mechanism result. The
  random-vs-sequential (b) difference is reported as a measured
  quantity in every case.

## Carry definition (hard requirements)

- **What is carried.** ALL recurrent mixer states in the 169(c)
  config: the encoder1 HGRN2 state (pass 1, the raw-char state),
  the pass-2 vector mLSTM state, and the decoder lattice mixer
  states. The mechanism is "the state persists across the window
  boundary", and the state is the model's memory — carrying a
  subset would confound "carry-over helps" with "which state
  matters". A subset carry is a follow-up if (c) fires, not part
  of this screen.
- **How it is carried.** The trainer holds one state object per
  stream; after each forward it stores the model's final recurrent
  state; before the next forward on the same stream it restores it.
  The model exposes a get/set state interface (the impl determines
  the exact plumbing from hnet.py); default off = bit-identical to
  the current behaviour (the probe asserts flags-off equality on
  identical windows). No parameters are added: (c)/(d) add 0 params
  over (b), exactly like 177/178.
- **Where it applies.** Every recurrent state, training and eval
  identically (it is part of the forward, not a training-only
  intervention). The (a) control arm is NOT carried — (a) is the
  control as measured in 175 (reset state, sequential windows).

## Arms (protocol v2, tokens-matched, code corpus primary)

- (a) Matched H-Net on code, sequential batching, reset state —
  control, replication anchor: seq-64 4.4976 (4.4920 / 4.5031),
  seq-256 5.5822 (5.5999 / 5.5645) (175, random-window eval — the
  sequential re-measurement is expected within ±0.10, see the
  tripwire). Sets the code bars.
- (b) 169(c) on code, sequential batching, reset state —
  replication anchor: seq-64 4.3220 (4.3328 / 4.3111), seq-256
  4.9041 (4.8727 / 4.9355) (175). Best code config measured; the
  base.
- (c) (b) + cross-window state carry-over — primary.
- (d) (b) + cross-window carry-over from a permuted stream
  (wrong-document state), fixed derangement per leg — mechanism
  control.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly, `--lm-data code`
on every primary leg (175 precedent). 21 primary result files (5 smokes
+ 16 legs), filenames `cpu-screen-179-*`. Params: (c)/(d) add 0 over
(b) (1,064,111 code); (d)−(c) param delta 0 by construction.

**Secondary WikiText check (verdict-neutral, same screen).** Arms (b)
and (c) on WikiText, 8 legs (2 arms × 2 seqs × 2 seeds) + 3 smokes,
filenames `cpu-screen-179-wt-*`. Same flags, same stream machinery —
on prose the streams are consecutive WikiText windows. Anchors: (b)
169(c) 5.9423 / 6.3479; control (a) is NOT re-run on WikiText
(reproduced exactly by every screen since 167: 6.2737 / 6.9980).
Honest expectation: small — DEEP-FORMULATIONS §5 caps the WikiText
cold-start piece at ~0.14 ppl, and the secondary exists to test
whether carry-over reaches that cap, not to pass anything. The
WikiText legs are reported, never verdict-bearing; a WikiText
regression does not change a code verdict and a WikiText gain does
not create one.

## Bars

- Code seq-64 bar = re-measured (a) code seq-64 mean − 0.5 (expected
  ≈ 3.9976, 175 precedent — code bars are computed per screen from
  the re-measured (a); WikiText bars do NOT apply on code).
- Code seq-256 bar = re-measured (a) code seq-256 mean − 0.5 (expected
  ≈ 5.0822).
- WikiText secondary bars (reference only, not verdict-bearing):
  5.7737 / 6.46.

## Verdict rule (code screen only)

- **PASS** if (c) passes BOTH code bars AND beats (b) by ≥ 0.10 at
  seq-64 AND (d) ties (b) within 0.05 at seq-64 or loses to (b).
  Near-unreachable by construction (needs 0.3244 at seq-64) — the
  rule form is standard, the expectation is not a pass. A PASS
  proposes a GPU proof on code.
- **LOCATED FINDING** if (c) beats (b) by ≥ 0.10 at seq-64 with ≤ 0.05
  give-back at seq-256 AND (d) ties (b) within 0.05 at seq-64 or
  loses to (b). The bucket signature is reported with the finding:
  if bucket-1 CE improves ≥ 0.05 nats vs (b) with buckets 2–4 moving
  ≤ 0.02, the finding is "located at window cold start"; if the
  bucket does not separate, the finding is "the carry helps,
  localization unresolved" — still a located finding about the
  carry (the (d) control is the decisive discriminator), with the
  bucket non-movement recorded.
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
- **No PASS branch can fire on the WikiText secondary.** Honest
  expectation (stated before the screen): most likely INCONCLUSIVE /
  small — realistic lever 0.05–0.15, and the screen's product is the
  decision whether the window boundary is a real lever on code plus
  the first code wall decomposition by position. A screen that
  returns "(c) ties (b) and bucket 1 does not move" is a decided
  question, not a wasted test (176 precedent).

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-179-screen.sh`; seq-64
  legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags;
  leaky controls must FAIL (gate not blind). The carried state
  contains only past-window chars by construction — the gate is the
  proof, not the argument: run it with carry-over on, and with a
  deliberately leaky carry (state built from the window AFTER the
  gate window — future content) as the failing control if the gate
  cannot otherwise be shown non-blind on this path. Grad probe PASS.
- **Position-bucket reporting (mandatory, 172 instrument pattern,
  on code for the first time):** every primary leg's result JSON must
  carry `val_bucket1_ce` … `val_bucket4_ce` (mean CE on positions
  0–15 / 16–31 / 32–47 / 48–63 at seq-64, quarters at seq-256),
  `val_bucket1_warm_ce` (bucket 1 over windows 2–10 of each eval
  stream only), `val_bucket_n`, `stream_offsets`, `stream_wrap_count`,
  computed on the same eval batches as the screen val, and the
  summary block must print, per arm and per screen, the (c)-vs-(b)
  and (d)-vs-(b) movements on all four buckets plus the warm-only
  bucket 1. The instrument check (position-weighted mean of the
  four buckets vs val CE within ±0.05 per leg) runs in the summary
  block, 172 precedent. The WikiText secondary legs carry the same
  fields (report the counts, do not assert on them).
- Smoke30s: code control smoke 15.0259 exact (175 — no 14.2867 on
  code), (a) 14.4027 exact, (b) reproduces 169(c)-on-code 14.4691
  (OMP=3, 175 impl) within ±0.20 — the (b) smoke runs on sequential
  windows (a 30-step smoke covers 30 consecutive windows per
  stream, state reset per window for (b)); (c)/(d) smokes recorded,
  not asserted (new state dynamics change smoke val by
  construction; record the values). WikiText secondary smokes: (b)
  reproduces 169(c) 12.9853 (local). Step-cost bound 3.0× vs the (a)
  control on each corpus (carry-over is a state save/restore, ~0
  added compute, so the cost should stay ~169(c)'s ~2.3–2.6×; if it
  does not, the impl is wrong).
- Replication anchors: code (a) reproduces 4.4976 / 5.5822 within
  ±0.10; code (b) reproduces 169(c)-on-code 4.3220 / 4.9041 within
  ±0.10; WikiText (b) reproduces 5.9423 / 6.3479 within ±0.10. If
  any fails, the screen stops (the sequential-batching tripwire
  above).

## Implementation (Q-impl-179, local only)

### What must change

- `prototypes/torch_lab/train_hnet_charlm.py`: the sequential stream
  batching + state carry-over — flags e.g.
  `--hnet-state-carryover`, `--hnet-state-carryover-random`,
  `--hnet-state-carryover-leaky`, `--hnet-seq-streams` (default 8 =
  batch); 8 streams with spread offsets (logged), consecutive
  windows, per-stream state hold/restore across steps (training)
  and across the 10 eval windows per stream (eval); reset at leg
  start and on corpus wrap / file boundary (log every reset with
  its cause; zero wraps expected inside a leg); the (d)
  derangement, seeded per leg, logged, asserted to move every
  stream's state to a different stream; the position-bucket
  instrument (172 pattern) on code legs, incl. the warm-only
  bucket-1 field; the trainer flags wired through and recorded in
  the result JSON.
- `prototypes/torch_lab/hnet.py`: the state get/set interface —
  the model's final recurrent state out and initial recurrent state
  in, covering ALL recurrent mixer states in the 169(c) config
  (encoder1 HGRN2 pass 1, pass-2 vector mLSTM, decoder lattice
  mixers). Default off = bit-identical (probe asserts flags-off
  equality on identical windows).
- `scripts/leak-check.py`: the carry-over flags accepted plus the
  future-state leaky control (state built from the window after
  the gate window) and a crafted two-window batch.
- `prototypes/torch_lab/probe_179_grad.py`: grad probe modeled on
  `probe_178_grad.py` plus the carry assertions — see below.
- `scripts/cpu-screen/run-179-screen.sh`: modeled on
  `run-178-screen.sh` (21 primary files) PLUS the 11-file WikiText
  secondary leg set (same script, `--lm-data` per leg set). 32
  result files total. The launch spec's `sync_files` must include
  `screen-protocol.sh`, `train_hnet_charlm.py` (changed file),
  `hnet.py` (changed file), `probe_179_grad.py`, and
  `scripts/leak-check.py` — AND any other file the state plumbing
  touches (177 lesson: the 177 impl edited lattice.py/hgrn2.py and
  the launch spec never synced them, so attempt 1 ran pre-177
  copies and the decay silently never applied — the same class of
  bug as 161 attempt 2 / 171-paired; the impl agent must list every
  touched file in the sync set and the driver verifies md5 on the
  instance before launch).

### Grad probe (modeled on probe_178_grad.py)

**Must end PROBE PASS.** (b)-sequential reproduces 169(c) within the
screen's anchor tolerance on both corpora: params 1,183,952
(WikiText) / 1,064,111 (code); 5-step losses 11.392 -> 6.609
(WikiText) / 10.608 -> 5.750 (code) (178 probe values — the
sequential re-measurement is expected within ±0.10 of these in val
terms; the probe asserts the loss trajectory, not the exact 5-step
numbers, if sequential batching shifts them). (c)/(d) add 0 params
over (b); flags off is bit-identical to flags on with carry-over
disabled. Carry assertions: the carried state is nonzero after
window 1 (state norm > 0, logged); (c) window-2 logits differ from
(b) window-2 logits on identical windows (max |logit diff| > 0);
the (d) permutation is a derangement (no stream receives its own
state, asserted); a second consecutive window with carry-over
differs from the same window evaluated cold; 5-step training on
code and WikiText with nonzero mixer grads and falling loss.

### Leak gates

All four arms PASS at worst diff exactly 0.000e+00 with their actual
flags; leaky controls FAIL (gate not blind), including the
future-state carry leaky control (state built from the window after
the gate window) and the vector/HGRN2 leaky controls on (c)/(d).

### Smoke30s

Code (`--lm-data code`): ctrl 15.0259 exact, (a) 14.4027 exact, (b)
reproduces 169(c)-on-code 14.4691 at OMP=3 within ±0.20; (c)/(d)
recorded, not asserted. WikiText: ctrl 14.2867 exact, (a) 13.9129
exact, (b) reproduces 169(c) 12.9853. Step costs inside the 3.0×
bound on both corpora.

### Parameter counts (d=64)

- (a) matched H-Net: 755,279 code / 875,120 WikiText.
- (b) 169(c): 1,064,111 code / 1,183,952 WikiText.
- (c) carry-over: 1,064,111 code / 1,183,952 WikiText — adds 0
  over (b).
- (d) random-stream carry: 1,064,111 code / 1,183,952 WikiText —
  adds 0 over (b); (d)−(c) param delta 0 by construction.

### Spec deviations

- (To be filled by the impl agent.)

### Stale vs current verify/probe files

- (To be filled by the impl agent — no verify-179 or leak-179 file
  exists yet; no screen leg file (`cpu-screen-179-*`) exists yet.)

## NOT included (with reasons)

- Surprise-only writes (SOM — write the recurrent state only on
  high-surprise positions) — the write-gating idea is measured, not
  open: 148's surprise-gated chunk writes were alive and still
  bought nothing (post-boundary +0.10–0.12 nats, overall val moves
  0.001). Gating when the state updates is a different claim from
  how long the state lives, but the run has already shown a
  surprise gate does not move val at this scale; re-testing it on
  the recurrent state instead of the fast weights is a change of
  position, not of mechanism (mixer-position precedent, 149).
- Learned-init / BOS priming (a learned initial state instead of
  zero) — a warm-state-only claim, capped by §5 at ~0.14 ppl on
  WikiText. The (d) arm of this screen decides whether warm state
  alone helps; a learned init is the follow-up if (d) fires, not a
  competitor in the same screen.
- Carrying only the encoder1 state, or only the decoder state — a
  placement split, and the wrong one to spend the screen on: the
  mechanism is "the state persists", and splitting it confounds
  the carry claim with a placement claim (150's placement lesson:
  test one change per screen). Follow-up if (c) fires.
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
- H-Net2 (two-stage H-Net) on code, syntactic-role-conditioned
  readout head, deterministic identifier-copy pointer,
  content-partitioned loss, scope-entry boost/reset — all rejected
  in 177/178 with reasons unchanged.
- A carry-rate sweep, a two-stream (code/text) carry variant, or a
  carry-over + content-partition combo — single mechanism, single
  place. A sweep would confound the carry test; the partition is
  closed (178); a combo of a live mechanism with a dead one is not
  a test of either.

## Status

- Queued — spec written Dec 6, 2026. Q-impl-179 / Q-screen-179 rows
  in QUEUE.md. Awaiting impl (local only), then screen (32 files,
  ~2.5–3.0h, ~$1.90–2.50 est at the 178 rate).
