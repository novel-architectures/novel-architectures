# Candidate 177 — scope-exit state decay (code-domain-first)

> Design batch 177, Dec 6, 2026. Local only, no AWS touched, no screen
> launched. Single-candidate batch, deliberately (169/170/171/172/175/176
> precedent): one well thought out experiment (Thomas, Dec 3).
>
> This is a CODE-domain-first design: designed on code, screened on code,
> with a WikiText check as the secondary. The WikiText screen-scale search
> is converged (DESIGN-174-scrutiny.md, DEEP-FORMULATIONS.md §5) — no
> WikiText hypothesis survives — so the new mechanism is built for the
> domain where the run has an open wall, not for the domain where the wall
> is decomposed into pieces smaller than 0.13.

## Name

Scope-exit state decay: flush the dead scope, keep the live one.

## Core mechanism (in plain words)

Python code is nested — blocks open and close. When a block closes (a
dedent, a closing bracket), the names that only lived inside that block
are dead: a loop variable, a function-local name, a comprehension
temporary. The model's recurrent state still carries them, and they
pollute predictions after the close — the state is answering the next
position with bindings from a scope that no longer exists.

This candidate watches the code's own structure as it reads: it tracks
bracket depth (`()`, `[]`, `{}`) and indentation depth from the
characters themselves, and when the depth drops — a scope exits — it
decays the fine encoder's recurrent state extra-hard at exactly that
position. A targeted forgetting event, placed by the input's structure,
not by a learned gate and not spread uniformly. Outer-scope bindings
survive because the decay is a halving, not a reset: module-level names
used inside a function are still live after the function closes, so the
state must attenuate, not erase.

## Why it could beat the best config

- **The code wall is the run's largest unclosed wall, and it sits at
  seq-64.** On code (175, two-seed means): (d) 169(c) 4.3220 at seq-64
  vs the code bar 3.9976 — a 0.3244 wall, nearly twice WikiText's 0.169
  (169(c) 5.9423 vs bar 5.7737). At seq-256 on code the wall is already
  closed: (d) 4.9041 passes the code bar 5.0822 by 0.1781. So the code
  question is a SHORT-context question — exactly the scale where scope
  exits are dense: a 64-char window holds several statement ends and
  typically one or more scope exits. The mechanism fires where the wall
  is.
- **The piece it attacks is unmeasured on code.** DEEP-FORMULATIONS §5
  decomposes the WikiText wall into cold-start (realistic 0.02–0.04)
  and late-position pollution (realistic 0.05–0.09 after bounds) and
  concludes no WikiText piece larger than ~0.13 is left unmeasured. No
  such decomposition exists for code — there is no code bucket profile
  in the run at all. Scope-exit pollution is the one code-specific
  piece with a measurable trigger and a clean control, so this screen
  both tests the mechanism AND produces the first code-side
  decomposition (the scope-exit bucket, §"Verdict rule").
- **The trigger is frequent enough to matter and selective enough to
  test.** Scope exits (dedent / bracket-close) occur every few dozen
  characters in stdlib code — several per seq-64 window — so the decay
  fires often enough to move the number if pollution is real, and it
  fires only at exits, so the random-position control arm (d) can
  separate "the trigger matters" from "extra forgetting anywhere helps".
- **The base is the best code config measured.** (b) is 169(c) on code
  (4.3220 / 4.9041), which beats comp101 on code by 0.3616 / 0.4281
  (175). The mechanism is added to the config that already wins on
  code, not to a weak base where any change looks good.

## Why this is NOT a re-proposal of 139 (learned state reset, closed)

139 is the closest closed axis and the distinction is the whole design,
so it is stated exactly:

- 139's gate was **learned**: a sigmoid gate on the TTT state, trained
  end-to-end. It learned a flat ~25% flush — boundary rate ≈
  mid-sentence rate at every leg (seq-64 seed0: 0.2774 vs 0.2778) — not
  a boundary detector. The kill reason was selectivity the gate never
  showed: "the mechanism engaged and still bought nothing" because the
  flush was unselective.
- 177's trigger is **deterministic and computed from the input**: depth
  drops are read off the characters (bracket count, indentation), not
  learned. It cannot learn a flat flush — it fires only at scope exits,
  by construction. The selectivity 139 lacked is a property of the
  trigger, not something training has to discover.
- 139 was on **WikiText, which has no scope structure**: there are no
  dedents and no bracket-defined scopes in prose, so a scope-triggered
  mechanism could not even have been stated there. 177 is
  code-domain-first precisely because the structure it keys on exists
  only in code.
- 139 had **no mechanism control**: nothing separated "flushing helps"
  from "flushing at boundaries helps". 177 carries arm (d) — the same
  decay, same magnitude, same expected firing rate, at random positions.
  If (d) matches (c), the scope claim dies even if (c) beats (b): the
  gain is uniform forgetting, a bounds variant, and bounds are closed
  (156/158/162). The (d) arm is what makes this a test of the trigger
  rather than a re-test of flushing.
- The decay is a **halving (κ = 0.5), not a reset**: 139 flushed the
  state; 177 attenuates it. The difference is load-bearing on code
  because outer-scope bindings must survive a scope exit (a module-level
  name used inside a function is still live after the function closes),
  so a full reset would destroy live information along with the dead.

## What it would fail at

- The state already overwrites fast enough (139's reading, transferred
  to code): decay at scope exits changes nothing the number can see →
  (c) ties (b), KILLED. The screen decides this, not the spec.
- Extra forgetting anywhere helps, scope or not: (d) matches (c) →
  the gain is uniform forgetting, a bounds variant → the scope claim is
  KILLED (the forgetting-on-code observation is recorded, see "Verdict
  rule").
- The decay is too strong: (c) loses to (b), over-forgetting destroys
  live outer-scope information → KILLED.
- The trigger misfires (brackets inside strings, indent noise): the
  decay fires at non-exits and the post-exit bucket does not separate
  from the rest → the signature fails; see the string/comment handling
  requirement below, which exists to prevent exactly this.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-64 on code.
- (c) ≈ (d) within 0.05 at seq-64 on code (no trigger effect — the
  decay helps wherever it fires, so the scope story is wrong).
- (c) gains at seq-64 but loses ≥ 0.05 at seq-256 (a trade, the 167
  reversal shape — the decay helps short context by hurting long).
- The post-exit bucket does not improve while (c) ties (b): the
  pollution story has no location.

## Falsifiable prediction

Gaps vs the (b) replication anchor, 169(c) on code (4.3220 seq-64 /
4.9041 seq-256):

- (c) beats (b) by **≥ 0.10 at seq-64** (4.3220 → ≈ 4.22) with
  **≤ 0.05 give-back at seq-256**, AND (d) ties (b) within 0.05 at
  seq-64 (the trigger, not the forgetting, is the mechanism), AND the
  scope-exit bucket moves: post-exit positions (within 16 chars after a
  scope exit) improve by **≥ 0.05 nats** vs (b) while non-exit positions
  move ≤ 0.02 nats.
- (d) ties (b) at both screens (within 0.05) — random-position decay at
  the same rate buys nothing, as the bounds line predicts.

## Trigger and decay definition (hard requirements)

- **Scope depth, causal, from the characters.** Two depths, both
  functions of chars ≤ t only (never peeking ahead — the leak gate
  re-runs on this; see below):
  - Bracket depth: running count of `(` `[` `{` minus `)` `]` `}`.
  - Indent depth: leading-whitespace width of the current line,
    tracked across lines; blank lines and comment-only lines do not
    change it.
- **Exit event.** Fires at position t when either depth drops:
  bracket depth at t is below bracket depth at t−1, or the first
  non-space character of a line has indent depth below the previous
  code line's indent depth. One event per drop (a multi-char dedent is
  one event, firing at its first non-space character).
- **Decay.** At an exit event, the encoder1 HGRN2 state is multiplied
  by (1 − κ) with κ = 0.5 — a halving, applied once per event, in both
  training and eval identically (it is part of the forward, not a
  training-only intervention). No learned parameters are added:
  (c)/(d) add 0 params over (b).
- **String/comment handling (mandatory).** Brackets inside string
  literals and `#` comments must not move the bracket depth: track
  single/double-quoted strings (with backslash escapes) and line
  comments, causally, left-to-right. Triple-quoted strings are a known
  limitation — do not implement them; log the limitation and the
  estimated misfire rate if measurable. A trigger that fires on
  brackets inside strings is a confound, not a mechanism.
- **Random-position control (arm (d)).** Same κ, same decay, firing at
  uniformly random positions with the same expected count per leg as
  (c)'s exit count (matched rate, seeded per leg, logged). If (c) and
  (d) fire at different rates the control is void — the impl agent must
  assert the rates match within ±10% per leg.
- **Where it applies.** Encoder1 HGRN2 state only (pass 1 — the raw-char
  state, where scope structure lives; 168: pass 1 is where the state
  must be long). NOT the pass-2 vector state, NOT the decoder — a
  single mechanism in a single place. Extensions are follow-ups, not
  part of this screen.

## Arms (protocol v2, tokens-matched, code corpus primary)

- (a) Matched H-Net on code — control, replication anchor: seq-64
  4.4976 (4.4920 / 4.5031), seq-256 5.5822 (5.5999 / 5.5645) (175).
  Sets the code bars.
- (b) 169(c) on code — replication anchor: seq-64 4.3220 (4.3328 /
  4.3111), seq-256 4.9041 (4.8727 / 4.9355) (175). Best code config
  measured; the base.
- (c) (b) + scope-exit decay, κ = 0.5 — primary.
- (d) (b) + random-position decay, κ = 0.5, matched rate — mechanism
  control.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly, `--lm-data code`
on every primary leg (175 precedent). 21 primary result files (5 smokes
+ 16 legs), filenames `cpu-screen-177-*`. Params: (c)/(d) add 0 over
(b) (1,183,952); (d)−(c) param delta 0 by construction.

**Secondary WikiText check (verdict-neutral, same screen).** Arms (b)
and (c) on WikiText, 8 legs (2 arms × 2 seqs × 2 seeds) + 2 smokes,
filenames `cpu-screen-177-wt-*`. Same flags, same trigger code —
bracket depth works on any text, indent depth simply rarely fires on
prose. Anchors: (b) 169(c) 5.9423 / 6.3479; control (a) is NOT re-run
on WikiText (reproduced exactly by every screen since 167: 6.2737 /
6.9980). Honest expectation: tie — the mechanism has nothing to bite
on in prose, and the check exists to confirm it does not hurt or
transfer, not to pass anything. The WikiText legs are reported, never
verdict-bearing; a WikiText regression does not change a code verdict
and a WikiText gain does not create one.

## Bars

- Code seq-64 bar = re-measured (a) code seq-64 mean − 0.5 (expected
  ≈ 3.9976, 175 precedent — code bars are computed per screen from the
  re-measured (a); WikiText bars do NOT apply on code).
- Code seq-256 bar = re-measured (a) code seq-256 mean − 0.5 (expected
  ≈ 5.0822).
- WikiText secondary bars (reference only, not verdict-bearing):
  5.7737 / 6.46.

## Verdict rule (code screen only)

- **PASS** if (c) passes BOTH code bars AND beats (b) by ≥ 0.10 at
  seq-64 AND (d) ties (b) within 0.05 at seq-64. Near-unreachable by
  construction (needs 0.3244 at seq-64) — the rule form is standard,
  the expectation is not a pass. A PASS proposes a GPU proof on code.
- **LOCATED FINDING** if (c) beats (b) by ≥ 0.10 at seq-64 with ≤ 0.05
  give-back at seq-256 AND (d) ties (b) within 0.05 at seq-64. The
  bucket signature is reported with the finding: if post-exit CE
  improves ≥ 0.05 nats vs (b) with non-exit ≤ 0.02, the finding is
  "located at scope exits"; if the bucket does not separate, the
  finding is "the trigger matters, localization unresolved" — still a
  located finding about the trigger (the (d) control is the decisive
  discriminator), with the bucket non-movement recorded.
- **KILLED** if (c) ties or loses to (b) at seq-64 (< 0.05), or (c)
  ≈ (d) within 0.05 at seq-64 while (c) beats (b) (uniform forgetting
  explains it — scope claim dead; record the forgetting-on-code
  observation for the design record), or (c) gains ≥ 0.10 at seq-64
  but loses ≥ 0.05 at seq-256 (trade — the 167 reversal shape).
- **INCONCLUSIVE** if (c) beats (b) by 0.05–0.10 at seq-64. No third
  seed owed (156/158 precedent).
- **No PASS branch can fire on the WikiText secondary.** Honest
  expectation (stated before the screen): most likely INCONCLUSIVE /
  small — realistic lever 0.05–0.15, and the screen's product is the
  decision whether scope-exit pollution is a real lever on code plus
  the first code-side bucket decomposition. A screen that returns
  "(c) ties (b) and the bucket does not move" is a decided question,
  not a wasted test (176 precedent).

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-177-screen.sh`; seq-64
  legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags; leaky
  controls must FAIL (gate not blind). The trigger computation is
  causal by construction — the gate is the proof, not the argument:
  run it with the decay on, and with a deliberately leaky trigger
  (depth computed from the full sequence, peeking ahead) as the
  failing control if the gate cannot otherwise be shown non-blind on
  this path. Grad probe PASS.
- **Scope-exit bucket reporting (mandatory, 172 instrument pattern):**
  every primary leg's result JSON must carry `val_scope_exit_ce`
  (mean CE on positions within 16 chars after a scope exit) and
  `val_scope_other_ce` (all other positions), computed on the same eval
  batches as the screen val, and the summary block must print, per arm
  and per screen, the (c)-vs-(b) and (d)-vs-(b) movements on both
  splits. The instrument check (position-weighted mean of the two
  splits vs val CE within ±0.05 per leg) runs in the summary block,
  172 precedent. The WikiText secondary legs carry the same fields
  (exits will be rare there — report the counts, do not assert on
  them).
- Smoke30s: code control smoke 15.0259 exact (175 — no 14.2867 on
  code), (a) 14.4027 exact, (b) reproduces 169(c)-on-code 14.4691
  (local, 175 impl) — (c)/(d) smokes recorded, not asserted (new state
  dynamics change smoke val by construction; record the values).
  WikiText secondary smokes: (b) reproduces 169(c) 12.9853 (local).
  Step-cost bound 3.0× vs the (a) control on each corpus (the decay is
  O(L) char ops, so the cost should stay ~169(c)'s ~2.3–2.6×; if it
  does not, the impl is wrong).
- Replication anchors: code (a) reproduces 4.4976 / 5.5822 within
  ±0.10; code (b) reproduces 169(c)-on-code 4.3220 / 4.9041 within
  ±0.10; WikiText (b) reproduces 5.9423 / 6.3479 within ±0.10. If any
  fails, the screen stops. (Note the ±0.0001 rounding: LESSONS.md
  records (b)-on-code seq-256 as 5.3323 and (c)-on-code as 4.9915;
  STATE.md's 5.3322 / 4.9914 are the values used here — the difference
  is rounding of the two-seed mean, not a measurement dispute.)

## Implementation (Q-impl-177, local only)

- Add the scope-exit decay to the H-Net fine encoder
  (`prototypes/torch_lab/hnet.py`, new flags, e.g.
  `--hnet-scope-decay <kappa>` and `--hnet-scope-decay-random` for the
  control): causal depth tracking (bracket + indent, string/comment
  handling per the hard requirements), exit-event detection, state
  multiply by (1 − κ) at events, applied to the encoder1 HGRN2 state
  only. Default off = current behaviour, bit-identical (code control
  smoke 15.0259 / WikiText control smoke 14.2867 must reproduce
  exactly with the flags off).
- Grad probe `probe_177_grad.py` modeled on `probe_169_grad.py`:
  (b) reproduces 169(c) numbers exactly on both corpora; PLUS the
  decay assertions — exit events fire at a plausible rate on code
  (> 0 per leg, rate logged with the bracket/indent split), the
  encoder1 state norm dips at exit positions vs matched non-exit
  positions, (d) fires at the same rate (±10%) at random positions,
  and the (b) probe with flags off is bit-identical to flags-on with
  κ = 0. If the probe cannot show the decay firing selectively at
  exits, STOP and report back before any screen (167 precedent).
- Leak-gate verification with leaky controls that must fail, re-run for
  every arm with its actual flags (touched trainer + new state
  dynamics; 156/158 precedent). Include the peeking-trigger leaky
  control described above if needed to show the gate is non-blind on
  this path.
- `run-177-screen.sh` modeled on `run-175-screen.sh` (21 primary
  files) PLUS the 10-file WikiText secondary leg set (same script,
  `--lm-data` per leg set; WikiText legs use the default corpus).
  Scope-exit bucket reporting in the summary block, 172 instrument
  pattern. The launch spec's `sync_files` must include
  `screen-protocol.sh`, `train_hnet_charlm.py` (if touched),
  `hnet.py` (changed file), and `probe_177_grad.py`.
- Record parameter counts for all four arms ((c)/(d) add 0 over (b)),
  exit-event rates per leg (code + WikiText), plus spec deviations
  (a)–(h) as needed. Local verification only, no AWS touched.

## NOT included (with reasons)

- H-Net2 (two-stage H-Net) on code — predicted tie. The 174 scrutiny
  rejected it on WikiText (stage2 read share 0.02–0.05, 135; the top
  stage carries nothing the head can use) and nothing in the 175 code
  numbers changes that: at seq-256 a code window is ~5–8 lines, a
  function barely exists in-window, so the second stage has no
  function-level structure to compress. A predicted tie is not a
  candidate.
- Identifier-hash chunk attention (chunk reps carry an identifier-hash
  embedding so global attention can align repeated identifiers) —
  retrieval-adjacent, and the repetition axis is closed four times over
  (kNN-LM, chunk retrieval, wtable-distilled 128, copy channel 133),
  with 133's key-collapse failure (copy accuracy below unigram on rare
  tokens) in the mechanism, not the base. Its premise — that identifier
  repeats dominate code val — is unmeasured, and it has no clean
  control as sharp as 177's random-position arm. Rejected, not queued.
- Deterministic line/token-boundary chunker (chunk at newlines or word
  boundaries instead of the learned router) — chunking axis closed
  (126 learned chunker ≈ bigram baseline; 130 multi-scale loses; 151
  router at its ceiling — chunking moves, val goes the wrong way). A
  fixed chunker is a chunking variant with the same predicted null.
- Indent-depth-conditioned forget floor (forget floor varies with
  current nesting depth) — a bounds variant; bounds closed in every
  form (156 placement, 158 distribution, 162 width: "bounds help by
  ~0.08–0.10 at a ~0.5 rank cost in any form"). Event-triggered decay
  is not a floor — do not merge the two.
- Sparse-update identifier state (a second state updating only at
  identifier positions) — a second timescale; 132 closed it (the gate
  shuts, the model refuses the slow state). A deterministic update gate
  does not escape the 132 reading: the trunk ignores the slow channel.
- Decoder-depth-on-code ablation (does the decloop or the mixed pass
  carry the code win?) — not a new mechanism; the stack already
  contains both, and the question is an ablation study for a follow-up
  diagnostic, not a candidate.
- Comp101-vs-H-Net ordering diagnostic (172 bucket instrument on code
  for (a) vs (b), locating where comp101 wins at seq-256) — a
  diagnostic, not a candidate; a protocol item, not queued here. The
  177 screen's scope-exit bucket is the code decomposition this batch
  owes.
- A κ sweep, a full-reset (κ = 1.0) arm, or a decay-on-decoder variant
  — κ = 0.5 only, single mechanism, single place. A sweep would
  confound the trigger test; a full reset destroys live outer-scope
  information by construction; decoder application is a follow-up if
  the encoder placement fires.
- Longer training / more steps as the lever — 173 closed the length
  direction (gaps shrink); this candidate changes what the state
  carries per step, not how many steps it gets.

## Status

- Queued code-domain-first. Dispatch after the driver works the queue
  top-down (the instance is busy until then; the driver dispatches
  impl/screen separately, 170 precedent).
- Cost if run: ~$1.90–2.50, ~2.5–3.0h, 31 files (21 code + 10
  WikiText secondary). Budget check at dispatch: spent ~$55.64,
  projected total ~$57.54–58.14 — well under the $200 cap.
