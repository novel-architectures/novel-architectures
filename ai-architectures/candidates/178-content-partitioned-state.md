# Candidate 178 — content-partitioned state (code-domain-first)

> Design batch 178, Dec 6, 2026. Local only, no AWS touched, no screen
> launched. Single-candidate batch, deliberately (169/170/171/172/175/176/
> 177 precedent): one well thought out experiment (Thomas, Dec 3).
>
> This is a CODE-domain-first design: designed on code, screened on code,
> with a WikiText check as the secondary. The WikiText screen-scale search
> is converged (DESIGN-174-scrutiny.md, DEEP-FORMULATIONS.md §5) — no
> WikiText hypothesis survives — so the new mechanism is built for the
> domain where the run has an open wall, not for the domain where the wall
> is decomposed into pieces smaller than 0.13.
>
> Lead from the 177 close: scope-exit state decay was KILLED, no-separation
> — (c) loses to (b) at both code screens and ties the random-position
> decay control (d) within 0.05 at both, and the post-exit CE diagnostic
> improved only 0.0067/0.0002 nats (needed ≥ 0.05). Forgetting anywhere
> costs the same as forgetting at scope exits. This candidate tests the
> opposite move: instead of erasing part of one state, keep two histories
> pure by partitioning the state — no forgetting anywhere.

## Name

Content-partitioned state: two languages, two memories, no erasing.

## Core mechanism (in plain words)

A Python file is two languages interleaved: code, and English — comments,
docstrings, string literals. One recurrent state has to carry both. When
the model is inside a docstring, the state fills with English statistics;
when it exits back to code, that English content pollutes the code
predictions — and vice versa, code fragments pollute the English.

This candidate gives the fine encoder TWO recurrent states — a code state
and a text state — and switches between them with a deterministic content
classifier built from the 177 string/comment tracker (already built and
probe-verified). At code positions only the code state updates; at string
and comment positions only the text state updates; the inactive state is
frozen exactly — not decayed, not reset, not touched. The decoder reads
whichever state is active at the current position. Both states are full
HGRN2 states run through the SAME shared projections — the change is
partitioning the memory, not a new mixer and not new parameters: (c)/(d)
add 0 params over (b), exactly like 177.

The point is preservation, not forgetting. 177 attenuated the state at
scope exits and the decay proved inert. 178 never attenuates anything:
when the file switches language, the outgoing state's history is kept
intact for when the file switches back, instead of being overwritten by
the other language's tokens.

## Why it could beat the best config

- **The code wall is the run's largest unclosed wall, and it sits at
  seq-64.** On code (175, two-seed means): (d) 169(c) 4.3220 at seq-64
  vs the code bar 3.9976 — a 0.3244 wall, nearly twice WikiText's 0.169
  (169(c) 5.9423 vs bar 5.7737). At seq-256 on code the wall is already
  closed: (d) 4.9041 passes the code bar 5.0822 by 0.1781. So the code
  question is a SHORT-context question — exactly the scale where a
  64-char window straddles a code/text boundary several times: a window
  holds a few lines, and stdlib lines are routinely a docstring line, a
  comment, or a string literal next to code. The mechanism fires where
  the wall is.
- **The piece it attacks is unmeasured on code, and it is the one
  code-specific piece with a measurable trigger and a clean control.**
  DEEP-FORMULATIONS §5 decomposes the WikiText wall and concludes no
  WikiText piece larger than ~0.13 is left unmeasured. No such
  decomposition exists for code — 177's scope-exit bucket was the first
  code decomposition, and it showed the exits are EASY positions
  (post-exit CE 1.1746 nats vs overall ~1.46), not where the wall lives.
  Content mixture is the remaining code-specific piece: the fraction of
  code positions inside strings/comments is not measured exactly (the
  screen measures it), but it is substantial — 177's probe found 18.32%
  of quote chars sit in triple-quoted runs alone, i.e. docstrings are a
  large share of the file before single-line strings and comments are
  even counted. This screen both tests the mechanism AND produces the
  first code wall decomposition by content class (the content bucket,
  §"Verdict rule").
- **The claim is L∞-shaped, not a speed claim (DEEP-FORMULATIONS §6).**
  A single state must represent two different conditional distributions
  (code-after-code vs code-after-text) in one vector; partitioning
  removes a structural interference the control cannot route around —
  the state no longer has to encode "which language am I in" as part
  of its content, and a code prediction after a docstring no longer
  reads a state partly written by English. That is a capability the
  control structurally lacks (simultaneous purity of both histories),
  not more training speed — and §4's gap-decay objection (173) does
  not apply to a structural change in what the state can hold. The
  size is honestly small (see below); the shape is the right one.
- **The trigger is deterministic and already verified.** The
  string/comment tracker is 177's machinery, probe-verified on code
  (exit rates, string/comment handling with backslash escapes). The
  one part 177 left as a logged limitation — triple-quoted strings —
  is a HARD requirement here, not a limitation: docstrings ARE the
  main text content on code, so the tracker must open and close on
  `'''`/`"""` correctly. That requirement is stated in §"Content class
  and partition definition" and probed explicitly.
- **The base is the best code config measured.** (b) is 169(c) on code
  (4.3220 / 4.9041), which beats comp101 on code by 0.3616 / 0.4281
  (175). The mechanism is added to the config that already wins on
  code, not to a weak base where any change looks good.
- **Honest sizing (stated before the screen).** The text fraction is
  unmeasured but plausibly ~15–25% of code positions, and the
  post-switch code positions the signature reads are a subset of that
  (~10–15%). Even a 0.1–0.2 nat improvement concentrated there is
  ~0.01–0.03 nats overall, ≈ 0.04–0.13 ppl. Realistic lever 0.05–0.15
  — the same honest band as 177. This candidate does NOT claim to
  close the 0.3244 code wall; it claims to test whether content
  mixture is a real piece of it. A screen that returns "(c) ties (b)
  and the bucket does not move" is a decided question, not a wasted
  test (176 precedent).

## Why this is NOT a re-proposal of 132 / 130 / 139 / 177

Four closed axes are adjacent and the distinctions are the whole design,
so each is stated exactly:

- **Not 132 (two-level fast-weight memory, closed).** 132's slow state
  was a second TIMESCALE: a chunk-level state consolidated every 8
  tokens behind a learned gate, and the model learned to shut the gate
  (|gate| < 0.011, ablation gaps −0.005 / +0.003). 178's two states are
  the SAME timescale — both full-rate, both updated on every position
  of their own kind, no consolidation, no learned gate to shut. The
  switch is deterministic and computed from the input; there is nothing
  for the optimizer to close. The failure mode 132 died by cannot
  occur here by construction.
- **Not 130 (multi-scale fixed-patch H-Net, closed).** 130's two
  streams were two chunk SCALES read jointly, and the per-stream
  ablation gaps were < 0.05 — read mass without an ablation gap is
  decoration. 178 has one active state at a time and the inactive one
  frozen; there is no joint read to decorate, and the ablation is
  exactly arm (b) — a single state — against (c). If (c) ties (b), the
  partition buys nothing, decided by the same comparison that decides
  the verdict.
- **Not 139 (learned state reset, closed) and not 177 (scope-exit
  decay, closed).** 139's gate learned a flat ~25% flush (boundary
  rate ≈ mid-sentence rate); 177's deterministic decay halved the
  state at scope exits and proved inert — forgetting anywhere costs
  the same as forgetting at scope exits. 178 NEVER forgets: the
  inactive state is frozen exactly, the active state is never
  attenuated, and no position's history is erased. This is the
  opposite operation to both — preservation across a boundary instead
  of erasure at one. If 177's lesson ("the state already overwrites
  fast enough") transfers, (c) ties (b) and the screen decides that;
  but the transfer is not assumed, because overwriting and
  partitioning are different claims: 177 says erasing does not help,
  178 asks whether keeping does.
- **Not a mixer swap (closed in every position).** The mixer primitive
  is unchanged — HGRN2 in the fine encoder, same as (b). The change is
  how many state vectors the existing mixer maintains and which one is
  active, with shared projections. No new mixer, no new mixer
  position, no rank argument (the 167 rank watch is retired as a
  design driver — rank holds, val loses).

## What it would fail at

- The state already separates content by itself (the trunk routes
  around the mixture — the 133/134 lesson in its strongest form: the
  mechanism works as built and buys nothing) → (c) ties (b), KILLED.
  The screen decides this, not the spec.
- Extra states anywhere help, content or not: (d) matches (c) → the
  gain is two-states / switching, not content → the content claim is
  KILLED (the two-state observation is recorded, see "Verdict rule").
- The switch fires too often to matter: if the text fraction is tiny
  or switches are rare, the partition rarely engages → (c) ties (b);
  the screen measures the exact text rate and switch count, so a null
  is interpretable, not mysterious.
- The shared projections cannot serve both contents: the two states
  diverge but the shared computation smears them back together → (c)
  ties (b); the follow-up would be separate projections (see
  NOT-included), not a re-test of the partition.
- The tracker misfires (f-string braces, triple-quote edge cases):
  code inside f-string interpolations is classified text, and any
  missed triple-quote close flips a whole span — the post-switch
  bucket does not separate from the rest → the signature fails; see
  the tracker requirements below, which exist to prevent exactly this.

## What would falsify it (a test that could kill it)

- (c) ties or loses to (b) at seq-64 on code.
- (c) ≈ (d) within 0.05 at seq-64 on code (no content effect — the
  partition helps wherever it switches, so the content story is wrong).
- (c) gains at seq-64 but loses ≥ 0.05 at seq-256 (a trade, the 167
  reversal shape — the partition helps short context by hurting long).
- The post-switch-code bucket does not improve while (c) ties (b):
  the pollution story has no location.

## Falsifiable prediction

Gaps vs the (b) replication anchor, 169(c) on code (4.3220 seq-64 /
4.9041 seq-256):

- (c) beats (b) by **≥ 0.10 at seq-64** (4.3220 → ≈ 4.22) with
  **≤ 0.05 give-back at seq-256**, AND (d) ties (b) within 0.05 at
  seq-64 (the content, not the partitioning, is the mechanism), AND
  the content bucket moves: code positions within 16 chars after a
  text→code switch improve by **≥ 0.05 nats** vs (b) while other code
  positions move ≤ 0.02 nats.
- (d) ties (b) at both screens (within 0.05) — random-position
  switching at the same rate buys nothing, as the bounds/forgetting
  lines predict.

## Content class and partition definition (hard requirements)

- **Content class, causal, from the characters.** Two classes, both
  functions of chars ≤ t only (never peeking ahead — the leak gate
  re-runs on this; see below):
  - TEXT: position t is inside a string literal or a comment. String
    literals: single- and double-quoted with backslash escapes, AND
    triple-single (`'''`) and triple-double (`"""`) quoted — triple
    quotes are a HARD requirement here (177 logged them as a
    limitation; here docstrings are the main text content, so the
    tracker must open and close on them correctly). Comments: `#` to
    end of line.
  - CODE: everything else.
  - The class of position t is determined by the tracker state after
    consuming chars ≤ t (the class of the position being predicted
    from — the state used to predict t+1 is the state active at t).
  - Known limitation, logged not implemented: f-string interpolation
    braces contain code but are classified TEXT (the whole f-string
    is a string). The impl logs the estimated exposure if measurable;
    brace-tracking is scope creep, not part of this screen.
- **Partition.** Encoder1 HGRN2 state only (pass 1 — the raw-char
  state, where content mixture lives; 168: pass 1 is where the state
  must be long). NOT the pass-2 vector state, NOT the decoder — a
  single mechanism in a single place. Two state vectors (code state,
  text state) behind the SAME shared HGRN2 projections: at each
  position the active state is the one matching the content class of
  that position; only the active state updates; the inactive state is
  frozen exactly (bit-identical across the span it is inactive — the
  probe asserts this). The decoder reads the active state's output.
  No learned parameters are added: (c)/(d) add 0 params over (b).
  Applied in both training and eval identically (it is part of the
  forward, not a training-only intervention).
- **Random-switch control (arm (d)).** Same two states, same switching
  machinery, but the content class is replaced by switch events at
  uniformly random positions with the same expected count per leg as
  (c)'s content-switch count (matched rate, seeded per leg, logged;
  the class alternates at each event, starting from code). If (c) and
  (d) switch at different rates the control is void — the impl agent
  must assert the counts match within ±10% per leg. This is the 177
  (d) design transposed from decay positions to switch positions.
- **Where it applies.** Encoder1 HGRN2 state only. Extensions are
  follow-ups, not part of this screen.

## Arms (protocol v2, tokens-matched, code corpus primary)

- (a) Matched H-Net on code — control, replication anchor: seq-64
  4.4976 (4.4920 / 4.5031), seq-256 5.5822 (5.5999 / 5.5645) (175).
  Sets the code bars.
- (b) 169(c) on code — replication anchor: seq-64 4.3220 (4.3328 /
  4.3111), seq-256 4.9041 (4.8727 / 4.9355) (175). Best code config
  measured; the base.
- (c) (b) + content-partitioned encoder1 state — primary.
- (d) (b) + content-partitioned state with random switch positions,
  matched rate — mechanism control.

Steps/seeds: seq-64 legs 800 steps, seq-256 legs 200 steps, batch 8,
409,600 chars/leg, seeds 0/1 — protocol v2 exactly, `--lm-data code`
on every primary leg (175 precedent). 21 primary result files (5 smokes
+ 16 legs), filenames `cpu-screen-178-*`. Params: (c)/(d) add 0 over
(b) (1,064,111 code); (d)−(c) param delta 0 by construction.

**Secondary WikiText check (verdict-neutral, same screen).** Arms (b)
and (c) on WikiText, 8 legs (2 arms × 2 seqs × 2 seeds) + 2 smokes,
filenames `cpu-screen-178-wt-*`. Same flags, same tracker code — on
prose the tracker fires on quotation marks (dialogue quotes flip the
class to text), deterministically and causally. Anchors: (b) 169(c)
5.9423 / 6.3479; control (a) is NOT re-run on WikiText (reproduced
exactly by every screen since 167: 6.2737 / 6.9980). Honest
expectation: tie — the mechanism has nothing systematic to bite on in
prose (quotes are not a content language there), and the check exists
to confirm it does not hurt or transfer, not to pass anything. The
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
  seq-64 AND (d) ties (b) within 0.05 at seq-64. Near-unreachable by
  construction (needs 0.3244 at seq-64) — the rule form is standard,
  the expectation is not a pass. A PASS proposes a GPU proof on code.
- **LOCATED FINDING** if (c) beats (b) by ≥ 0.10 at seq-64 with ≤ 0.05
  give-back at seq-256 AND (d) ties (b) within 0.05 at seq-64. The
  bucket signature is reported with the finding: if post-switch code
  CE improves ≥ 0.05 nats vs (b) with other-code ≤ 0.02, the finding
  is "located at content switches"; if the bucket does not separate,
  the finding is "the content matters, localization unresolved" —
  still a located finding about the content (the (d) control is the
  decisive discriminator), with the bucket non-movement recorded.
- **KILLED** if (c) ties or loses to (b) at seq-64 (< 0.05), or (c)
  ≈ (d) within 0.05 at seq-64 while (c) beats (b) (random partitioning
  explains it — content claim dead; record the two-state observation
  for the design record), or (c) gains ≥ 0.10 at seq-64 but loses
  ≥ 0.05 at seq-256 (trade — the 167 reversal shape).
- **INCONCLUSIVE** if (c) beats (b) by 0.05–0.10 at seq-64. No third
  seed owed (156/158 precedent).
- **No PASS branch can fire on the WikiText secondary.** Honest
  expectation (stated before the screen): most likely INCONCLUSIVE /
  small — realistic lever 0.05–0.15, and the screen's product is the
  decision whether content mixture is a real lever on code plus the
  first code wall decomposition by content class. A screen that returns
  "(c) ties (b) and the bucket does not move" is a decided question,
  not a wasted test (176 precedent).

## Protocol-v2 requirements (mandatory)

- `scripts/cpu-screen/screen-protocol.sh` sourced +
  `screen_protocol_assert` at the top of `run-178-screen.sh`; seq-64
  legs use `$SCREEN_SEQ64_STEPS` (800), seq-256 legs
  `$SCREEN_SEQ256_STEPS` (200), `$SCREEN_BATCH` (8).
- Leak gates PASS 0.000e+00 for every arm with its actual flags; leaky
  controls must FAIL (gate not blind). The content tracker is causal
  by construction — the gate is the proof, not the argument: run it
  with the partition on, and with a deliberately leaky tracker (class
  computed from the full sequence, peeking ahead) as the failing
  control if the gate cannot otherwise be shown non-blind on this
  path. Grad probe PASS.
- **Content bucket reporting (mandatory, 172 instrument pattern):**
  every primary leg's result JSON must carry
  `val_post_switch_code_ce` (mean CE on code positions within 16 chars
  after a text→code switch), `val_other_code_ce` (all other code
  positions), `val_text_ce` (mean CE on text positions),
  `val_text_n`, `val_post_switch_code_n`, `val_other_code_n`,
  `content_text_rate`, `content_switch_count`, computed on the same
  eval batches as the screen val, and the summary block must print,
  per arm and per screen, the (c)-vs-(b) and (d)-vs-(b) movements on
  all three splits. The instrument check (position-weighted mean of
  the three splits vs val CE within ±0.05 per leg) runs in the summary
  block, 172 precedent. The WikiText secondary legs carry the same
  fields (report the counts, do not assert on them).
- Smoke30s: code control smoke 15.0259 exact (175 — no 14.2867 on
  code), (a) 14.4027 exact, (b) reproduces 169(c)-on-code 14.4691
  (OMP=3, 175 impl) — (c)/(d) smokes recorded, not asserted (new state
  dynamics change smoke val by construction; record the values).
  WikiText secondary smokes: (b) reproduces 169(c) 12.9853 (local).
  Step-cost bound 3.0× vs the (a) control on each corpus (the tracker
  is O(L) char ops and the partition is a state select, so the cost
  should stay ~169(c)'s ~2.3–2.6×; if it does not, the impl is wrong).
- Replication anchors: code (a) reproduces 4.4976 / 5.5822 within
  ±0.10; code (b) reproduces 169(c)-on-code 4.3220 / 4.9041 within
  ±0.10; WikiText (b) reproduces 5.9423 / 6.3479 within ±0.10. If any
  fails, the screen stops.

## Implementation (Q-impl-178, local only)

Planned; to be filled in by the impl agent and driver-verified before
Q-screen-178 is dispatched (170 precedent). Local verification only; no
AWS touched, no screen launched, no instance started.

### What must change

- `prototypes/torch_lab/hnet.py`: the content partition, flags
  e.g. `--hnet-content-partition`, `--hnet-content-partition-random`,
  `--hnet-content-partition-leaky`, `--hnet-content-partition-random-p`,
  `--hnet-content-partition-random-seed`. Causal content-class tracker
  (string literals incl. triple quotes, `#` comments, backslash
  escapes), encoder1 HGRN2 state split into code/text state vectors
  behind shared projections, active-state select + inactive-state
  freeze, both training and eval identically. Default off =
  bit-identical (probe asserts flags-off equality).
- `prototypes/torch_lab/train_hnet_charlm.py`: the content bucket
  instrument (172 pattern) — every leg's result JSON carries
  `val_post_switch_code_ce`, `val_other_code_ce`, `val_text_ce` and
  the count/rate fields above; the trainer flags are wired through
  (the random arm's seed is the leg seed) and recorded in the result
  JSON.
- `scripts/leak-check.py`: the content-partition flags accepted plus
  a crafted snippet with a string/comment boundary and a peeking
  (full-sequence class) leaky control.
- `prototypes/torch_lab/probe_178_grad.py`: grad probe modeled on
  `probe_177_grad.py` plus the partition assertions — see below.
- `scripts/cpu-screen/run-178-screen.sh`: modeled on
  `run-177-screen.sh` (21 primary files) PLUS the 10-file WikiText
  secondary leg set (same script, `--lm-data` per leg set). 31 result
  files total. The launch spec's `sync_files` must include
  `screen-protocol.sh`, `train_hnet_charlm.py` (changed file),
  `hnet.py` (changed file), `probe_178_grad.py`, and
  `scripts/leak-check.py` — AND `prototypes/torch_lab/lattice.py`
  and `prototypes/torch_lab/hgrn2.py` if the state plumbing touches
  them (177 lesson: the 177 impl edited both and the launch spec
  never synced them, so attempt 1 ran pre-177 copies and the decay
  silently never applied — the same class of bug as 161 attempt 2 /
  171-paired; the impl agent must list every touched file in the
  sync set and the driver verifies md5 on the instance before launch).

### Grad probe (modeled on probe_177_grad.py)

**Must end PROBE PASS.** (b) reproduces 169(c) exactly on both
corpora: params 1,183,952 (WikiText) / 1,064,111 (code); 5-step losses
11.392 -> 6.609 (WikiText) / 10.608 -> 5.750 (code). (c)/(d) add 0
params over (b); flags off is bit-identical to flags on with the
partition disabled. Partition assertions: the content switch fires at
a plausible rate on code (text rate and switch count logged per leg —
expect text ~15–25% of code positions, switches every few dozen
chars); the two state vectors diverge after the first text span
(state-norm / logit diff nonzero, and (c) vs (b) init logit diff
nonzero on a code batch containing a string/comment); the INACTIVE
state is bit-identical across a text span it sat out (frozen, not
decayed — assert exact equality, not a ratio); (d) switches at the
same rate within ±10%; triple-quote open/close detection asserted on
a crafted snippet (docstring open at `"""`, close at the matching
`"""`, class TEXT between, CODE after); decoder-loop grad diffs
nonzero; loop-off ablations differ from (b) by exactly the partition;
5-step training on code and WikiText with nonzero mixer grads and
falling loss.

### Leak gates

All four arms PASS at worst diff exactly 0.000e+00 with their actual
flags; leaky controls FAIL (gate not blind), including a peeking
content-class leaky control (class computed from the full sequence)
and the vector/HGRN2 leaky controls on (c)/(d).

### Smoke30s

Code (`--lm-data code`): ctrl 15.0259 exact, (a) 14.4027 exact, (b)
reproduces 169(c)-on-code 14.4691 at OMP=3; (c)/(d) recorded, not
asserted. WikiText: ctrl 14.2867 exact, (a) 13.9129 exact, (b)
reproduces 169(c) 12.9853. Step costs inside the 3.0× bound on both
corpora.

### Parameter counts (d=64)

- (a) matched H-Net: 755,279 code / 875,120 WikiText.
- (b) 169(c): 1,064,111 code / 1,183,952 WikiText.
- (c) content partition: 1,064,111 code / 1,183,952 WikiText —
  adds 0 over (b).
- (d) random switch: 1,064,111 code / 1,183,952 WikiText —
  adds 0 over (b); (d)−(c) param delta 0 by construction.

### Spec deviations

- (none yet — filled in by the impl agent.)

### Stale vs current verify/probe files

- (none yet — filled in by the impl agent.)

## NOT included (with reasons)

- Syntactic-role-conditioned readout head (a per-role head bias, or
  separate heads, keyed on the next token's syntactic role: after
  `def`/`class` a name, after `.` an attribute, after `=` an
  expression start) — rejected. The state already carries role
  information (the previous token is in the state), so a role bias is
  redundant with what a linear head on an informative state can
  already do; the only gain would be second-order rank offload, with
  no clean sizing, and the random-role control would likely tie (c).
  Same shape as 140's bigram lesson (explicit input the trunk already
  computes buys ~0.1). The role signal stays available as a future
  gate feature, not a candidate. If 178 fires, a role head on the
  partitioned state is a follow-up, not a competitor.
- Scope-entry state boost / reset at `def`/`class` lines (refresh or
  erase the state when a new function opens) — a forgetting/reset
  variant of the 139/177 family; the task closes decay/forgetting
  variants, and 177 proved forgetting anywhere costs the same as
  forgetting at exits. The partition is the anti-forgetting move;
  do not re-add forgetting on top of it in the same screen.
- Freeze-only single state (no update during text, no second state)
  — a weaker sub-case of the partition: it prevents pollution but
  gives text no memory of its own. If (c) fires, freeze-only is the
  follow-up ablation that separates "two memories" from "don't
  pollute the one memory". Not in this screen — the (d) arm is spent
  on the random-switch control, which is the sharper discriminator.
- Separate projections per state (two full mixers, one per content)
  — doubles the encoder1 mixer params and confounds the partition
  claim with a capacity claim; the shared-projection design is the
  minimal mechanism test (0 added params). Follow-up if (c) fires.
- Partitioning the pass-2 vector state or the decoder — content class
  at chunk granularity is ill-defined (a chunk straddles code and
  text); single mechanism, single place (177 precedent).
- Deterministic identifier-copy / exact-match pointer (hard pointer
  to the most recent identical identifier in the window) — a copy
  channel with a deterministic matcher instead of a learned one; the
  repetition/copy axis is closed four times over (kNN-LM, chunk
  retrieval, wtable-distilled 128, copy channel 133), with 133's
  key-collapse failure (copy accuracy below unigram on rare tokens)
  in the mechanism, not the base. A deterministic matcher is still a
  copy channel.
- Content-partitioned loss (mask or downweight text positions in the
  loss) — a weighting of the same loss (136/176 family). 176: "the
  next design must find a new mechanism, not a new weighting of the
  same loss." The partition changes what the state carries, not what
  the loss counts — do not merge the two.
- H-Net2 (two-stage H-Net) on code — predicted tie (177 NOT-included,
  unchanged: stage2 read share 0.02–0.05, 135; at seq-256 a code
  window is ~5–8 lines, a function barely exists in-window).
- Data-ordering curriculum (present definitions before uses, or
  code-before-docstring ordering) — not an architecture candidate; a
  training-data intervention, out of scope for the candidate format.
  Noted as a possible protocol item, not queued here.
- Identifier-hash chunk attention, deterministic line/token-boundary
  chunker, indent-conditioned forget floor, sparse-update identifier
  state — all rejected in 177 with reasons unchanged (retrieval-adjacent
  / chunking closed / bounds variant / second timescale closed).
- A switch-rate sweep, a three-state (code/string/comment) variant,
  or a partition-on-decoder variant — single mechanism, single place.
  A sweep would confound the content test; three states fragment the
  text state further for no sized reason; decoder application is a
  follow-up if the encoder placement fires.
- Longer training / more steps as the lever — 173 closed the length
  direction (gaps shrink); this candidate changes what the state
  carries per step, not how many steps it gets.

## Status

- Queued code-domain-first. Dispatch after the driver works the queue
  top-down (the instance is busy until then; the driver dispatches
  impl/screen separately, 170 precedent).
- Cost if run: ~$1.90–2.50, ~2.5–3.0h, 31 files (21 code + 10
  WikiText secondary). Budget check at dispatch: spent ~$57.82,
  projected total ~$59.72–60.32 — well under the $200 cap.
