# 409 ALGEBRAIC AUTOMATA RESIDUAL (Living Archive hybrid organ)

DESIGNED Dec 25, 2026. Spec only: NOT launched, runner NOT built,
STATE/QUEUE/slots untouched, PC/GPU untouched (392 HORIZON-16X is
training priority; parent/driver registers and schedules).
Source: `logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 3.
Champion xxlongghost384 tail64 3.0272 ppl = 1.1076 nats/char,
cap 3,442,470B, ~0.027 from under 3.0, real bar ~2.0.
Context: 407 context-tree KILL cold 3.7297 (streaming adaptation
signature +0.1638 vs frozen-stream, STREAM-KILL); 408 episodic +
program cache SAVE leg running. 409 is a hybrid organ on the
champion, not a pure non-LLM core: it cannot rescue the non-LLM
core claim if 407/408 both miss, it can only earn its keep as a
measured add-on. Mechanism add-ons are 0-for-8 in this run, so
this spec is falsifier-first and no training slot is earned up
front (395 demotion precedent).

## Plain verdict / prediction
The champion's DeltaNet state is a continuous matrix; exact
discrete facts (inside quotes or not, bracket depth, digit run,
caps run) get smeared into it. A tiny deterministic finite-state
machine tracks exactly that kind of fact and nothing else, and
nudges the champion's logits through a gate that starts closed.
If the champion already encodes these facts well enough, the
gate stays shut and the leg dies cheap. Synthesis prior: hybrid
2.97-3.03, PROMOTE ~20%, PASS ~6%, tiny bytes. Revised for the
0-for-8 add-on base rate: predicted gap vs champion +0.005 ppl
(range -0.01..+0.03), P(PROMOTE >+0.01) ~15%, P(PASS >+0.0235)
~5%, P(KILL <-0.01) ~25%, rest killed-by-band / engagement-fail.
PASS needs 0.0078 nats/char overall; if only ~5% of positions
are discrete-state-sensitive, that is ~0.16 nats on those
positions, which is the honest size of the ask. EV is in the
cheap falsifier, not the prior.

## Mechanism (plain English)
- Every character is mapped to one of A=24 classes by a fixed
  table: space, newline, lower, upper, digit, `.` `,` `;` `:`
  `?` `!` `"` `'` `(` `)` `[` `]` `{` `}` `-` `=`,
  slash/underscore, other punct/symbol, non-ASCII/other.
- A learned deterministic automaton with K=64 states. Transition
  table delta[state, class] -> next state, stored as uint8.
  Composing class transitions is a monoid homomorphism from
  strings over the 24 classes to transformations on 64 states;
  that is the whole algebraic claim, no more. Quote parity,
  bracket depth, digit/caps runs are what it should learn to
  represent; none is hand-wired.
- Timing is causal and locked: state s_t is a function of chars
  before t only; s_t nudges the logits predicting char t; then
  delta[s_t, class(char_t)] gives s_{t+1}. State resets per row
  under the cold seq-256 protocol, same as the champion.
- Readout: state embedding E[K, r=16] -> projection P[r, d=384]
  -> champion's own stored unembedding (shared, no second vocab
  matrix). Logits out = champion logits + g * delta_logits,
  gate g = tanh(raw), raw init 0.01, so the model starts as
  (near-)exactly the champion and must earn every nudge.
- Training relaxation only: soft state distribution with
  transition logits T[K, A, K] and temperature annealed toward
  hard over training. T is never stored. Export hardens
  delta = argmax over next state, quantizes E/P to int8 with
  per-row scales, and the verdict eval runs on the deserialized
  stored form only. Soft-vs-hard and fp-vs-int8 gaps are gated
  (below); a soft state that secretly encodes counts in its
  distribution is the smearing this candidate exists to avoid,
  so it is not allowed to carry the result.
- Frozen champion throughout. Only T, E, P, g train, on WT2
  train split only. No teacher, no val/test counts, no episodic
  store, no program cache (that is 408), no n-gram table (395/
  407). Joint champion+automaton retraining is a different,
  future candidate only if this leg PROMOTEs; it is not a rescue
  path under this number.

## Cheap falsifier first (stages, each can kill)
Stage 0 — CPU only, minutes, beside the GPU queue, no slot:
1. Byte audit: measure actual coded champion bytes from the
   stored artifact; confirm the residual ledger (below) fits
   under cap, with the funding rule below. Fail = KILL-BYTES.
2. Coverage screen on train split: fraction f of positions
   where any exact register is non-default (inside single/
   double quotes, bracket depth >0, digit run, caps run >=2,
   line-start), and mutual information between the register
   tuple and next-char class given prev class, on a held-out
   train-dev slice. KILL-COVERAGE if f < 3% (PASS would need
   >0.26 nats on affected positions) or MI < 0.001 nats.
   This screen is weak by design and disclosed as such; it
   prices coverage, not champion headroom. Stage 1 is the
   real falsifier.
Stage 1 — frozen-champion residual training, inference-bound,
only after 392 / driver slot decision, no champion retrain:
- Train treatment + both trained controls (below) on the same
  train stream, same steps/data order: 3,000 steps batch 32 x
  seq256 (~24.6M chars), champion forward no-grad. Candidate-
  only lr probe {1e-3, 3e-3, 1e-2} x 300 steps, selected on
  train-dev, locked before any val eval; controls inherit it.
  VERIFY_ONLY measures s/step first; driver sets ETA from that,
  no ETA is asserted in this spec.
- Eval on held-out train-dev slice (champion saw it in
  training, so residual gain there is conservative; disclosed).
  Gate to Stage 2, all required: treatment gain vs raid-only
  control > +0.01 ppl-equivalent on train-dev, treatment beats
  random-automaton control by > +0.01, shuffled-state loses
  >=50% of the gain, engagement gate passes. Else KILL, val
  never touched, no slot spent beyond Stage 1.
Stage 2 — verdict: the Stage 1 trained residual, hardened +
quantized stored form, exact champion tail64 val protocol.
Seed1 is a second residual seed (init/data order), same recipe.

## Arms / controls (attribution, equal-or-less bytes)
1. `automata409` — treatment above.
2. `champion_identity` — gate forced 0; must reproduce champion
   3.0272 within 0.001 on tail64 (identity/leak sanity).
3. `raid_only` — champion with the funding raid applied (below),
   no residual. Isolates raid cost; charged to the candidate.
4. `shuffled_state` — eval-only on treatment: delta rows
   permuted across states (same bytes, wrong state trajectory).
   GATED: must lose >=50% of treatment gain vs raid-only, else
   the state selection is fake and the leg is KILL regardless
   of headline gap (219/230/248 lesson).
5. `random_automaton` — same K/r/bytes, delta random and fixed,
   readout trained identical steps/data/lr. Isolates learned
   transitions from generic extra readout capacity.
6. `last_class_only` — readout from current-position prev-char
   class only, no state history, equal-or-less bytes, trained
   identical. Isolates state/history from local class bias.
7. Diagnostics recorded-not-gated: exact-register probe
   (state vs quote parity / bracket depth / digit run accuracy),
   gain split on quote/bracket/digit-adjacent positions vs
   overall, soft-state eval, test cold64.

## Byte ledger (all bytes count, asserted, hard cap)
Residual stored form, locked sizes K=64, A=24, r=16, d=384,
vocab 1153:
| item | bytes |
|---|---|
| delta uint8 [64, 24] | 1,536 |
| class map uint8 [1153] | 1,153 |
| E int8 [64, 16] | 1,024 |
| P int8 [16, 384] | 6,144 |
| per-row scales fp16 [64+16] | 160 |
| gate + init state + meta | 64 |
| runtime code (transition+readout), budget, actual measured | <=4,096 |
| **residual total** | **<=14,177** |
Funding, measured in Stage 0 before any training, in order:
(a) if actual coded champion bytes + 14,177 <= cap 3,442,470,
no raid; (b) else int8 embedding raid (395 arithmetic: bf16
885,504B -> int8 442,752B, frees 442,752B; confirm actuals in
Stage 0), residual budget stays locked at <=14,177 and unused
freed bytes stay unspent (under-spend disclosed, vessel bytes
saved, not re-spent on a bigger automaton). No entropy-noise
disclosure for this candidate: total actual stored <= cap,
asserted in runner, coder roundtrip exact. If neither (a) nor
(b) fits, KILL-BYTES; no trunk raid, no width cut, no shrink
ladder shopping after seeing results. Peak RAM / inference
cost reported separately: per char one table lookup + r*d
projection through the shared head; no KV/state growth.
Libraries/platform uncharged, same convention as champion legs,
disclosed.

## Pre-registered bands (unmoved after result)
Gap = 3.0272 - treatment tail64 val ppl (raid cost included).
- PROMOTE: seed0 gap > +0.01 AND all gates -> seed1 same leg.
- PASS: two-seed mean gap > +0.0235 AND abs <= 3.0507
  (champion + 0.0235 anti-drift guard) AND gates both seeds.
  Crown only if abs < 3.0272; under-3.0 crossing reported as
  its own headline either way.
- KILL: seed0 gap < -0.01, or Stage 0/1 gate failure, or
  shuffled-state retains >=50% of gain, or engagement fail.
  Mean +0.01..+0.0235 = killed-by-band. No rescue: no K, A, r,
  tau, lr, step, gate-form, or funding variants under this
  number; a PROMOTE earns a new numbered joint-retrain design,
  a PASS crowns the organ, neither re-opens this spec.

## Engagement gate (engage AND beat the bar, either alone kills)
All on tail64, hardened quantized stored form:
- Effective states exp(H(state occupancy)) >= 8 and top state
  <= 80% occupancy (automaton actually uses its state space).
- Mean max |delta logit| >= 0.05 (gate/readout actually nudges;
  gate value g also reported).
- Soft-vs-hard gap <= 0.005 ppl and fp-vs-int8 gap <= 0.005
  ppl (hardening/quantization do not carry or kill the result;
  house packed/materialized tolerance).
- Shuffled-state gate as in arms. Leak 0: exact future-swap
  check (prefix logits bitwise identical under swapped
  continuations), state depends on past chars only.
Failure of any = ENGAGEMENT-FAIL / VOID, reported as such even
if the band passes.

## Adversarial fairness notes
1. Extra training: residual trains on train data the champion
   already saw for 24,000 steps; compute disclosed, controls
   train identical steps/data, so attribution is to learned
   transitions, not to extra gradient steps alone.
2. Train-dev selection (lr, Stage 1 gate) never touches val;
   val tail64 is verdict-only, test recorded-not-gated. Two
   verdict seeds, no optional stopping beyond the PROMOTE rule.
3. Champion overfit to train makes Stage 1 conservative
   (false-kill risk disclosed); a Stage 1 pass despite that is
   stronger evidence, a fail is still a kill under this number.
4. Class map is deterministic and counted; no val/test-derived
   classes, registers, or thresholds. Natural WT2 split overlap
   is the same exposure the champion trained with.
5. Soft relaxation, hardening, quantization are all priced by
   gated gaps; verdict number is the stored discrete machine,
   not the differentiable proxy.

## Anti-re-pitch (5 lines)
1. Not 05 stack-counter: no soft push/pop controller, no whole-
   model replacement, no parity-task claim; hardened finite
   state as a gated residual on the champion, judged on tail64.
2. Not 205 MPS automaton: no continuous matrix state, no bond
   dimension, no deep readout trunk; state is one of 64 discrete
   symbols, readout is rank-16 through the shared head.
3. Not 395/407 tables: no n-gram counts, no context tree, no
   interpolation lambda; 407 pure counting already KILLed cold
   3.7297 and this leg claims no counting statistics.
4. Not 408 episodic/program cache: no episodes, corrections,
   or SAVE task claim; judged on cold ppl only, memory/correction
   is 408's signature, not smuggled in here.
5. Add-on base rate stated up front: mechanism add-ons 0-for-8,
   table/product-key family collapsed to shuffled controls at
   proof; shuffled + random-automaton + last-class controls are
   gated here precisely so a fake win cannot pass.

## Honest novelty
Weighted finite automata, syntactic monoids, state merging,
gated residual adapters, and low-rank logit bias are all
published; none is claimed as invented. Ours is only the strict
test: a hardened 64-state learned automaton as a <=14,177B
gated residual on the exact champion, at the exact byte cap and
tail64 protocol, with shuffled/random/local controls gated and
bands pre-registered. A PASS shows exact discrete state is a
measured deficit of the continuous champion state at tiny
bytes; it does not show a non-LLM core works.

## Runner-build notes (owed, not built)
Stage 0 CPU script first (byte audit + coverage/MI on train-
dev, valid/test never opened). Stage 1/2 runner clones the
champion eval pattern: VERIFY_ONLY fail-closed (ledger assert,
identity gate, future-swap leak, hardening/quantization
roundtrip, s/step measure), heartbeat wired, summary
`proof-409-summary.json` with means/verdict/gates/engagement
readouts. Driver owns queue/slots and any launch after 392;
nothing launched, built, or scheduled by this spec.
