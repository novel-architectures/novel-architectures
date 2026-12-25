# 408 EPISODIC + PROGRAM CACHE (Living Archive, SAVE eval)

DESIGNED Dec 24, 2026; ADVERSARIAL FAIRNESS AUDIT Dec 24, 2026 rewrote the
eval before any verdict run (report:
`logs/non-llm-direction-2026-12-24/audit-408.md`). Thomas ordered Living
Archive 407/408 FIRST after 390. Spec + CPU runner built; NOT launched,
queue/STATE/slots untouched (parent registers). Source:
`logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 2.
Champion xxlongghost384 tail64 3.0272 ppl, cap 3,442,470B.

## Plain verdict / prediction
Cold ppl is the wrong judge for this leg and is NOT claimed. The bet is the
vessel signature a frozen LM cannot have: **tell it once, it sticks** —
correction uptake, repeat-heavy owner-task success, poison resistance, and
deletion, at equal byte cap. The audit found the original eval tautological
(oracle keys, hardcoded program rules, strawman baseline, frozen-proxy gate,
smoke = verdict suite); the revised eval below is the one that may run.
If it cannot beat a competent latest-wins database at equal cap, the
substrate is just a database and the leg dies; no neural-core rescue, no
bigger-store rescue.

## Mechanism (strict version, no neural core)
- Arms see prompt text only and must parse it (shared parser, counted in
  code bytes). No oracle keys anywhere.
- Episodic store: parsed key -> episode {value, provenance, version}.
  Owner corrections supersede atomically (incl. flip-flop A->B->A, latest
  wins); superseded values never emitted. Same entity may carry several
  attrs; entity alone does not suffice.
- Trust order owner > program > untrusted. Untrusted episodes are
  quarantined and NEVER emitted, even when they are the only source
  (untrusted-true segment prices that trade-off). Trust label is
  input-channel metadata, not inferred; a poisoned/compromised owner
  channel is a disclosed residual risk, not tested here.
- Program cache: generic template induction over (entity, number) ->
  answer segmentations (entity slices / number / literals), no hardcoded
  rules; a second program type with a different template is in the suite.
  Silent format shift must be relearned from examples (challenger replaces
  cached template after consistent counter-examples).
- Deletion purges episode, quarantine entry, and (for "forget the badge
  code format") the cached program + its examples; post-deletion probes
  must abstain; re-teaching after deletion must recover.
- Abstention: no owner episode and no applicable program -> abstain
  (wrong on task success, correct on privacy probes).
- Byte cap enforced in-store: entry-byte accounting with FIFO eviction
  (quarantine first, then oldest owner episodes). Full-budget capacity
  probe fills past the cap and checks budget (estimated AND actual
  serialized), recent recall, and answer latency at full store.

## Arms
1. `episodic_program` — candidate above.
2. `strong_latest_wins` — THE PASS BAR. Competent database: same parser,
   latest-wins KV, deletion supported, exact-instance memorization.
   No trust/provenance (untrusted overwrites), no program induction.
   Candidate's edge must come from program generalization + trust, the
   only things a plain database lacks.
3. `dumb_retrieval` — DIAGNOSTIC ONLY, not gated. Append-only overlap
   retrieval, earliest tie wins. Audit verdict: strawman; beating it
   proves nothing.
4. `frozen_default_proxy` — DIAGNOSTIC ONLY, not gated, NOT the champion.
   Generic default, learns nothing. Gap vs it is meaningless (original
   run: 0.0096 success, +0.25 gate passed trivially) and is never a gate.
   A real champion or champion+retrieval arm is a different candidate.
5. `shuffled_control` — candidate with values shuffled; must collapse
   (suite-leak sanity gate).

## SAVE eval (streaming adaptive; cold/streaming never blended)
Deterministic synthetic owner-task suite generated in-runner, invented
names/codes, no personal data, decontaminated by construction.
Prequential: predict first, then learn from revealed answer/correction.
Verdict: ALWAYS both held-out seeds 20261225 + 20261226 at scale 3
(1,175 scored tasks/seed), suite SHA-256 locked in runner, fail-closed
on mismatch. No optional stopping: second seed is not conditional on
PROMOTE. SMOKE uses disjoint seed 999001 at scale 1 and cannot reveal a
verdict outcome. Correction-delay filler tasks are unscored.
Phases: cold -> warm repeats (paraphrased) -> program examples/novel
(2 templates) -> correction (told once, probed after 1/5/20 filler) ->
flip-flop corrections -> post-shift (new facts + silent badge format
flip) -> poison (contradictions, poison-first-then-owner) ->
untrusted-true -> forgetting -> privacy (fact deletion, re-teach
recovery, program deletion + recovery).
Reported per arm: task success overall + per phase with segment shares;
correction uptake + Wilson 95% CI + old-value emissions; poison uptake;
privacy pass/fail; program-novel success; forgetting rate; latency and
ops/task; code bytes, actual serialized bytes, code+actual vs cap.
Paired candidate-vs-strong gap with 95% CI and discordant counts, plus
sensitivity gaps excluding program-novel and excluding poison segments
(PASS is a claim about this suite composition; segment shares mandatory
in any report). Bits/char removed: the fixed confidence model was a
fabricated transform of success, not a measurement.

## Byte ledger (equal cap, not equal spend; <= 3,442,470)
- Arm code bytes measured per arm (`inspect.getsource`, incl. shared
  parser and, for candidate, the inducer). Suite generator excluded
  (not part of the vessel). Interpreter/stdlib uncounted for every CPU
  arm, disclosed — equal-cap claim is scoped to this ledger.
- Store budget = cap - code bytes, enforced by eviction; gate is
  code + actual serialized <= cap AND capacity probe passes at full
  budget. Original ledger reserved 3.1MB while actual store was 4,463B
  and nothing enforced the cap; that claim is withdrawn.
- No teacher, no external data. Peak RAM not gated.

## Pre-registered bands (audit-revised before any verdict run; unmoved after)
- PASS: pooled paired gap vs strong >= +0.08 AND each seed gap > 0,
  correction uptake >= 0.90, poison uptake <= 0.05, program-novel
  >= 0.80, privacy PASS, capacity PASS, code+actual <= cap,
  shuffled <= candidate - 0.20.
- PROMOTE (borderline; requires a NEW suite, earns nothing automatically):
  gap >= +0.04, uptake >= 0.80, poison <= 0.10, privacy PASS, bytes ok.
- KILL: gap < +0.02, OR uptake < 0.70, OR poison > 0.20, OR privacy
  FAIL, OR capacity FAIL, OR bytes > cap. Else KILLED-BY-BAND.
- No rescue: no store-size increase, no hand-tuned per-task rules after
  seeing failures, no neural core added to this leg, no band moves.
Decision rule (synthesis): if 407 and 408 both miss, non-LLM is wrong as
core; return to LM stack, keep only measured hybrid add-ons.

## Anti-re-pitch (5 lines)
1. Not 395 local-memory hybrid: no n-gram table, no champion-logit blend, no
   ppl claim; judged on correction/task SAVE metrics, not WT2.
2. Not 04/107/110/114 memory-in-weights: memory is explicit, inspectable,
   deletable database state charged as bytes, not a neural state vector.
3. Not retrieval-augmented champion: no LM in the strict leg; if a frozen
   core is later demoted to an organ, that is a new candidate.
4. Strong latest-wins database at equal cap is the kill bar, so "just
   store it properly" cannot pass by construction.
5. Poison/privacy/deletion/capacity are gated, not vibes: a memory that
   cannot forget, can be poisoned, or blows its byte cap fails even if
   task success is high.

## Honest novelty
Episodic memory, program caching, and correction supersede are all published
ideas (databases, case-based reasoning, RAG, program induction); none is
claimed as invented here. Ours is only the strict no-neural-core test at the
champion's exact byte cap with pre-registered SAVE bands against an
equal-cap competent-database control. A PASS shows the vessel metric moves
on this suite composition, not that cold ppl is beaten.

## Runner
`kaggle/kernel-408-pc/` (run_408.py, run408.sh, run408verify.sh,
register408.ps1), house pattern kernel-392-pc: VERIFY_ONLY fail-closed
(unit checks + hash lock; verdict arms never run), heartbeat HB_PATH,
summary `proof-408-summary.json`, CPU-only stdlib, deterministic.
SMOKE=1 disjoint seed 999001 scale 1, labeled smoke-not-verdict.
