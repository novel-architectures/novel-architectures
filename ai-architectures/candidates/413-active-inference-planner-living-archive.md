# 413 ACTIVE-INFERENCE PLANNER OVER EPISODIC STORE (Living Archive)

DESIGNED Dec 25, 2026. Design only: NOT launched, no runner built,
queue/STATE/slots untouched (parent/driver registers). CPU leg.
Source: `logs/non-llm-direction-2026-12-24/SYNTHESIS.md` leg 7.
Champion xxlongghost384 tail64 3.0272 ppl, cap 3,442,470B.
HARD DEPENDENCY: runs only after 408 exists and its verdict is in.
If 408 KILLs, this leg is redesigned or dropped by the driver —
planning over a store that failed its own bars is not tested here.
Judged on task regret/success per MB, never ppl.

## Plain verdict / prediction
Highest agency ceiling in the queue, narrowest honest claim: in a
simulated owner-task world with hidden state, does choosing actions
by expected free energy — balancing "do the task" (pragmatic) with
"reduce uncertainty first" (epistemic: ask, check, probe) — beat
408's reactive retrieve-and-replay, which can only repeat what
worked before? Predicted: wins specifically where information-
gathering before acting matters (ambiguous referent, stale fact,
costly irreversible action), ties or loses on routine repeats.
P(PASS narrow) ~35% (synthesis 25-45%). The epistemic ablation is
the real test: if pragmatic-only planning ties the full planner,
active inference is overhead in a fancy coat and the leg says so.

## Mechanism (plain words)
- Substrate: 408 episodic store + program cache, unchanged, same
  byte cap, same trust/provenance/deletion rules. 413 adds a
  planner above it; it does not get a bigger store.
- Generative model: explicit probabilistic model over task state
  (which fact is current, which referent is meant, whether a cached
  program still applies), updated Bayesian-style from episodes and
  observations. Parameters are counts/priors in the store, charged
  as bytes; no neural world model in the strict leg.
- Action selection: candidate actions = act (run cached program /
  emit answer), ask owner (costed), probe/check source (costed),
  abstain. Score each by expected free energy: pragmatic term
  (expected task success minus action cost) + epistemic term
  (expected information gain about hidden state). Pick argmin;
  horizon and EFE weights locked at design-freeze, selected on a
  disjoint dev suite only.
- Every outcome writes back to the episodic store under 408 rules,
  so the planner's model improves in-stream; correction uptake and
  poison resistance inherited from 408 and re-gated here, not
  assumed.

## Arms / controls (attribution)
1. `efe_planner` — candidate above.
2. `reactive_408` — 408 candidate itself, retrieve-and-replay, no
   planner. THE PASS BAR. Same store, same cap, same suite.
3. `pragmatic_only` ablation — planner with epistemic term zeroed
   (greedy expected-success planning). If it ties arm 1, active
   inference adds nothing over ordinary planning: KILL for the
   EFE claim even if both beat reactive.
4. `ask_always` / `never_ask` bounds — price the question budget:
   ask-always caps achievable success, never-ask floors it.
5. `oracle_planner` — knows hidden state; regret denominator only,
   never a bar. Regret = oracle success - arm success, costed.
6. `shuffled_store` control — planner over shuffled episodes; must
   collapse toward never-ask floor or the suite leaks.
Strong latest-wins database from 408 carried as diagnostic if 408
showed it competitive; not gated here.

## Eval protocol (SAVE-style, never ppl)
Deterministic simulated owner-task suite, generated in-runner,
invented entities, decontaminated by construction, SHA-256 locked
at design-freeze. Two held-out seeds, both always run, no optional
stopping; smoke on a disjoint seed that cannot reveal verdicts.
Phases: routine repeats (planner should tie reactive, not win) ->
ambiguous referent (ask vs guess) -> stale fact (check vs emit) ->
costly irreversible action under uncertainty -> silent world shift
(program now wrong; detect via probe or fail once and update) ->
poisoned observation (408 trust rules under planning pressure).
Reported per arm: task success overall + per phase with shares,
regret vs oracle, owner questions/task, probes/task, steps/task,
correction uptake, poison uptake, latency/ops per task, code +
actual serialized bytes vs cap. Paired gap vs reactive with 95%
CI and discordant counts; sensitivity gap excluding ambiguous
phase mandatory (PASS is a claim about this suite composition).

## Byte ledger (equal cap, not equal spend; <= 3,442,470)
- 408 store budget unchanged: cap minus arm code, eviction-enforced,
  capacity probe re-run with planner code charged. Planner +
  generative-model code/parameters counted per arm
  (`inspect.getsource` + serialized priors/counts); suite generator
  excluded, disclosed, same convention as 408.
- Question/probe costs are suite-locked constants, identical for
  every arm, stated in the summary; success bought by asking more
  is visible in questions/task and gated below.
- No teacher, no external data, no neural core. Peak RAM reported,
  not gated. Compute: planner search ops/task capped pre-run and
  reported; unbounded lookahead is a KILL, not a result.

## Pre-registered bands (unmoved after result)
- PASS: pooled paired success gap vs reactive_408 >= +0.08 AND
  each seed gap > 0, regret vs oracle reduced >= 20% relative to
  reactive, questions/task <= locked budget (set at design-freeze
  from ask-always bound, before verdict seeds), epistemic ablation
  strictly worse than full planner by >= +0.02 (EFE term earns its
  keep), correction uptake >= 0.90, poison uptake <= 0.05, bytes
  <= cap, shuffled collapse gate passes.
- PROMOTE: gap >= +0.04, regret reduction >= 10%, questions inside
  budget, bytes ok. Earns a harder-suite design, nothing automatic.
- KILL: gap < +0.02, OR pragmatic_only ties efe_planner within
  0.02, OR questions/task over budget (win bought by pestering the
  owner), OR poison > 0.20, OR bytes > cap. Else KILLED-BY-BAND.
  No EFE-weight, horizon, cost-constant, or suite rescue under
  this number.

## Odds
P(PASS) ~35%, P(PROMOTE) ~20%, P(KILL) ~40%, conditional on 408
PASS/PROMOTE; unconditional odds scale by 408's outcome, stated in
any report. Upside: the only queue leg that tests agency rather
than prediction or memory — a PASS moves the vessel metric from
"remembers the owner" to "acts well for the owner under
uncertainty," which is the actual product claim.

## Anti-re-pitch (5 lines)
1. Not 408: 408 is reactive memory judged on correction/task
   success; 413 is the planner above that exact store, and 408
   itself is the bar it must beat.
2. Not generic planning/search: pragmatic-only ablation is in-leg;
   if ordinary expected-success planning ties EFE, the active-
   inference claim dies on the spot.
3. Not RL: no reward-trained policy, no gradient learning; model
   is explicit counts/priors in the charged store, inspectable
   and deletable under 408 rules.
4. Not a ppl leg in disguise: no WT2 score is computed or claimed;
   regret/success/questions per MB is the whole verdict.
5. Not suite-rigged agency: routine-repeat phase where planner
   should merely tie, ask/never-ask bounds, oracle regret
   denominator, and sensitivity gaps are all pre-registered.

## Honest novelty
Active inference / expected free energy (Friston), Bayesian
experimental design, and POMDP planning are published; none claimed
as invented. Ours is only the strict test over the 408 store at the
champion's byte cap, against reactive and pragmatic-only controls,
with question costs and poison/privacy gates inherited and
re-measured. A PASS shows planning-under-uncertainty value on this
suite composition, not general agency.

## Runner
Not built (design only, per tasking; blocked on 408 verdict).
When driver schedules: house pattern, VERIFY_ONLY fail-closed
(unit checks + suite hash lock; verdict arms never run), heartbeat,
summary `proof-413-summary.json`, CPU-only stdlib, deterministic.
SMOKE disjoint seed, labeled smoke-not-verdict, same as 408.
