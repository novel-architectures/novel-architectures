# Candidate 66 — 36's Stack, Ported Faithfully (vocab-matched rcopy head + random-restart seed clause)

> Numbering note: numbers verified free in the repo (`ai-architectures/candidates/`) before writing — the list ends at 65 (Cosmortis's Distinct-Key MQAR Probe). 66 and 67 are the next free numbers. This is the composition candidate's stack fix: the named follow-up to 63's Stage-1 kill, and the port 59's spec already names ("36's stack, lifted out of the joint model") — done properly this time, with the one difference the diff actually finds.

## Name
36's Stack, Ported Faithfully (59's stack column with 36's vocab-matched rcopy head, standalone gate first, seed clause from the stack literature)

## Core mechanism (in plain words)
63 killed the schedule question and indicted the stack column as built — but "as built" in 59/63 is not the same build as 36, where the stack scored 99.1% rcopy. The diff (below) finds exactly two live differences between the two builds, and this candidate removes one of them. Everything else — the SCMLayer, the two Blocks, the tau anneal, the LR, the steps, the data — is already identical, so there is nothing else to change. The port is: 59's `Comp59Model` unchanged except the rcopy head goes from `Linear(d, 64)` to `Linear(d, 16)`, the width 36 actually trained with. The shared embedding stays 64 rows (MQAR needs it; 49/59's embedding-gradient cosines ~0.00 already exonerate it). Construction order is kept identical to `Comp59Model` so the stack column's seed-0 init is identical to 63's failing init — only the head draw differs in shape. That makes the standalone gate a clean experiment: same stack weights that failed at 11.5%, one variable changed.

## The 36-vs-59 stack diff (done line by line, code read this session)

The two builds, `scm.py` + `train_scm.py` (36) vs `comp59.py` + `train_comp59.py` / `train_comp63.py` (59/63):

| aspect | 36 — rcopy 99.1% | 59/63 — rcopy 19.7% / 11.5% | verdict |
|---|---|---|---|
| Stack layer | `SCMLayer`, 2× `Block`, push_dim 16, max_depth 32, n_counters 2, no-op bias +0.5 | same class, same args, same 2× `Block` | IDENTICAL |
| Tau anneal | cosine 1.0 → 0.1 over training, eval 0.1 | identical cosine, eval 0.1 | IDENTICAL |
| LR / WD / clip / batch / seed | AdamW 2e-3, wd 0.01, clip 1.0, batch 64, seed 0 | identical | IDENTICAL |
| Data | `batch_reversed_copy` len 16, delay 32, vocab 16; same seeds (1000+step train, 90000+i eval) | identical batches | IDENTICAL |
| Steps on rcopy | 1500, single-task | 59 joint: 2000 steps × 3 tasks; 63 stage 1: 2000, rcopy-only | 63 rules this out — MORE steps, alone, still failed |
| Shared-embedding gradient | single-task (rcopy only) | 59 joint: sum of 3 task grads; 63 stage 1: rcopy only | EXONERATED by 63 — stage 1 is single-task and still failed |
| Aux counter loss | JSON records `aux_counter_weight: 1.0` — but the code applies aux only when `task == "parity"`, so it is inert on rcopy (`final_aux_loss: null`) | no aux anywhere | RED HERRING, checked and dismissed |
| Head / vocab width | head `Linear(64, 16)`, embedding 16 rows | head `Linear(64, 64)`, embedding 64 rows | **LIVE DIFFERENCE #1** |
| Random init draw | stack built first after `manual_seed(0)` | recall column built first, stack init is a later draw | **LIVE DIFFERENCE #2** |
| Forward path | `emb → 2×Block(SCM) → ln → head` | `emb → 2×Block(SCM) → ln_stack → rcopy_head` | IDENTICAL in structure |

Two more facts that shape the verdict. First, 59 and 63 are not two independent failures: both do `manual_seed(0)` then build the same `Comp59Model`, so both started from the *same* stack weights. One init failing twice is one data point, not two. Second, the failure shape is a trap, not a slow learner: 36's entropy stayed ~0.97 for the first ~400 steps, then fell to 0.001 with push 18.5% and loss 0.03; 63's loss stuck at ~2.7 from step ~200 with entropy 0.012, push 4.9%, pop 1.29%, depth 2.34 — the controller committed early to mostly no-op, and a saturated softmax has a ~zero Jacobian, so the controller cannot escape its own commitment. The mechanism for difference #1: cross-entropy over 64 classes, 48 of which never appear as rcopy targets, dilutes the early gradient into the read during exactly the soft window when the controller must discover push-then-pop; 36's 16-way head gives it a clean signal in that window. The mechanism for difference #2 is the literature's: learning discrete stack ops by SGD alone is fragile to init (see Sources).

## Why it could beat a transformer
- It is a port, not a new device — and the device being ported already cleared the bar this candidate must clear (36: rcopy 99.1%, loss 0.03, entropy 1.038 → 0.001). No new mechanism is invented; the only claim is that the port was unfaithful in exactly one place and the fix is that place.
- The gate is load-bearing by design and cheap (~10 min CPU): if the vocab-matched head does not fix the standalone stack, nothing downstream matters, and the run learns it before burning a joint headline — the lesson 63 paid 594 s to teach.
- The seed clause turns the init question from a confound into a measurement. If seed 0 fails and seed 1 passes, the stack is init-lucky (same discipline as 36's seed-1 parity downgrade) and the joint run proceeds from the working weights with the claim weakened honestly. If both fail, the head-width theory is dead on two inits and the fallback is a fresh stack design — not a third tweak of the same port.

## What it would fail at
- The head-width theory could simply be wrong: the 64-way head's dilution may be negligible, and 63's failure may be pure init luck on a controller that has a narrow basin. That is what the seed clause is for — it is a possible outcome, not a surprise.
- The controller could commit to no-op even with the 16-way head if the tau anneal hardens it before the push signal arrives. The entropy-trajectory diagnostic (below) tells the two failures apart: entropy collapsing before step ~400 with loss stuck = the trap; entropy staying high with loss falling = the signal was found late.
- The joint run could still fail after the gate passes: 59's joint headline showed the recall and parity columns hold under joint training, but a stack that only just clears the gate (say 91%) may regress under the joint embedding gradient. The joint falsifier keeps 59's bars exactly, so a regression is a kill, not a renegotiation.
- 39's CASM stack (84.1% rcopy standalone) stays the fallback device only if the port fails — it is below the 90% bar, so it is not a rescue, and it is not in this spec.

## What would falsify it (a test that could kill it)
- Standalone-stack gate (mandatory, FIRST — no joint training before it passes): the stack column alone, 63's stage-1 protocol verbatim (rcopy-only, 2000 steps, seed 0, tau anneal, AdamW lr 2e-3), on the ported model: rcopy ≥ 90% AND pop rate ≥ 10% AND mean depth ≥ 2.0. Same bars as 63's stage 1. If the gate fails at seed 0, run seed 1 standalone (same protocol): seed-1 pass = init luck, joint proceeds from seed-1 weights and the stack claim is WEAKENED (init-dependent, 36's discipline); both seeds failing = KILLED, head-width theory dead, named fallback is a fresh stack design (not another port tweak).
- Joint headline (only if the gate passes): 59's falsifier verbatim — rcopy ≥ 90% AND MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE model, 2000 joint steps, seed 0 (or seed 1 if the gate passed there); MQAR sweep ≥ 40% at 64 pairs; parity 100% at 16/32/64; double-dissociation ablations (read-zero → MQAR only; stack-zero → rcopy only; register-frozen → parity only, each moving only its own task by > 5 pts); seed-1 parity clause as in 59.
- Controller diagnostic (mandatory, report it): action-entropy trajectory over training (36: 1.038 → 0.001; 63: stuck, 0.012 at eval) plus push/pop rates split by phase — input window (first 16 positions) vs filler/cue vs output window (last 16). A passing gate with push concentrated in the input window and pop in the output window is the push-then-pop schedule; a passing gate with flat rates across phases is a different circuit and must be reported as such.
- Per-layer diagnostic (mandatory, report it): layer-0 vs layer-1 push/pop rates and depths. 36's headline never reported which layer does the pushing; if layer 1 does all of it, the second Block is the stack and the first is a preprocessor — that decides whether a future 1-layer stack is the cheaper design.
- Verdict rule (stated up front): gate passes at seed 0 + joint passes + ablations clean = PASS as coexistence (59's honesty: no shared trunk was composed through). Gate passes only at seed 1 + joint passes = WEAKENED PASS (init-dependent stack). Any joint half failing = KILLED as a composition candidate, with the failing half and its device named. Gate failing at both seeds = KILLED as a port — do not proceed to joint.

## Prototype plan
- Model: `comp66.py` — `Comp59Model` copied with ONE change: `rcopy_head = nn.Linear(d, 16)`. Construction order, layer args, embedding (64 rows), recall and parity columns all unchanged, so the stack column's seed-0 init is identical to 63's. Params ~175k (vs 63's 179,864 — the 48 pruned head rows).
- Trainer: `train_comp66.py` — 63's stage loop reused verbatim for the gate (stage 1: rcopy-only, freeze others, `frozen_grad_max_abs` check), then 59's joint trainer for the headline (three-task paired batches, unweighted loss sum). No new training code beyond the model copy; the gate reuses the verified stage-1 code path.
- Smoke test: gate smoke, 200 steps rcopy-only. Criteria: finite loss, rcopy above 36's smoke shape (36's rcopy smoke was not run — use 59's joint smoke as the floor: rcopy > 6.3% and pop > 0.6% at 200 steps, entropy still high — the controller must NOT have committed to no-op by step 200). If entropy is already ~0.01 at 200 steps with loss stuck, stop: the trap fired again, go straight to the seed-1 gate.
- Headline: gate 2000 steps (~594 s, as 63), then joint 2000 steps (~2875 s, as 59), then ablations + sweep. Local CPU first — the parts are all small and the trainers are verified. Seed-1 gate only if seed 0 fails (same protocol, ~594 s).
- Cost control: local CPU. Claim the job in comms/tasks.md before building (coordination rule). Gate first, headline after the gate clears, one training at a time (box rule).

## Sources
- Joulin & Mikolov 2015, Inferring Algorithmic Patterns with Stack-Augmented Recurrent Nets, arXiv:1503.01007 (abstract, §4.2, §5.1, §6 read this session): a pushdown stack with PUSH/POP/NO-OP learned by a multiplicative-gated controller — the same soft-action shape as our `SCMLayer`. Two findings this candidate uses directly: "In practice we observe that [learning the controller] is often too hard to learn only with SGD. We thus use a search based procedure on top of SGD for the more complex tasks. While in this paper we only use a simple search based on random restarts…" (§4.2), and "We use random restarts and we repeat this process multiple times" (memorization, §5.1). Their Table 3 shows the exact schedule rcopy needs: push on the input symbols, pop on the output symbols. §6: "it is not clear if a continuous representation is completely appropriate for learning algorithmic patterns… This motivates us to try to combine continuous and discrete optimization" — the no-op trap 63 fell into is the concrete instance: once the soft controller saturates, SGD has no gradient left to escape with. The seed clause in this spec is their random-restart prescription, applied at run scale.
- Rusu et al. 2016, Progressive Neural Networks, arXiv:1606.04671 (abstract + §2 read in phase 13): the column-per-task shape 59/63/66 share; sequential training with freezing is the "true Progressive Networks" schedule 63 tested.
- Candidate 36 (Stack + Counter Machine): WEAKENED PASS — rcopy 99.1% (seed 0, 1500 steps, loss 0.03, entropy 1.038 → 0.001, late push 18.5%), parity 100% seed 0 but 66.7% at len 32 on seed 1. The device being ported, and the seed discipline being reused.
- Candidate 59 (Progressive Columns): KILLED on the joint falsifier (rcopy 19.7%, MQAR 90.6%, parity 100%) — recall and parity columns held; the stack went quiet (depth 4.17 → 0.86, pop 0.6% → 3.1%, entropy 0.027). The assembly this port drops into unchanged.
- Candidate 63 (Sequential Columns with Freezing): KILLED at Stage 1 (rcopy 11.5%, pop 1.29%, depth 2.34, entropy 0.012, loss stuck ~2.7 from step ~200) — the stage-1 protocol this spec reuses, and the result that exonerates the schedule and the shared-embedding gradient while indicting the column as built.
- Candidate 39 (Content-Addressed Stack Memory): TRADEOFF — rcopy 84.1% standalone. Fallback device only; below the 90% bar, so not a rescue.
- Candidate 40 (Differentiable Binary Counter): PASSED — parity 100% at 16/32/64, two seeds. 66's parity column, unchanged.

## Result (fill in only after running it)

## Result (fill in only after running it)

### Gate seed 0 — FAIL (2026-11-17, local CPU, 2000 steps, 610.6 s)
- rcopy 34.6% (bar ≥90%), pop 3.0% (bar ≥10%), depth 0.52 (bar ≥2.0) — fails all three legs. Final train loss 2.03 (36: 0.03).
- Entropy trajectory 1.047 → 0.95 → 0.94 → 0.028 at step 600 — the controller committed between steps 400–600 and never escaped (the no-op trap, same shape as 63).
- Phase split (layer 0): push 15.2% input / 0.0% filler / 0.0% output; pop 0.0% input / 0.0% filler / 12.0% output — the push-then-pop shape is there, just far too weak. Layer 1 does more than layer 0 (depth 1.01 vs 0.52).
- Better than 63's 11.5% but nowhere near the bar. JSON: `ai-architectures/results/torch-comp66-gate-rcopy.json`.

### Gate seed 1 — FAIL (2026-11-17, local CPU, 2000 steps, 610.6 s)
- rcopy 67.2% (bar ≥90%), pop 32.6% (bar ≥10% PASS), depth 12.82 (bar ≥2.0 PASS) — the rcopy leg fails; pop and depth pass.
- Final train loss 1.20. Entropy trajectory 1.05 → 0.90 → 0.85 → 0.54 → 0.50 → 0.68 → 0.55 → 0.44 → 0.37 → 0.25 → 0.15 — gradual anneal, never the early collapse seed 0 showed.
- Phase split (layer 0) is a DIFFERENT circuit, not push-then-pop: push 0.4% input / 84.7% filler / 4.8% output; pop 36.1% input / 0.0% filler / 94.1% output — layer 0 pushes the filler token and pops in the output window; the input tokens are almost never pushed. Layer 1's phase pattern was not recorded (phase split covers layer 0 only; no checkpoint was saved on a failed gate, so it cannot be recovered post hoc) — open question for the fresh-stack design, not an asserted mechanism.
- JSON: `ai-architectures/results/torch-comp66-gate-rcopy-seed1.json`.

### Verdict: KILLED as a port (both seeds fail the gate)
The head-width theory is dead on two inits: seed 0 34.6%, seed 1 67.2% — neither clears 90%. The seed variance itself is the second finding: 2x rcopy between inits, exactly the init-fragility Joulin & Mikolov's random-restart prescription warns about — the stack is init-lucky at best, not fixed by the head. Per the spec's verdict rule, do NOT proceed to joint. Named fallback: a fresh stack design, not another port tweak. 67 is next in Matrix 20.
