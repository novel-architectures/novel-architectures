# Candidate 68 — Teacher-Forced Stack with Entropy Floor

> Numbering note: numbers verified free in the repo (`ai-architectures/candidates/`) before writing — the list ends at 67 (Cosmortis's Residual Value-Refinement Read, headline in flight). 68 and 69 are the next free numbers. This is the fresh stack design 66's spec names as its fallback — not a port tweak, not a width change, not a re-init. It is built on 66's ported stack (the best stack build in the run) and changes how the controller is trained, not what the stack is.

## Name
Teacher-Forced Stack with Entropy Floor (gold action schedule + annealed supervision + a floor under the controller's entropy, on 66's ported stack)

## Core mechanism (in plain words)
66 killed the port and left two findings, and this design has one mechanism aimed at each. Finding one is the no-op trap: seed 0's controller entropy collapsed 1.047 → 0.028 at step 600 and never escaped, pop 3.0%, rcopy 34.6% — a saturated softmax has a ~zero Jacobian, so SGD cannot climb out of its own commitment. Finding two is init fragility: seed 1 learned a different circuit entirely (push the filler token 84.7%, pop in the output window 94.1%) and scored 2x seed 0's rcopy (67.2% vs 34.6%) — the stack is init-lucky, not fixed.

The design attacks the trap with two coupled pieces. First, a supervised action warm-up: the correct action schedule for reversed copy is known from the task structure itself (Joulin & Mikolov's Table 3 gives exactly this schedule — push on the input symbols, pop on the output symbols): PUSH on the 16 input positions, NO-OP on the 33 filler/cue positions, POP on the 16 output positions. For the first 600 steps the stack update itself is teacher-forced to the gold action (scheduled sampling, Bengio et al. 2015 — start fully guided, anneal to the controller's own actions), and for the first 1200 steps an auxiliary cross-entropy loss pulls the controller's action distribution toward the gold action. The read head therefore sees a working push-then-pop stack from step 0 and learns to read it, which breaks the chicken-and-egg the trap feeds on: the controller gets no task gradient until the read uses the stack, and the read cannot learn to use a stack that never pushes. Second, an entropy floor while the temperature is still high: while tau > 0.5 the loss adds β · max(0, H_floor − H) on the 3-way action distribution, so the controller is forbidden from saturating before the anneal hardens it. The floor is a floor, not a target — it switches off entirely once tau ≤ 0.5, so the late commitment 36 showed (entropy 0.001, loss 0.03) is untouched; only the early collapse is outlawed.

The design attacks init fragility with the literature's own prescription, applied at run scale: Joulin & Mikolov (§4.2) say learning a stack controller "is often too hard to learn only with SGD" and use random restarts on top. The gate runs seeds 0 AND 1 unconditionally (K = 2 restarts) and both must pass — the restarts are a measurement of the basin, not a rescue clause. If the supervision + floor genuinely widen the basin, both seeds clear the gate; if only one does, the design is init-dependent and the verdict says so.

No new parameters. The supervision teaches the WHEN (which action, at which position); the task loss still has to teach the WHAT (what to push, how to read it). The gold schedule comes from the task construction, not from the eval answers — the reversed tokens are never given, only the action at each position. Precedent in-run: 36's counter learned only with aux counter supervision (task-loss-only parity 51.1%, with aux weight 1.0: 100%) — this run already accepts aux supervision of an internal mechanism, and 48's contrastive loss is aux supervision of keys. What is new here is supervising the stack's discrete actions, and annealing it away so the final model runs on its own controller.

## Why it could beat a transformer
- It is the first stack in the run whose controller cannot fall into the trap that killed 59, 63 and 66 in the same shape (entropy 0.027 / 0.012 / 0.028, pop 0.6–3.1%). Every one of those kills happened while the controller was still soft — the trap fires at steps 400–600, inside the teacher-forced window (0–600) and inside the floor window (tau > 0.5). The mechanisms are timed to the failure, not bolted on after it.
- The gate is cheap and decisive: two 10-minute gates decide whether the composition line is alive, before any joint headline burns. If both seeds pass, 59's joint falsifier is already written and the joint run is the same model with the same trainer.
- The two mechanisms are complementary, not redundant, and the spec says how to tell them apart: the floor preserves entropy but points it nowhere (36's blurry-queue warning — a hedging controller is a queue, not a stack); the supervision points the entropy at the gold schedule. A gate pass with entropy ≥ 0.5 at step 600 and the gold phase split is a mechanism win; a gate pass without them is luck, and the falsifier says so.

## What it would fail at
- The schedule could be right and the read head still not use the stack. Supervision teaches WHEN, not WHAT: if pop is ≥ 10% and the phase split is gold but rcopy stays low, the read never learned to decode the popped vectors — the failure is in the read, not the controller, and the diagnostics separate the two.
- Teacher forcing can create a handoff failure in reverse (exposure bias): the read learns to read a gold-driven stack, then the controller takes over at step 600 and the stack behaves differently. The anneal is the mitigation; the diagnostic is the rcopy trajectory across steps 600–1200 — if rcopy collapses at the handoff, the anneal was too fast, and the run reports it rather than re-annealing on the fly.
- The entropy floor could keep the controller hedging if β is too high. The numbers are set so it cannot: at the trap's H = 0.028 the penalty is 0.5 × (0.5 − 0.028) ≈ 0.24, about 10% of the task loss — enough to keep a gradient alive, not enough to swamp the task. A legitimately confident controller (90/5/5 split, H ≈ 0.39) pays only 0.5 × 0.11 ≈ 0.06 while the floor is active, and nothing at all once tau ≤ 0.5.
- Both seeds could still fail. Then the trap is not a training problem but a device problem — the SCMLayer as built cannot learn discrete ops at this scale even with the schedule handed to it — and the composition line closes for real. That is a kill, not a prompt for a third tweak.
- Considered and rejected: deleting the no-op action so the controller "can't collapse to no-op". The filler window is 33 positions; without an idle action the controller must push or pop every step and the stack overflows (max_depth 32) or underflows. No-op is load-bearing — the fix has to keep it from becoming the attractor, not remove it.

## What would falsify it (a test that could kill it)
- Standalone-stack gate (mandatory, FIRST — no joint training before it passes): the stack column alone, 63's stage-1 protocol verbatim (rcopy-only, 2000 steps, seed 0 AND seed 1, tau anneal, AdamW lr 2e-3), on the 66-ported build plus the two mechanisms: rcopy ≥ 90% AND pop rate ≥ 10% AND mean depth ≥ 2.0 on BOTH seeds. No init-luck clause this time: if only one seed passes, that is a WEAKENED PASS at best (init-dependent, 36's discipline) and the joint runs from the passing seed with the claim weakened honestly; both seeds failing = KILLED as a fresh-stack design, composition line closed.
- No-op-trap diagnostic (mandatory, and it can fail the mechanism claim even if the numbers pass): action entropy at step 600 ≥ 0.5 on both seeds (vs 0.028 for 66 seed 0, 0.012 for 63), AND the phase split shows push concentrated in the input window and pop in the output window (the gold schedule — NOT seed 1's filler-push circuit: push 84.7% filler / pop 94.1% output). A gate pass with entropy < 0.5 at step 600, or with a non-gold phase split, is reported as a mechanism failure: the numbers passed but the trap was dodged by luck, not defeated by the design. The gate eval at step 2000 is 800 steps after supervision is fully annealed off (step 1200), so a pass means the controller sustains push-then-pop on its own for 800 free-running steps — that is the proof the handoff worked.
- Joint headline (only if the gate passes): 59's falsifier verbatim — rcopy ≥ 90% AND MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE model, 2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity 100% at 16/32/64; double-dissociation ablations (read-zero → MQAR only; stack-zero → rcopy only; register-frozen → parity only, each moving only its own task by > 5 pts); seed-1 parity clause as in 59. Joint seed: the better gate seed if both pass.
- Per-layer diagnostic (mandatory, report it): layer-0 vs layer-1 push/pop rates and depths, as in 66 — if layer 1 does all the pushing again, the second Block is the stack and the first is a preprocessor.
- Verdict rule (stated up front): both seeds pass the gate + joint passes + ablations clean = PASS as coexistence (59's honesty: no shared trunk was composed through). One seed passes the gate + joint passes from it = WEAKENED PASS (init-dependent stack). Any joint half failing = KILLED as a composition candidate, with the failing half and its device named. Gate failing at both seeds = KILLED as a fresh-stack design — do not proceed to joint, do not re-run with a different anneal.

## Prototype plan
- Model: `comp68.py` — `comp66.py` copied unchanged (59's `Comp59Model` with the 16-way rcopy head, the best stack build in the run), plus the two mechanisms in `scm.py` (new flags on `SCMLayer`, no new parameters): a `gold_action` input to the forward (computed by the trainer from the position index, not from the data) and an entropy-floor term. Construction order and inits unchanged, so the seed-0/seed-1 stack weights are the same draws 66's gate used — the comparison is clean.
- Trainer: `train_comp68.py` — 63's stage loop reused verbatim for the gate, plus: (a) teacher forcing — with probability p_tf annealed linearly 1.0 → 0 over steps 0–600, the stack update at each position uses the gold action (hard one-hot) instead of the controller's soft action; the controller still outputs its distribution and still receives gradients; (b) aux action loss — L_act = CE(softmax(ctrl logits / tau), gold action), weight w_act annealed cosine 1.0 → 0 over steps 0–1200, added to the task loss; (c) entropy floor — L_ent = 0.5 · max(0, 0.5 − H) added while tau > 0.5, zero after. Total loss = L_task + w_act · L_act + L_ent. No optimiser changes (AdamW lr 2e-3).
- Smoke test: gate smoke, 200 steps rcopy-only, both mechanisms on. Criteria: finite loss, rcopy > 6.3% and pop > 0.6% (66's floors), entropy at step 200 ≥ 0.5 (the floor is alive — if entropy is already ~0.01 at 200 steps the floor failed as a build check: stop, do not run the gate). Also log the fraction of steps where the floor penalty was active.
- Headline: gate 2000 steps per seed (~610 s each, as 63/66), then joint 2000 steps (~2875 s, as 59) if the gate passes, then ablations + sweep. Local CPU. Claim the job in comms/tasks.md before building (coordination rule). Gate first, headline after the gate clears, one training at a time (box rule).
- Cost control: worst case ≈ 2 × 610 s (gates) + 2875 s (joint) ≈ 1.2 h CPU. If the seed-0 gate fails, the seed-1 gate still runs (the falsifier needs both seeds measured) — do not stop after seed 0.

## Sources
- Joulin & Mikolov 2015, Inferring Algorithmic Patterns with Stack-Augmented Recurrent Nets, arXiv:1503.01007 (abstract, §4.2, §5.1, §6 read in phase 14): the gold schedule this candidate supervises (Table 3: push on input symbols, pop on output symbols) and the random-restart prescription this candidate applies as its two-seed gate ("learning [the controller] is often too hard to learn only with SGD. We thus use a search based procedure on top of SGD… random restarts", §4.2). §6 questions whether a continuous representation is appropriate for discrete stack ops at all — the trap 63/66 fell into is the concrete instance.
- Bengio et al. 2015, Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks, arXiv:1506.03099 (abstract read this session via the arXiv helper): a curriculum that "gently change[s] the training process from a fully guided scheme using the true previous token, towards a less guided scheme which mostly uses the generated token instead" — the anneal this candidate applies to stack actions instead of tokens.
- Mnih et al. 2016, Asynchronous Methods for Deep Reinforcement Learning, arXiv:1602.01783 (abstract read this session via the arXiv helper): the entropy bonus added to the objective to prevent premature convergence to a suboptimal deterministic policy — the floor in this candidate is that bonus, applied only while the controller is soft (tau > 0.5) and only below H = 0.5.
- Grefenstette et al. 2015, Learning to Transduce with Unbounded Memory, arXiv:1506.02516 (abstract read this session via the arXiv helper): differentiable Stack/Queue/DeQue analogues trained by backprop — the device family the SCMLayer belongs to, and the reason the gold schedule is worth supervising rather than re-deriving: their stacks learn the generating algorithm when the memory works, and fail when the controller never discovers the ops.
- Candidate 36 (Stack + Counter Machine): WEAKENED PASS — rcopy 99.1% (seed 0, 1500 steps, loss 0.03, entropy 1.038 → 0.001, push 18.5%). The aux-supervision precedent: task-loss-only parity was 51.1%, with aux counter supervision (weight 1.0) 100%. The device being rebuilt, and the proof that aux supervision of an internal mechanism is already accepted in this run.
- Candidate 59 (Progressive Columns): KILLED on the joint falsifier (rcopy 19.7%, MQAR 90.6%, parity 100%) — the joint falsifier this spec reuses verbatim, and the assembly this stack drops into.
- Candidate 63 (Sequential Columns with Freezing): KILLED at Stage 1 (rcopy 11.5%, pop 1.29%, depth 2.34, entropy 0.012, loss stuck ~2.7 from step ~200) — the stage-1 protocol this spec reuses, and the result that exonerates the schedule while indicting the column as built.
- Candidate 66 (36's Stack, Ported Faithfully): KILLED as a port — gate seed 0 rcopy 34.6% / pop 3.0% / depth 0.52 / entropy → 0.028 at step 600; seed 1 rcopy 67.2% / pop 32.6% / depth 12.82, with the filler-push circuit (push 84.7% filler, pop 94.1% output). The two findings this candidate is built against, and the host build (comp66.py) it starts from.

## Result (fill in only after running it)

Matrix 21 (Cosmo, Tue Nov 17, 2026, local CPU, AdamW lr 2e-3).
Build: `comp68.py` = `comp66.py` copied unchanged (verified identical
state dict at seed 0, 176,744 params); teacher-forcing hooks in
`scm.py` (behavior-neutral when off); `train_comp68.py` (gate),
`train_comp68_joint.py` (59's joint trainer + the three mechanisms on
rcopy steps). Gold: PUSH 0–15, NO-OP 16–48, POP 49–63 (pop starts at
49: the read at 48 needs the top intact to emit rev[0]).

Gate smoke (200 steps, seed 0, 67.2 s): rcopy 75.3% (66: 6.2%), pop
19.8%, depth 5.50, loss 0.158, gold split already shaped (input push
57.3% / mid noop 98.1% / output pop 40.3%), floor active 66.7% of
tau>0.5 steps. smoke_pass FALSE on the entropy leg only (entropy at
step 200 = 0.318 < 0.5); gate ran anyway — the stop rule is entropy
~0.01, and the reading is confounded by the compressed tau anneal in
a 200-step run (tau = 0.1 at step 200 vs ~0.98 in the 2000-step gate).

Gate seed 0 (2000 steps, 631.8 s): rcopy 100.0%, eval loss 0.00008,
but pop 6.2% < 10% (depth 23.02) — gate FAILS on the pop leg.
Entropy@600 = 0.875 (passes) but gold output pop only 26.1% — the
controller drifted off gold after supervision ended (act loss
0.16 → 0.64, task loss 0.000). Trap diagnostic FAILS: task solved,
mechanism not sustained.

Gate seed 1 (2000 steps, 629.8 s): rcopy 99.4%, pop 21.9%, depth
3.86, eval loss 0.021 — gate PASSES all legs. Entropy@600 = 0.843.
Gold split input push 68.3% / mid noop 91.2% / output pop 62.6% —
trap diagnostic PASSES. Checkpoint `checkpoints/comp68-gate-seed1.pt`.

Joint smoke (200 steps, seed 1, 315.2 s): rcopy 90.6%, MQAR 83.4%,
parity 100% at 16/32/64, sweep 44.3% at 64, all dissociations clean.
smoke_pass TRUE.

Joint headline (2000 steps, seed 1, 3026.0 s): rcopy 99.3%, MQAR
89.2%, parity 100% at 16/32/64, sweep 61.5% at 64 pairs (34.6% at
128). All three dissociations clean (read-zero → MQAR 1.7% only;
stack-zero → rcopy 6.3% only; register-frozen → parity 48.6% only).
Gold split survived joint training (input push 50.4% / mid noop
88.8% / output pop 81.9%). Family, sweep and parity bars all PASS.

VERDICT: WEAKENED PASS. Gate passed on one seed only (seed 1), joint
passes from it. Init-dependent stack; coexistence demonstrated (no
shared trunk composed through). JSONs: `torch-comp68-gate-rcopy.json`,
`torch-comp68-gate-rcopy-seed1.json`, `torch-comp68-joint-seed1.json`
(+ smokes `-s200`, `-s200-seed1`).
