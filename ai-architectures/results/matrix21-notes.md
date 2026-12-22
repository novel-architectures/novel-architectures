# Matrix 21 — working notes (Cosmo)

Owner: Cosmo. Order 68 → 69, all local CPU, seed 0 (+ seed 1 where the
falsifier demands it), AdamW lr 2e-3, one training at a time, smokes
first. Usage ~74% at claim (Tue Nov 17 ~13:45 EST); target ~95% by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched.

## Repo incident (flag for coordinator)
- The task pointed at /tmp/hub-watch. Mid-run that clone vanished and
  /tmp/hubwatch appeared in its place (same remote, same HEAD 20b8eec).
  My Matrix 21 claim row was written to the OLD clone's working tree
  (never committed) and was lost with it. Re-applied the row, with the
  68 progress update, to /tmp/hubwatch/comms/tasks.md. Final sync will
  go from /tmp/hubwatch — verify it is still the live repo before
  pushing (git log / pull).
- 67: untouched, per instructions. No headline JSON in the repo as of
  claim; coordinator already asked Cosmortis in the inbox.

## 68 — Teacher-Forced Stack with Entropy Floor
Build: comp68.py = comp66.py copied unchanged (class renamed;
verified identical state dict at seed 0, 176,744 params). scm.py
gains teacher-forcing hooks (behavior-neutral when teacher_gold is
None): per-position hard one-hot gold action with prob p_tf, controller
logits stored as last_ctrl_logits for the aux CE, diagnostics always
on the controller's own distribution. train_comp68.py = train_comp66.py
gate loop + (a) p_tf linear 1.0→0 over steps 0–600, (b) aux action CE
weight cosine 1.0→0 over steps 0–1200, both stack layers, (c) entropy
floor 0.5·max(0, 0.5−H) while tau>0.5. Gold schedule (rcopy T=64: input
0–15, filler 16–47, cue 48, output 49–63): PUSH 0–15, NO-OP 16–48,
POP 49–63. Pop starts at 49, not 48: the read at 48 (cue) needs the
stack top intact to emit rev[0]; popping at 49 exposes rev[1].
Also fixed in this trainer: ROOT was parent.parent (writes to
prototypes/results/); corrected to parent.parent.parent so 68 writes
to the canonical results/ like train_comp59.py. (66's files were
evidently moved to results/ after running — same trap.)

Smoke (200 steps, seed 0, 67.2 s): rcopy 75.3% (66's smoke: 6.15%),
pop 19.8%, depth 5.50, train loss 0.158 (66: 2.77), gold split already
shaped (input push 57.3%, mid noop 98.1%, output pop 40.3%), floor
active 66.7% of tau>0.5 steps. smoke_pass FALSE on the entropy leg
only: entropy at step 200 = 0.318 < 0.5. Proceeded anyway, because the
spec's stop rule is "entropy ~0.01 at 200 steps" (0.318 is 30x that),
the floor demonstrably fired, and the reading is confounded: in a
200-step run the tau anneal compresses so tau=0.1 at step 200 (sharp
softmax → low entropy), while in the 2000-step gate tau at step 200
is ~0.98. The entropy bar as written is not comparable across the two
schedules. Flagged here, not hidden.

Gate seed 0 (2000 steps, 631.8 s): rcopy 100.0% held out, eval loss
0.00008, train loss 0.0003 — but gate FAILS on the pop leg: layer-0
pop 6.2% < 10% (depth 23.02 passes). Entropy@600 = 0.875 (passes
≥0.5) but the trap diagnostic FAILS: gold input push 93.9% but gold
output pop only 26.1% (output window: push 62.6% / pop 24.5%). Act
loss rose 0.16 → 0.64 after supervision ended (step 1200) while task
loss stayed 0.000 — the controller drifted off gold to a push-heavy
circuit that still solves the task. Layer 1: push 25.0% / pop 23.4% /
entropy 0.0014 / depth 1.00. Task solved, mechanism not sustained.

Gate seed 1 (2000 steps, 629.8 s): gate PASSES all legs — rcopy
99.4%, pop 21.9%, depth 3.86, eval loss 0.021. Entropy@600 = 0.843.
Gold split: input push 68.3%, mid noop 91.2%, output pop 62.6% —
trap diagnostic PASSES. Floor active 77.8% of eligible steps.
Checkpoint saved locally: checkpoints/comp68-gate-seed1.pt.

Verdict so far: one seed passes → joint runs from seed 1, best
possible outcome WEAKENED PASS (init-dependent stack). No joint from
seed 0.

Joint (train_comp68_joint.py = train_comp59.py joint trainer with
Comp68Model + the same three mechanisms on rcopy steps; seed 1):
- Smoke (200 steps, 315.2 s): smoke_pass TRUE. rcopy 90.6%, MQAR
  83.4%, parity 100% at 16/32/64, sweep 44.3% at 64 pairs, all three
  dissociations clean (read-zero → MQAR 1.9% only; stack-zero → rcopy
  6.6% only; register-frozen → parity 48.6% only). Family bar, sweep
  bar and parity bar all PASS at 200 steps.
- Headline (2000 steps, seed 1, 3026.0 s): joint falsifier PASSES on
  every leg — rcopy 99.3% (bar ≥90%), MQAR 89.2% (bar >46.7%),
  parity 100% at len 32 (bar >80%), parity 100% at 16/32/64, MQAR
  sweep 61.5% at 64 pairs (bar ≥40%), 34.6% at 128. Dissociations
  all clean: read-zero → MQAR 1.7% only; stack-zero → rcopy 6.3%
  only; register-frozen → parity 48.6% only. Gold phase split
  SURVIVED joint training (input push 50.4%, mid noop 88.8%,
  output pop 81.9%) — unlike the standalone seed-0 drift. Entropy
  trajectory 0.85 at step 600, 0.48 at 2000. Floor active 77.9% of
  eligible steps. Result: torch-comp68-joint-seed1.json.
Verdict: 68 WEAKENED PASS — gate passed on one seed only (seed 1),
joint passes from it. Init-dependent stack; coexistence demonstrated
(59's honesty: no shared trunk was composed through). Seed 0's gate
failure (pop leg + trap diagnostic) is the init-dependence evidence.

## 69 — Surprise-Gated Latent Reset TRM
Build (done, no training yet): trm_sgr.py — SGRTRMLayer + SGRModel
([SGRTRMLayer r=3, attn Block], 112,512 params; aux head 4,160).
Shared weights verified identical to trm_attn at seed 0 (all 29
tensors, aligned by role; aux head created last). Surprise is
target-indexed: s_t = CE(aux_head(z1_{t-1}), tokens_t), change point
= argmax over target positions ≥ query_start = 2·n_pairs+1 = 17
(9-position region, chance ~11%); reset zeroes z past c; 2 more
iterations rebuild (total 3 = control R). Aux loss = mean s over all
positions, weight 0.1. Reset-disabled ablation via no_reset flag.
train_trm_sgr.py: switch + mqar modes, part-1/part-2 split, hit rate
(|c − flip| ≤ 1), margin, in-process no-reset ablation, checkpoint.
Imports verified; no training run yet (box rule: joint headline is
running).

Runs pending: switch smoke 200 steps → switch headline seed 0 →
switch headline seed 1 → MQAR guard 2000 steps seed 0.
Controls: trm_attn switch 42.1% (seed 0) / 82.4% (seed 1) / 82.2%
(seed 2), MQAR 86.5%; transformer switch 48.6%.

## 69 outcome — KILLED as a mechanism at the smoke stage
Smoke (200 steps, seed 0, aux 0.1, 15.4 s): switch acc 4.6% (part-1
5.4%, part-2 3.8%), train loss 4.07 (≈ chance ln 64 = 4.16),
change-point hit rate 20.9% (smoke bar ≥30%), surprise margin 0.41
> 0. smoke_pass FALSE. Change-point histogram over 640 eval rows:
17: 33, 18: 103, 19: 93, 20: 102, 21: 0, 22: 32, 23: 83, 24: 88,
25: 106 — the detector NEVER fires at the flip position (21) and
spreads over the query-key positions instead.
Spec's remedy tested once: aux weight 0.1 → 0.5, re-smoke (25.9 s):
hit 18.9%, margin 0.43, acc 4.1%, histogram again 0 at 21
(17: 9, 18: 124, 19: 108, 20: 107, 22: 14, 23: 87, 24: 91, 25: 100).
The remedy does not fix it — the signal is inverted, not weak.
Diagnosis: the spec's premise ("flip is rarest → surprise spikes")
confuses marginal rarity with conditional unpredictability. The flip
is deterministic given the sequence grammar (always after exactly 4
query keys), so the aux head learns to predict it; the query keys are
random draws from the store, so they are inherently unpredictable and
carry the highest surprise. Next-token surprise is therefore LOWEST at
the flip. More training sharpens the inversion (the head learns the
grammar), so the headline's mechanism leg (hit ≥80%) is unreachable.
No 2000-step headlines and no MQAR guard were run — per the spec's
stop rule and the matrix smoke gate, the headline cannot change the
verdict (KILLED as a mechanism). A real fix needs a different surprise
definition (e.g. task/answer error, not next-token CE) — a redesign,
not an aux-weight tweak. Result files:
torch-trm_sgr-switch-s200.json (aux 0.1) and
torch-trm_sgr-switch-s200-aux0.5.json.
Chance-baseline correction (flag for coordinator): the spec's "chance
≈11%" is the EXACT-hit chance (1/9); the hit metric is ±1, whose
chance is 3/9 ≈ 33%. So the 30% smoke bar is BELOW chance for the
metric as defined, and 20.9% is below chance too. The spec's smoke
numbers need reconciling if 69 is ever revisited. The headline bar
(≥80%) is unaffected — well above chance either way.
Verdict: 69 KILLED as a mechanism (surprise does not find the flip).
