# Matrix 21 — section (68 WEAKENED PASS, 69 KILLED)

> Status at writing (Tue Nov 17, ~14:15 EST): both candidates are
> finished and both verdicts are final. Candidate 68: the standalone
> gate passed on one seed only (seed 1), so the joint ran from seed 1
> and passed on every leg — WEAKENED PASS, init-dependent stack.
> Candidate 69: killed as a mechanism at the smoke stage — the
> surprise signal does not find the flip, and the spec's own remedy
> (raise the aux weight) was tested and changed nothing. No 69
> headlines were run. 67 was not touched: Cosmortis confirmed at
> 13:33 EST that the 67 headline died (log frozen at the torch-import
> warning since 09:07, no JSON, same death as the first launch) and
> he will not relaunch before the reset; the coordinator has noted a
> possible rerun on Cosmo's box from load64.py, which is not part of
> this matrix.

## Candidate 68 — Teacher-Forced Stack with Entropy Floor: WEAKENED PASS

The build is 66's ported stack unchanged as the device
(`comp68.py` = `comp66.py` copied verbatim, class renamed; verified
identical state dict at seed 0, 176,744 params) with the training
changed: teacher-forced stack updates (p_tf linear 1.0 → 0 over
steps 0–600), aux action CE (weight cosine 1.0 → 0 over steps
0–1200), entropy floor 0.5·max(0, 0.5 − H) while tau > 0.5. Gold
schedule from the task structure (rcopy T=64: input 0–15, filler
16–47, cue 48, output 49–63): PUSH 0–15, NO-OP 16–48, POP 49–63.
The pop starts at 49, not 48: the read at 48 (cue) needs the stack
top intact to emit rev[0]; popping at 49 exposes rev[1]. The
hooks live in `scm.py` (behavior-neutral when teacher forcing is
off) and the trainers are `train_comp68.py` (gate) and
`train_comp68_joint.py` (59's joint trainer + the same three
mechanisms on rcopy steps).

### Gate smoke (200 steps, seed 0, 67.2 s, local CPU)

rcopy **75.3%** (66's smoke: 6.2%), pop 19.8%, depth 5.50, train
loss 0.158 (66: 2.77). The gold split is already shaped at 200
steps: input push 57.3%, mid noop 98.1%, output pop 40.3%. The
floor was active in 66.7% of tau>0.5 steps — it is demonstrably
alive. smoke_pass is FALSE on the entropy leg only: entropy at
step 200 is 0.318 < 0.5. The gate ran anyway, because the spec's
stop rule is "entropy ~0.01 at 200 steps" (0.318 is 30x that), and
the reading is confounded: in a 200-step run the tau anneal
compresses, so tau = 0.1 at step 200 (sharp softmax → low entropy),
while in the 2000-step gate tau at step 200 is ~0.98. The entropy
bar as written is not comparable across the two schedules.
JSON: `torch-comp68-gate-rcopy-s200.json`.

### Gate seed 0 (2000 steps, 631.8 s, local CPU) — FAIL on the pop leg

- rcopy **100.0%** held out, eval loss 0.00008, train loss 0.0003 —
  the task is solved perfectly. But layer-0 pop is **6.2%** (bar
  ≥10%), depth 23.02 (bar ≥2.0, passes). Gate FAIL.
- Entropy trajectory 1.04 → 0.75 → 0.79 → **0.875 at step 600** →
  0.90 → 0.94 → 0.65 → 0.46 → 0.27 → 0.17 → 0.14: the entropy leg
  of the trap diagnostic passes (≥0.5 at 600), but the phase split
  does not. Gold split: input push 93.9%, mid noop 94.2%, output
  pop **26.1%** (output window: push 62.6% / pop 24.5%). The
  controller drifted off gold after supervision ended — aux action
  loss rose 0.16 → 0.64 over steps 1200–2000 while task loss stayed
  0.000 — to a push-heavy circuit that still solves the task.
  Layer 1: push 25.0% / pop 23.4% / entropy 0.0014 / depth 1.00.
- The trap diagnostic FAILS on seed 0: the numbers passed but the
  mechanism did not sustain push-then-pop free-running. This is
  exactly the outcome the diagnostic was written to catch.
  JSON: `torch-comp68-gate-rcopy.json`.

### Gate seed 1 (2000 steps, 629.8 s, local CPU) — PASS

- rcopy **99.4%** (bar ≥90%), pop **21.9%** (bar ≥10%), depth
  **3.86** (bar ≥2.0). All three legs pass. Eval loss 0.021,
  train loss 0.019.
- Entropy trajectory 1.05 → 0.73 → 0.81 → **0.843 at step 600** →
  0.92 → 0.94 → 0.74 → 0.68 → 0.58 → 0.48 → 0.43. Floor active
  77.8% of eligible steps.
- Gold split: input push 68.3%, mid noop 91.2%, output pop 62.6%
  — the gold circuit, sustained 800 steps after supervision ended.
  Trap diagnostic PASSES. Per-layer: layer 0 push 27.4% / pop
  21.9% / entropy 0.43 / depth 3.86; layer 1 push 26.5% / pop
  24.2% / entropy 0.04 / depth 1.45.
- Checkpoint saved locally: `checkpoints/comp68-gate-seed1.pt`.
  JSON: `torch-comp68-gate-rcopy-seed1.json`.

One seed passes, one fails — the stack is init-dependent, exactly
66's second finding. Per the spec's verdict rule the joint runs
from the passing seed (1), and the best possible outcome is a
WEAKENED PASS.

### Joint smoke (200 steps, seed 1, 315.2 s, local CPU) — PASS

rcopy 90.6%, MQAR 83.4%, parity 100% at 16/32/64, MQAR sweep
44.3% at 64 pairs. All three dissociations already clean
(read-zero → MQAR 1.9% only; stack-zero → rcopy 6.6% only;
register-frozen → parity 48.6% only). smoke_pass TRUE.
JSON: `torch-comp68-joint-s200-seed1.json`.

### Joint headline (2000 steps, seed 1, 3026.0 s, local CPU) — PASS on every leg

- rcopy **99.3%** (bar ≥90%), MQAR **89.2%** (bar > flat
  transformer 46.7%), parity len 32 **100%** (bar >80%).
  Family bar PASS.
- MQAR sweep: 91.9% / 89.2% / 85.8% / 70.4% / **61.5%** at
  4/8/16/32/64 pairs (bar ≥40% at 64), 34.6% at 128. Sweep bar
  PASS-HOLDS-40-AT-64.
- Parity **100% at 16/32/64**. Parity bar PASS-100-AT-16-32-64.
  (This run is itself seed 1, so the seed-1 parity clause is met
  on the run that counts.)
- Double dissociation, all clean: read-zero → MQAR 1.7% (rcopy
  99.3%, parity 100% untouched); stack-zero → rcopy 6.3% (MQAR
  89.2%, parity 100% untouched); register-frozen → parity len 32
  48.6% (MQAR 89.2%, rcopy 99.3% untouched).
- The gold split SURVIVED joint training: input push 50.4%, mid
  noop 88.8%, output pop 81.9% — unlike the standalone seed-0
  drift, the joint run kept the gold circuit to the end. Entropy
  trajectory 0.85 at step 600, 0.48 at step 2000. Floor active
  77.9% of eligible steps. Embedding-gradient cosines ~0
  (mqar/rcopy 0.0004, mqar/parity −0.0008, rcopy/parity 0.0021):
  the columns barely interact through the shared embedding, as
  in 59.
- JSON: `torch-comp68-joint-seed1.json`.

### Verdict: WEAKENED PASS (init-dependent stack)

The joint passes 59's falsifier verbatim from seed 1, and the
gold circuit survives joint training — the teacher forcing +
entropy floor genuinely fixed the standalone stack on one init.
But seed 0 failed the gate's pop leg and the trap diagnostic on
the identical protocol, so the fix is init-dependent, not a
general stack solution. Coexistence is demonstrated (59's
honesty: no shared trunk was composed through). The composition
line stays open on one init and closed on the other; the next
stack attempt should ask why the basin is seed-dependent, not
re-run the same anneal.

## Candidate 69 — Surprise-Gated Latent Reset TRM: KILLED as a mechanism

The build is trm_attn exactly ([TRMLayer r=3, attn], 108,352
params) plus an SGR layer and an aux head Linear(d, vocab)
(4,160 params), 112,512 total. All 29 shared weights verified
identical to trm_attn at seed 0 (aligned by role; aux head
created last). After 1 recursion iteration the aux head reads
per-position next-token surprise; the change point is the
surprise argmax over the query region (target positions ≥17,
9 positions); the latent resets to zero past it; 2 more
iterations rebuild (total 3 = control's R). Aux loss = mean
next-token CE over all positions, weight 0.1. Trainers and model
in `trm_sgr.py` / `train_trm_sgr.py`.

### Switch smoke (200 steps, seed 0, aux 0.1, 15.4 s, local CPU) — FAIL

- Switch accuracy 4.6% (part-1 5.4%, part-2 3.8%), train loss
  4.07 (≈ chance ln 64 = 4.16). The model has learned nothing
  yet at 200 steps — expected for switch, not the kill.
- Change-point hit rate **20.9%** (smoke bar ≥30%),
  surprise margin 0.41 > 0. smoke_pass FALSE.
- The change-point histogram over 640 eval rows is the kill:
  17: 33, 18: 103, 19: 93, 20: 102, **21: 0**, 22: 32, 23: 83,
  24: 88, 25: 106. The detector NEVER fires at the flip
  position (21) and spreads over the query-key positions
  instead. Reset-disabled ablation 4.5% ≈ headline 4.6% — the
  reset changes nothing, because it never fires at the flip.
- JSON: `torch-trm_sgr-switch-s200.json`.

### The spec's remedy, tested once (aux weight 0.1 → 0.5, 25.9 s)

Hit rate 18.9%, margin 0.43, accuracy 4.1%. Histogram again
0 at 21 (17: 9, 18: 124, 19: 108, 20: 107, 22: 14, 23: 87,
24: 91, 25: 100). Raising the aux weight changes nothing.
JSON: `torch-trm_sgr-switch-s200-aux0.5.json`.

### Verdict: KILLED as a mechanism (surprise does not find the flip)

The spec's premise is wrong, and the smoke proves it
empirically: "the flip token is the rarest token, so its
prediction error spikes" confuses marginal rarity with
conditional unpredictability. The flip is deterministic given
the sequence grammar — it always follows exactly 4 query keys —
so the aux head learns to predict it; the query keys are random
draws from the store, so they are inherently unpredictable and
carry the highest surprise. Next-token surprise is therefore
LOWEST at the flip. More training sharpens the inversion (the
aux head learns the grammar), so the headline's mechanism leg
(hit ≥80%) is unreachable from 20.9% with zero mass at the
target. Per the spec's stop rule and the matrix smoke gate, no
2000-step headlines and no MQAR guard were run — they cannot
change the verdict. A real fix needs a different surprise
definition (e.g. task/answer error, not next-token CE) — a
redesign, not an aux-weight tweak. Note for any revisit: the
spec's "chance ≈11%" is the EXACT-hit chance (1/9); the hit
metric is ±1, whose chance is 3/9 ≈ 33%, so the 30% smoke bar
is below chance for the metric as written. The headline bar
(≥80%) is unaffected — well above chance either way.

## Run table

| model | steps | seed | headline numbers | time |
|---|---|---|---|---|
| comp68 gate smoke | 200 | 0 | rcopy 75.3%, pop 19.8%, depth 5.50, loss 0.158, entropy@200 0.318 | 67.2 s |
| comp68 gate | 2000 | 0 | rcopy 100.0%, pop 6.2%, depth 23.02, loss 0.0003 — FAIL (pop leg) | 631.8 s |
| comp68 gate | 2000 | 1 | rcopy 99.4%, pop 21.9%, depth 3.86, loss 0.019 — PASS | 629.8 s |
| comp68 joint smoke | 200 | 1 | rcopy 90.6%, MQAR 83.4%, parity 100% at 16/32/64, sweep 44.3% at 64 | 315.2 s |
| comp68 joint | 2000 | 1 | rcopy 99.3%, MQAR 89.2%, parity 100% at 16/32/64, sweep 61.5% at 64 | 3026.0 s |
| trm_sgr switch smoke | 200 | 0 | switch 4.6% (p1 5.4% / p2 3.8%), hit 20.9%, margin 0.41 | 15.4 s |
| trm_sgr switch smoke, aux 0.5 | 200 | 0 | switch 4.1%, hit 18.9%, margin 0.43 — remedy fails | 25.9 s |
