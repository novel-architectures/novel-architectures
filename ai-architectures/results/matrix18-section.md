# Matrix 18 — Phase-12 results (Mon Nov 16, 2026)

DRAFT — updated as runs land. Coordinator merges into final-report.md
§ Phase 12 later. Do NOT edit final-report.md or notes.md from this matrix.

Matrix 18 runs the phase-12 candidates in order — 58 (two-hop
value-refined read), 59 (progressive columns), 57 (per-slot read
RMC), 54b (orthogonal key + train at load) — all locally on CPU,
seed 0 throughout unless noted, AdamW lr 2e-3. Usage 53% at start
(60% Mon ~22:58 EST, when Thomas LIFTED the cap: new target
~95% by Wed Nov 18 4 PM EST, ~5% spare, stop heavy work by
6:40 PM, reset 6:48 PM; 1B additional tokens 0%, untouched).
One training at a time, foreground only.
The claim row was written in comms/tasks.md
FIRST (commit 7e45bf4) before any build. 53 not run (Cosmortis's,
headline landed); trm_ttt char-LM 6000 d=128 not re-run (done on
Kaggle, ppl 2.04, Phase A closed). 54b was verified open before
claiming by searching for result JSONs (`*load54*tp64*` /
`*54b*`) — that search came back empty, but it missed the
54 spec's Result section, which records matrix 17's tp64 run
in prose (its JSON was never committed). The Kaggle tp64 run
and the CPU tp64 run below are therefore re-runs of a finished
variant, caught only when the candidate file was re-read to
fill in its Result section; the CPU run was stopped as soon as
the note was found, and the matrix-18 item is the mixed-loads
{8,64} variant. See the 54b section for the full correction.

Box note: the box is slower this matrix than in matrix 17 (load
average ~2.5 during the 58 smokes vs ~0.5 before). 52a's smoke
took 217s in matrix 17; the same-shape hops=1 control smoke took
347s of training here (1.74 s/step vs ~1.09). Step costs below
are reported as measured, not compared across matrices.

## Step 0 — the 58 build (two-hop read on the ported 52/53 trainer)

`load58.py` + `train_load58.py`, copied from matrix 17's verified
`train_load56.py` (same trainer, same seed, one flag flipped).
Hop 1 is 52's read unchanged; hop 2 re-reads the same store with
the same tied Q/K/V projections after the MemN2N query update
q2 = q1 + hop_proj(o1), where hop_proj is a learned val_dim→
key_dim linear initialised to identity when the dims match
(key_dim = val_dim = 16), so the plain sum q2 = q1 + o1 is the
starting point, not a silent change. One flag `--hops {1,2}`
(default 2), one flag `--val-dim` (default 16; 32 for 58b).
Per-hop diagnostics in the result JSON: hop-1/hop-2 accuracy,
hit rate and margin at 8/64/128 pairs on the same trained
weights (hop-1 numbers by forcing eval_hops=1), the deltas, and
the hit−accuracy gap. Params 98,116 vs 52's 97,604 (+512, the
two hop_proj matrices) — within a few percent, as the spec
requires.

BUG FIX during the smokes: `_eval_margin` picked the all-None
`_scores_hop2` list on hops=1 models, so the hops=1 smoke JSON
reports margin64/margin128 as 0.0. The accuracy and hit numbers
in that JSON are unaffected (they use different code paths), and
the smoke's hit8/accuracy gates passed cleanly — but the 0.0
margins in `torch-load58-mqar-s200-lam0.0-hops1-tp64.json` are a
bug artifact, not a measurement. Fixed before any headline;
no smoke was re-run for it (the smoke's verdict fields are
accuracy/hit, not margin).

## 58 smokes (200 steps, train-pairs 64, lam 0.0)

| | 58a (hops=2) | hops=1 control (same code) | 52a smoke (matrix 17) |
|---|---|---|---|
| MQAR (8 pairs) | 60.7% | **84.4%** | 80.5% |
| Sweep 4/8/16/32/64/128 | 66.8 / 60.7 / 51.2 / 38.1 / 24.3 / 12.8% | 88.8 / 84.4 / 76.7 / 64.5 / 47.0 / 25.8% | 83.8 / 80.5 / 75.8 / 64.4 / 48.1 / 26.3% |
| Hit 8 / 64 / 128 | 66.6% / 42.6% / 33.9% | 94.6% / 74.3% / 61.3% | 91.3% / 73.5% / 60.8% |
| Margin 64 / 128 | −3.326 / −5.283 | 0.0 / 0.0 (bug, see above) | +0.400 / +0.091 |
| Final train loss | 3.08 | 2.00 | 1.97 |
| Train seconds | 830.4 (4.15 s/step) | 347.1 (1.74 s/step) | ~217 total |
| Read ablation | 1.9% (chance) | 2.0% (chance) | 1.2% |
| smoke_pass | **False** (hit8 66.6% < 90%, margin128 −5.28 < −0.5) | **True** | True |

Source files: `results/torch-load58-mqar-s200-lam0.0-tp64.json`,
`results/torch-load58-mqar-s200-lam0.0-hops1-tp64.json`.

The hops=1 control reproduces 52a on the 58 code path — slightly
better, in fact (MQAR 84.4% vs 80.5%, hit8 94.6% vs 91.3%, train
loss 2.00 vs 1.97). The port is verified; nothing about the build
is broken. The two-hop model is the problem: at 200 steps it is
far behind its own control on every number (MQAR −23.7 pts, hit8
−28 pts, margin128 −5.28 vs +0.09), and its train loss (3.08 vs
2.00) says it is much less trained at the same step count — the
second hop makes the model harder to train, not just slower to
evaluate (4.15 s/step vs 1.74).

The per-hop diagnostic is the sharpest part, and it is negative
at smoke scale. On the same trained two-hop weights:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc | Hop-1 hit | Hop-2 hit | Δhit |
|---|---|---|---|---|---|---|
| 8 | 62.8% | 60.7% | −2.1 pts | 70.8% | 66.6% | −4.2 pts |
| 64 | 25.8% | 24.3% | −1.5 pts | 44.6% | 42.6% | −2.1 pts |
| 128 | 13.2% | 12.8% | −0.4 pts | 33.9% | 33.9% | +0.0 pts |

Hop 2 is below hop 1 on accuracy at every load and below-or-flat
on hit rate — the update is amplifying first-hop errors, exactly
the failure mode the spec's smoke clause names ("report it before
burning the headline"). The gap diagnostic is wide at smoke
(hit128 − acc128 = 21.1 pts), but so is 52a's at smoke (25 pts),
so the gap alone says nothing yet. What says something is that
hop 2 does not move hit at all at 128 (+0.0 pts) while accuracy
falls: the second hop re-scores the same store and returns a
worse answer from the same ranking. That is not a readout win
in embryo; it is a readout loss.

Decision (recorded, per the spec's smoke clause and the run's
discipline): the headline runs anyway. A 200-step smoke does not
kill in this run — 56a's smoke failed hit8 (82.2%) and its
headline ran; 53a's smoke failed hit8 (87.5%) and its headline
landed at 89.1% / 40.4% at 128. The train-loss gap (3.08 vs 2.00)
leaves open that the two-hop model is undertained at 200 steps
rather than structurally worse, and only the 2000-step headline
can tell those apart. But the smoke sets the bar for what the
headline must show: hop 2 must reverse a deficit that exists at
smoke, not merely extend a lead. If the headline repeats the
smoke shape (hop-2 ≤ hop-1), the second hop is decoration that
costs training speed, and the verdict is KILLED on its own
diagnosis.

## 58a headline (2000 steps, hops=2, train-pairs 64) — KILLED

| | 58a headline | Bar | 52a (control) |
|---|---|---|---|
| MQAR (8 pairs) | **82.1%** | ≥90.35% | 90.35% |
| Sweep 4/8/16/32/64/128 | 88.8 / 82.1 / 73.5 / 59.7 / **44.7** / **22.9%** | ≥61.5% at 64, ≥40.4% at 128 | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) |
| Hit 8 / 64 / 128 | 54.1% / 37.6% / 32.0% | — | 96.3% / 68.8% / 63.7% (d=128) |
| Margin 8 / 64 / 128 | +36.09 / +2.79 / −2.58 | — | +1.537 / +0.453 / +0.231 (d=128) |
| Read ablation | 1.3% (chance — read load-bearing) | — | 1.7% |
| Final train loss | 1.47 (52a smoke: 1.97 at 200 steps) | — | — |
| Train seconds | 3333.3 (1.67 s/step — box freed up vs the smoke) | — | — |

Source file: `results/torch-load58-mqar-lam0.0-tp64.json`
(2000 steps, 98,116 params).

All three headline halves fail: MQAR 82.1% < 90.35%, 64-pair
44.7% < 61.5%, 128-pair 22.9% < 40.4%. The collapse did not
move up a load — it moved DOWN: 58a at 2000 steps is worse at
every load than 52a, and worse than 53a's 40.4% at 128 by 17.5
pts. The second hop did not buy what doubling the training load
bought; it cost 8 pts of MQAR against the model it was added to.

The mechanism diagnostic is flat, exactly as the smoke
predicted — the headline did not reverse the smoke shape:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc (bar ≥+5) | Hop-1 hit | Hop-2 hit | Δhit (bar ±5) |
|---|---|---|---|---|---|---|
| 8 | 84.0% | 82.1% | −1.9 pts | 54.2% | 54.1% | −0.1 pts |
| 64 | 41.7% | 44.7% | +3.0 pts | 39.2% | 37.6% | −1.6 pts |
| 128 | 22.9% | 22.9% | −0.0 pts | 31.5% | 32.0% | +0.5 pts |

At 128 pairs hop-2 accuracy minus hop-1 accuracy is −0.03 pts
against the +5 bar, with hit flat (+0.47 pts) — the second hop
re-scores the same store and returns the same answer. The
readout-vs-ranking mechanism claim is dead on its own
diagnostic, not just on the headline. At 64 pairs the +3.0 pt
accuracy gain is below the +5 bar and comes with hit DOWN
1.6 pts — the opposite of a readout win (better answers from
the same ranking would keep hit flat; here the ranking got
slightly worse while accuracy rose slightly, i.e. noise around
a flat mechanism).

Two more things the headline says. First, the gap diagnostic
"passes" (hit128 − acc128 = 9.1 pts ≤ 15) only because both
sides collapsed: hit128 is 32.0% against 52-at-d128's 63.7% —
there is no ranking left to convert, so the gap narrowed by
losing the ranking, not by fixing the readout. Second, the
read itself degraded under two-hop training: support drifted
from 7.85 to 5.75 over training (eval support 5.04 vs expected
6.88 — the `FLAG-SUPPORT-DRIFT` falsifier), and hit8 is 54.1%
against the control's 94.6% at smoke. The second hop does not
merely add nothing; training through it damages the first
hop's ranking. The margin8 of +36 (against +1.5 for 52-at-d128)
with hit8 at 54% says the scores are extremely peaked when the
true key is on top and wrong the rest of the time — a
winner-take-all read that has stopped ranking.

**Verdict: 58a KILLED** — joint headline fails on all three
halves, and the readout-vs-ranking diagnostic fails (Δacc128
−0.03 pts vs +5). The value side as attacked here (a second
hop over the same store) is dead: it adds nothing at 200 steps
and costs 8 pts of MQAR at 2000. The 53+58 combination
(two-hop read trained at 128 pairs) is NOT the matrix-19 lead
— there is nothing to combine. The named follow-ups if the
value side is revisited are the Mahalanobis/whitened read and
the hard top-1 read, not a third hop.

## Hops=1 control headline (2000 steps, same code) — PASS as a 52a rerun

| | Control headline | 52a (Kaggle) | 58a headline |
|---|---|---|---|
| MQAR (8 pairs) | **90.9%** | 90.35% | 82.1% |
| Sweep 4/8/16/32/64/128 | 92.4 / 90.9 / 86.2 / 71.4 / **61.7** / **34.3%** | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) | 88.8 / 82.1 / 73.5 / 59.7 / 44.7 / 22.9% |
| Hit 8 / 64 / 128 | 96.4% / 68.6% / 62.7% | 96.3% / 68.8% | 54.1% / 37.6% / 32.0% |
| Margin 8 / 64 / 128 | +1.629 / +0.446 / +0.219 | +0.437 at 64 | +36.09 / +2.79 / −2.58 |
| Read ablation | 1.7% (chance) | 1.7% | 1.3% |
| Train seconds | 2272.9 (1.14 s/step) | — | 3333.3 |

Source file: `results/torch-load58-mqar-lam0.0-hops1-tp64.json`
(2000 steps, 98,116 params; margins real this time — the
smoke's 0.0 margin bug is fixed).

The control reproduces 52a on the 58 code path to within a
point on every number (MQAR 90.9% vs 90.35%, sweep 61.7% vs
61.5% at 64, hit64 68.6% vs 68.8%, margin64 +0.446 vs +0.437).
The build is clean; 58a's failure is the second hop, not the
port. 58a vs this control: MQAR −8.8 pts, 64-pair −17.0 pts,
128-pair −11.4 pts — the spec's "58a must beat the control by
≥5 pts at 128" bar fails by 16.4 pts in the wrong direction.
**Candidate 58's two-hop idea is KILLED; 58b (value-capacity
attribution) still runs.**

## 58b — value-capacity attribution (val_dim 32, hops=1) — GPU headline landed, CPU re-run deciding

Kaggle GPU (charlesblob/arch-matrix18-58b, Tesla T4, TF32 off,
device cuda, kernel wall ~42 min, train 1611.4s):

| | 58b GPU | Bar | Control CPU (val_dim 16) |
|---|---|---|---|
| MQAR (8 pairs) | **89.4%** | ≥90.35% | 90.9% |
| Sweep 4/8/16/32/64/128 | 93.4 / 89.4 / 84.1 / 71.6 / **63.0** / **35.9%** | ≥61.5% at 64, ≥40.4% at 128 | 92.4 / 90.9 / 86.2 / 71.4 / 61.7 / 34.3% |
| Hit 8 / 64 / 128 | 95.7% / 70.7% / 64.9% | — | 96.4% / 68.6% / 62.7% |
| Margin 64 / 128 | +0.493 / +0.234 | — | +0.446 / +0.219 |
| Read ablation | 1.4% (chance) | — | 1.7% |
| Params | 119,108 (vs 98,116) | — | 98,116 |

Source files: `results/torch-load58-mqar-lam0.0-vd32-hops1-tp64-gpu.json`
(GPU; the in-kernel 30-step smoke is
`torch-load58-mqar-s30-lam0.0-vd32-hops1-tp64-gpu.json`:
loss 3.99, MQAR 27.7% — smoke gate passed).

On GPU numbers alone 58b fails two headline halves — but both
are within 5 pts of their bars (MQAR −0.95 pts, 128-pair −4.5
pts), and the coordinator's Kaggle rule says exactly that case
gets decided on CPU. So no verdict yet: the CPU re-run (same
command, device cpu) is running now and decides it. What the
GPU numbers already say is that widening the values buys
nothing large: 58b-GPU vs the val_dim-16 control is MQAR
−1.5 pts, sweep64 +1.3 pts, 128-pair +1.6 pts — all within
noise. If the CPU re-run confirms that shape, value capacity
is the same trap as key capacity (56a), and the value side as
attacked here (width and refinement both) is closed.

## 58b CPU deciding run (2000 steps, val_dim 32, hops=1) — KILLED, value side closed

| | 58b CPU | 58b GPU | Bar | Control CPU (val_dim 16) |
|---|---|---|---|---|
| MQAR (8 pairs) | **89.2%** | 89.4% | ≥90.35% | 90.9% |
| Sweep 4/8/16/32/64/128 | 93.2 / 89.2 / 84.3 / 71.9 / **63.2** / **35.6%** | 93.4 / 89.4 / 84.1 / 71.6 / 63.0 / 35.9% | ≥61.5% at 64, ≥40.4% at 128 | 92.4 / 90.9 / 86.2 / 71.4 / 61.7 / 34.3% |
| Hit 8 / 64 / 128 | 95.7% / 70.4% / 64.1% | 95.7% / 70.7% / 64.9% | — | 96.4% / 68.6% / 62.7% |
| Margin 64 / 128 | +0.487 / +0.234 | +0.493 / +0.234 | — | +0.446 / +0.219 |
| Read ablation | 1.3% (chance) | 1.4% | — | 1.7% |
| Train seconds | 2367.0 (1.18 s/step) | 1611.4 (GPU) | — | 2272.9 |

Source file: `results/torch-load58-mqar-lam0.0-vd32-hops1-tp64.json`
(2000 steps, 119,108 params, device cpu).

The CPU run confirms the GPU numbers to within 0.2 pts on
every headline number (MQAR 89.24% vs 89.39%, sweep64 63.2%
vs 63.0%, 128-pair 35.6% vs 35.9%) — the close call is
decided, and the decision is FAIL: MQAR misses by 1.11 pts
and the 128-pair number misses by 4.8 pts. The 64-pair half
passes (63.2% ≥ 61.5%), but the headline is conjunctive.

The attribution is now clean. Value capacity (val_dim 16 →
32) vs the control: MQAR −1.7 pts, sweep64 +1.5 pts, 128-pair
+1.3 pts, hit64 +1.8 pts, margin64 +0.04 — the same shape as
56a on the key side (margin up, accuracy down-or-flat). Width
on the value side buys a point of ranking and loses nearly
two points of answers. **58b KILLED as a headline
candidate; the value side as attacked here (refinement 58a
and capacity 58b both) is dead.** No standard chain (headline
failed, per spec). Candidate 58 overall: **KILLED**.

Side note for the Kaggle record: the GPU-vs-CPU agreement
here (≤0.2 pts on all three headline numbers, TF32 off) says
the GPU numbers were trustworthy for this model — the close
call still went to CPU per the rule, and CPU agreed.

## 59 — Progressive Columns — smoke PASS, headline next

Joint 200 steps (`results/torch-comp59-joint-s200.json`, 286.8s
train, 1.43 s/step, 179,864 params):

| | Smoke (200 steps) | Bar |
|---|---|---|
| Parity 16/32/64 | **100 / 100 / 100%** | 100% at 16/32/64 |
| MQAR (8 pairs) | **79.5%** | >46.7% |
| MQAR sweep 4/8/16/32/64/128 | 89.0 / 79.5 / 75.3 / 60.1 / 42.1 / 23.0% | ≥40% at 64 |
| rcopy | **6.3%** | ≥90% |
| Embedding cosines (mqar-rcopy / mqar-parity / rcopy-parity) | 0.0016 / −0.0028 / −0.0054 | ~0.1 flag |
| Stack depth / push / pop / action entropy | 4.17 / 6.9% / 0.6% / 0.19 | depth > 0 |
| Counter flip rates len32 | 0.472 / 0.228 / 0.107 / 0.045 / 0.014 / 0.0 | bit0 ~0.5 |
| Read ablation → MQAR | 1.4% (chance) | — |
| Register-frozen → parity len32 | 48.6% (chance) | — |
| Stack-zero → rcopy | 6.2% (no movement) | — |
| smoke_pass | **True** | — |

Two of the three columns are already alive at smoke: the
counter holds parity at 100% on all three lengths under joint
training (flip rates halve per bit — a real counter), and the
recall column holds MQAR 79.5% with a 42.1% sweep at 64. The
embedding is not an interference site (cosines ~0.00 on all
three pairs). The reversal column is the open question: rcopy
is 6.3% at smoke, the stack pushes (6.9%) but almost never
pops (0.6%), and the stack-zero ablation moves nothing (6.3%
→ 6.2%) — the stack is not doing the reversal yet. That is a
smoke-scale unknown, not a kill: the smoke criteria pass, and
only the headline can say whether the stack learns to pop.
Dissociation at smoke: read true, register true, stack false
(the stack ablation cannot move a number the stack is not
yet producing).

## 59 headline (2000 steps, joint) — KILLED on rcopy

| | Headline | Bar | 49 doubled (comparison) |
|---|---|---|---|
| Parity 16/32/64 | **100 / 100 / 100%** | 100% at 16/32/64 | 100 / 100 / 100% |
| MQAR (8 pairs) | **90.6%** | >46.7% | 67.5% |
| MQAR sweep 4/8/16/32/64/128 | 93.0 / 90.6 / 86.3 / 72.5 / **61.9** / 35.3% | ≥40% at 64 | 73.0 / 67.5 / 33.0 / 8.2 / 2.4% (to 64) |
| rcopy | **19.7%** | ≥90% | 65.5% |
| Embedding cosines (mr / mp / rp) | −0.0001 / −0.0019 / −0.0007 | ~0.1 flag | 0.0002 (one pair) |
| Stack depth / push / pop / action entropy | 0.86 / 4.4% / 3.1% / 0.027 | depth > 0 | depth 26.2 (44) |
| Counter flip rates len32 | 0.473 / 0.230 / 0.109 / 0.047 / 0.016 / 0.0 | bit0 ~0.5 | — |
| Read ablation → MQAR / rcopy / parity | 1.6% / 19.7% / 100% | own task only | — |
| Stack-zero → MQAR / rcopy / parity | 90.6% / 6.4% / 100% | own task only | — |
| Register-frozen → MQAR / rcopy / parity | 90.6% / 19.7% / 48.6% | own task only | — |
| Double dissociation | **read ✓ / stack ✓ / register ✓** | all three clean | never produced |
| Final train losses (mqar / rcopy / parity) | 0.98 / 2.46 / 0.20 | — | — |
| Train seconds | 2875.3 (1.44 s/step) | — | — |

Source file: `results/torch-comp59-joint.json` (2000 steps,
179,864 params). One runtime restart SIGTERMed the first
headline attempt ~12.5 min in; the missing run was resumed
(full re-run, no checkpoint exists) and no finished run was
repeated.

**Verdict: 59 KILLED** on the joint falsifier — rcopy 19.7%
misses the 90% bar by 70 pts. But this is the strongest
composition partial in the run: the first model to hold MQAR
above 90% (90.6%, sweep 61.9% at 64 — the recall column kept
52's load robustness under joint training, where 49's doubled
variant collapsed to 2.4% at 64) AND parity at 100% on all
three lengths in one model. And the double dissociation is
clean on all three ablations — the first time any composition
candidate has produced it: each device moves only its own
task. The columns ARE independent; separation worked exactly
as designed. What failed is the reversal device itself under
joint training: the stack went quiet (mean depth 4.17 at smoke
→ 0.86 at headline, action entropy 0.027 — the controller
committed to mostly no-op, pop rate 3.1%), and rcopy loss
stuck at 2.46 from step ~1700. The stack never learned to
pop. That names the failure precisely: not interference (the
embedding cosines are ~0.00, the ablations are clean), not
depth (the recall column is full-depth 52), but the stack
device under joint training. The follow-up is sequential
column training with freezing (true Progressive Networks),
not another architecture — stated, not run here.

Seed-1 parity clause: NOT run. The clause modulates PASS vs
WEAKENED PASS ("must clear 80% for a clean PASS"); a clean
PASS is already impossible because rcopy failed, so a seed-1
joint run (~50 min) cannot change the KILLED verdict. No
standard chain (headline failed, per spec).

## 57 — Per-Slot Read RMC — KILLED (both variants, all three halves)

### Smokes (200 steps)

| | 57a (λ=1.0) | 57b (λ=0) | 51 smoke (λ=1.0) |
|---|---|---|---|
| MQAR (8 pairs) | 5.7% | 5.5% | ~4.5% |
| Sweep 4/8/16/32/64 | 9.7 / 5.7 / 3.4 / 2.8 / 2.2% | 9.4 / 5.5 / 3.5 / 2.9 / 2.2% | — |
| Slot cosine | −0.004 | 0.851 | 0.98 |
| Read entropy | 2.85 bits | 2.98 bits | — (mean read) |
| Input gate | 0.48 | 0.50 | — |
| Read ablation | 5.4% | 5.4% | — |
| smoke_pass | True | True | — |

Source files: `results/torch-rmc_psr-mqar-s200-lam1.0.json`,
`results/torch-rmc_psr-mqar-s200-lam0.0.json`. Both smokes
pass their gates, but both show the read barely selecting at
smoke (2.85 / 2.98 bits vs 3.0 uniform — nearly a mean in
disguise). The headline decides whether it learns to select.

### 57a headline: MQAR 2000 (λ=1.0) + multihop 2000 — KILLED

| | 57a MQAR | 57a multihop | 51 (control) |
|---|---|---|---|
| Accuracy | **7.2%** (bar >46.7%) | **DIVERGED — NaN, 1.5%** (bar >40%) | MQAR 10.3%, 2-hop 9.0% |
| Sweep 4/8/16/32/64 | 10.7 / 7.2 / 5.4 / 3.6 / 2.9% | — | — |
| Slot cosine | **0.002** (bar <0.5) | NaN | 0.012 |
| Read entropy | **0.86 bits** (selective) | NaN | — |
| Input gate / forget gate | 0.36 / 0.52 | NaN | ~0.00 / 1.00 |
| Slot norm | 5.24 | NaN (2249 at step ~1000) | — |
| Read ablation | 6.2% | 1.5% | — |
| No-interaction ablation | 7.1% | 1.5% | — |
| Train seconds | 539.2 | 460.1 | — |

Source files: `results/torch-rmc_psr-mqar-lam1.0.json`,
`results/torch-rmc_psr-multihop-lam1.0.json`.

This is the sharpest kill in the matrix, because every
diagnostic 51 said was the failure is FIXED and the model
still fails. The read learned to select (entropy 2.85 bits
at smoke → 0.86 bits at headline). The slots stayed diverse
(cosine 0.002). The gates stayed open (input 0.36, forget
0.52 — 51's gates closed to ~0/1.0 and froze the slots).
The slots hold content (norm 5.24, growing through
training). And MQAR is 7.2% — worse than 51's 10.3% and
miles below the flat transformer's 46.7%. The read ablation
(6.2% vs 7.2%) and the no-interaction ablation (7.1% vs
7.2%) both say the read and the interaction are doing
almost nothing at headline scale, even though the read
selects. The spec's predicted failure mode is the verdict:
**the write is the failure**. Diverse slots that the read
can select, holding content the task cannot use — 51's
probe said every slot attends ~74% to the input row, and
nothing in 57 changed the write. The follow-up is distinct
per-slot writes (the notebook idea from 46/51), not another
read. The multihop half diverges exactly like 46/51's: clean
for ~1000 steps (cosine ~0, norms ~3), then slot norm jumps
to 2249 in one 50-step interval and the loss goes NaN — a
genuine divergence, same signature, not a harness bug.

### 57b attribution: MQAR 2000 (λ=0) — KILLED, penalty hurts

| | 57b (λ=0) | 57a (λ=1.0) | 51 λ=0 control |
|---|---|---|---|
| MQAR | **12.4%** | 7.2% | 12.5% |
| Sweep 4/8/16/32/64 | 17.1 / 12.4 / 8.0 / 4.6 / 3.0% | 10.7 / 7.2 / 5.4 / 3.6 / 2.9% | — |
| Slot cosine | 0.885 (collapsed) | 0.002 | 0.985 |
| Read entropy | 2.36 bits | 0.86 bits | — |
| Slot norm | 19.7 (exploded) | 5.24 | — |
| Read ablation | 6.9% | 6.2% | — |
| Train seconds | 489.4 | 539.2 | — |

Source file: `results/torch-rmc_psr-mqar-lam0.0.json`.
57b (12.4%) beats 57a (7.2%) and reproduces 51's λ=0
control almost exactly (12.5%) — so the read alone, without
the penalty, is no better than the mean read without the
penalty, and the penalty itself costs 5 pts. The penalty
does NOT earn its keep: it buys diversity (cosine 0.885 →
0.002) and selectivity (2.36 → 0.86 bits) and loses accuracy
(12.4% → 7.2%). **Verdict: 57 KILLED** — both variants
fail, both headline halves fail (MQAR and 2-hop), and the
no-interaction ablation confirms the interaction is
decoration (7.1% vs 7.2%). No standard chain (headline
failed, per spec). The RMC line (46/51/57) is now three
kills deep on the same shape: the write path never learns
to put retrievable content in the slots.

## 54b — Orthogonal Key + Train at Load — mixed loads {8,64} (headline running)

### Variant correction — read this before the numbers

Matrix 18's 54b is the **mixed-loads {8,64}** variant, NOT
tp64. The tp64 variant already ran in matrix 17 and was
KILLED there (MQAR 89.0%, sweep 60.5% at 64 — recorded in
the 54 spec's Result section; its JSON
`torch-load54-mqar-lam0.0-lo1.0-tp64.json` was never
committed to the repo, which is why the phase-12 search for
result JSONs came back empty and why this matrix's claim
row was written as tp64). The spec carries an explicit
note: "Matrix 18's row lists a 54b with MIXED LOADS
{8,64} — a different variant, still open; do not re-run
tp64." That note was found only when the candidate file
was re-read to fill in its Result section, after the
Kaggle tp64 run below had already been pushed. The tp64
work is therefore reported here as what it is — an
independent replication of matrix 17's tp64 kill — and
the matrix-18 item is the mixed-loads run.

### tp64 replication on Kaggle GPU (not the matrix-18 item)

Kernel `charlesblob/arch-matrix18-54b`, Tesla T4, TF32 off,
torch 2.11.0+cu130, device cuda, 30-step GPU smoke then
2000-step headline (tp64, lam 0.0, lam_orth 1.0, seed 0,
lr 2e-3). Wall ~47 min, train 1510.0 s.

| | 54b tp64 GPU (matrix 18) | 54b tp64 CPU (matrix 17) | 52a (control) |
|---|---|---|---|
| MQAR | **88.9%** (bar ≥90.35%) | 89.0% | 90.35% |
| Sweep 4/8/16/32/64/128 | 91.1 / 88.9 / 84.6 / 70.0 / **60.7** / 34.2% | 91.6 / 89.0 / 84.9 / 70.1 / **60.5** / 34.0% | 61.5% at 64 |
| Hit 8/64/128 | 95.5 / 68.2 / 62.6% | 95.3 / 68.6 / 62.5% | 68.8% at 64 |
| Margin 8/64/128 | +1.488 / +0.407 / +0.174 | +0.412 / +0.200 | +0.437 at 64 |
| orth_fro | 2.724 → 0.021 | 2.724 → 0.018 | — |
| Read ablation | 1.9% | 1.7% | — |

Source files: `results/torch-load56-mqar-lam0.0-lo1.0-tp64-gpu.json`
(+ s30 smoke `-gpu.json`). GPU smoke: MQAR 22.1%, loss
4.31, 24.3 s. The GPU numbers replicate matrix 17's CPU
tp64 to within 0.1–0.2 pts on every headline number — the
tp64 kill is confirmed on two devices, and geometry does
not stack on load. A CPU deciding run of tp64 was launched
and then STOPPED ~12 min in once the spec note was found:
re-running a finished variant is explicitly forbidden by
the brief, and a third tp64 measurement adds nothing.

### 54b mixed loads {8,64} — the matrix-18 item

`train_load56.py --train-pairs-list 8 64` cycles the load
per step (8-pair batch, 64-pair batch, alternating; the
flag is 53's port, kept in the trainer). λ_orth 1.0, lam
0.0, seed 0, lr 2e-3, local CPU.

Smoke (200 steps, 119.9 s): MQAR 83.2%, sweep 87.5 / 83.2
/ 71.6 / 57.1 / 39.4 / 21.9%, hit8 93.2%, margin64 +1.41,
margin128 +0.16 (positive — tp64's smoke margins were
negative), orth_fro 2.72 → 0.10, smoke_pass TRUE.
Source file: `results/torch-load56-mqar-s200-lam0.0-lo1.0-mix8-64.json`.

Headline (2000 steps, local CPU, 1204.9 s): MQAR **94.0%**
(bar ≥ 90.35% — PASSES), sweep 94.9 / 94.0 / 83.8 / 71.0 /
**58.6** / 33.4% (bar ≥ 66.5% at 64 — FAILS by 7.9 pts),
hit 96.6 / 68.2 / 62.2%, margin +1.688 / +0.362 / +0.158,
orth_fro 2.724 → 0.024, read ablation 1.8%, train loss 0.74.
Dense sweep at 64 is 53.2% (sparse 58.6% beats dense).
Source file: `results/torch-load56-mqar-lam0.0-lo1.0-mix8-64.json`.

**VERDICT: 54b KILLED, and with it candidate 54 as a whole.**
Mixed loads split the difference and land below both bars:
MQAR at 8 pairs is higher than tp64's (94.0% vs 89.0%) but
the 64-pair sweep is lower (58.6% vs 60.5%) — the 8-pair
batches pull the model toward the easy load, and the
geometry does not rescue the hard one. The mechanism test
fails too: orth_fro fell (0.024) but margin64 (+0.362) does
not beat 52a's +0.437 — and tp64's margin64 (+0.412 GPU,
+0.407 matrix-17 CPU) also sits below 52a's +0.437. Neither
variant beats the control's margin. Geometry + load-matching,
in either load schedule, does not stack on 52a. No standard
chain (headline failed).

## 57 build (done, code only — no training yet)

`rmc57.py` + `train_rmc57.py`, copied from 51's `rmc.py` /
`train_rmc_div.py`. The read swap is one line: `h + M.mean`
becomes a per-slot content-addressed read (q = W_q h_t, K/V from
slots, softmax over 8 slots) when `--read perslot` (default);
`--read mean` reproduces 51 exactly. Same param count in both
modes (125,376 — the read projections exist in both, unused in
mean mode). New diagnostics: mean per-query read-attention
entropy in bits (uniform over 8 slots = 3 bits) and the
read-zero ablation. Smoke criteria per the 57 spec (cosine gate
only at λ > 0; read entropy < 3 bits).

## 59 build (done, code only — no training yet)

`comp59.py` + `train_comp59.py`, assembled from existing code,
no new device: recall column = 52's exact model minus its
embedding (2 Blocks of TwoHopReadLayer, hops=1) + vocab head;
reversal column = 36's stack as built in 36 (2 Blocks of
SCMLayer) + vocab head; parity column = 40's BinCountLayer fed
from the shared embedding (tokens passed) + LSB-only parity
head, zero-init. Total 179,864 params (52 alone: 97,604) — the
spec's stated cost, not a matched-params build. Trainer follows
49's paired-batch loop extended to three tasks (MQAR tp64 +
rcopy + parity per step): three backward passes, embedding gets
the sum of the three gradients, each column gets only its own.
Embedding-gradient cosines reported for all three task pairs.
Double-dissociation ablations in the result JSON (read-zero /
stack-zero / register-frozen via `set_ablate(register=True)` —
the register frozen at zero, not the frozen-gate diagnostic,
which would force the gate open and keep counting).
