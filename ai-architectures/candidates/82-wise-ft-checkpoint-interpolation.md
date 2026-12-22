# Candidate 82 — WiSE-FT Checkpoint Interpolation (evaluate single points on the segment between the good mid-training checkpoint and the drifted final)

> Numbering note: numbers verified free in the local list (`candidates/`)
> before writing — the list ends at 78. This is the cheapest test in the
> phase (~15 minutes of evals if the checkpoint exists) and it runs FIRST
> in the post-reset plan on cost alone. It tests the hypothesis 76's
> ablation directly motivates and 76 itself could not test.

## Name
WiSE-FT Checkpoint Interpolation (θ(α) = (1−α)·θ_600 + α·θ_final,
evaluated on the 68 gate at α ∈ {0, 0.25, 0.5, 0.75, 1.0} — a single
interpolated point, not an average over the trajectory)

## Core mechanism (in plain words)
76's ablation is the whole premise: the EMA gold pop PEAKS at 38.2% at
step 600, then collapses to 1.0% while rcopy stays 98.5% — the averaged
weights pass through a good region mid-training and then leave it. The
trajectory VISITS a good region. 76 tested whether the AVERAGE over the
trajectory stays in it (no — averaging blurs the circuit out of
existence; seed-1 EMA rcopy 71.82% vs raw 99.41%). This candidate asks
a different question: is there a SINGLE POINT on the segment between
the good checkpoint (θ_600, end of teacher forcing, gold pop ~38–62%)
and the drifted final (θ_final, pop 6.2% / 3.9%) that passes the gate?

The difference from 76 is the operation, and the operation is the whole
claim: an average over a trajectory mixes weights from many circuits
(the controller wanders between circuits as it drifts); a single
interpolated point is one set of weights on a straight line between two
known points. Linear mode connectivity (Frankle et al. 2020,
arXiv:1912.05671, OpenAlex 300 citations) says checkpoints along a
trajectory are often linearly connected — no loss barrier on the
segment. WiSE-FT (Wortsman et al. 2022, "Robust fine-tuning of
zero-shot models", CVPR 2022, OpenAlex 1,155 citations) says
interpolating between two weights can beat both endpoints. If the
segment from θ_600 to θ_final passes through a gate-passing region, a
mid-α point should find it. If no α passes, the good region is not on
the segment — the basin was entered before 600, or the good region is
off the line — and the segment hypothesis dies with it.

No training. The gate is EVALUATED (not trained) at each interpolated
point: load θ_600 and θ_final, form θ(α), run the rcopy eval, record
rcopy / pop / depth / probe / gold split. The only training involved
is a gate re-run IF the step-600 checkpoint does not already exist
(see Prototype plan).

## Why it could beat a transformer
- It is the cheapest test in the phase that can close the run's #1 open
  problem. If a mid-α point passes the gate on seed 0, the composition
  stack becomes seed-robust by a PROCEDURE (evaluate the interpolated
  weights) with no new mechanism, no new supervision, and no retraining
  — and the joint runs from those weights under 59's falsifier. The
  cost is minutes of evals against ~650 s per gate seed for every other
  stack candidate.
- It is the hypothesis 76's own numbers motivate, tested in the form
  76 could not test. 76's EMA-from-600 and EMA-from-0 BOTH fail seed 0,
  so the verdict was "the basin is entered before averaging can help,
  or averaging cannot help at all" — but averaging was never the right
  test of "the trajectory passes through a good region". A single point
  on the segment is. The per-α gate table separates the two readings:
  if α=0 passes (θ_600 itself) and α=1 fails (θ_final), the good region
  is at the START of the segment and the drift is purely late — the
  follow-up is to stop training at 600, or to anchor to θ_600 (L2-SP).
  If a mid-α passes and both endpoints fail, the segment crosses a good
  region neither endpoint is in — the WiSE-FT shape, and the most
  informative outcome. If no α passes, the segment hypothesis is dead
  and the L2-SP / cross-seed-soup follow-ups die with it (both train
  toward or average over the same region).
- Its failure is cheap and decisive. Five evals, ~15 minutes, and the
  answer is a table, not a training run. A fail costs nothing and
  sharpens the diagnosis for 79/80/81/83 (the basin is entered before
  600, or off-segment) before any of them burns a gate run.

## What it would fail at
- The step-600 checkpoint might not exist. 76's kill-test checkpoints
  (`comp76-gate-step1000.pt` / `step1500.pt`) were pruned by the
  coordinator; the matrix-24 76 run's periodic checkpoints are pruned
  to the 2 newest by the helper, and the `theta_600` in 76's checkpoint
  `extra` lives in those files. The FIRST step of this candidate is a
  2-minute check of `checkpoints/` (see Prototype plan). If no usable
  checkpoint exists, the candidate needs one 68-gate re-run with
  `--ckpt-interval 100` (~650 s) to capture step 600 — still the
  cheapest stack candidate, but no longer eval-only. Do not burn the
  re-run before checking.
- The good region might be at θ_600 but θ_600 might not pass the gate
  as a final model. θ_600 is mid-training: teacher forcing just ended,
  the controller has never free-run for long, and its task loss is not
  yet 0.000. α=0 is therefore expected to score BELOW the gate bars on
  rcopy (it is an unfinished model) — the α sweep is the test, not
  α=0 alone. If α=0 fails on rcopy but a mid-α passes, that is the
  WiSE-FT shape and it counts. If α=0 passes outright, the answer is
  even simpler (stop training at 600) — record it as such.
- Interpolation could cross a loss barrier. Linear mode connectivity
  holds for checkpoints along a trajectory in large models; at toy
  scale with a drifting controller, the segment may cross a high-loss
  region (rcopy collapses at mid-α and recovers at neither end). The
  per-α loss table catches this: report eval loss at each α alongside
  the gate numbers. A barrier (loss high at mid-α, low at both ends)
  is itself a finding — it says the drift is a discrete circuit change,
  not a continuous slide, and the follow-up is 79 (hard execution makes
  the circuit change discrete by construction).
- The seed-1 guard needs a seed-1 θ_600 too. Only the seed-1 FINAL
  checkpoint is saved (`checkpoints/comp68-gate-seed1.pt`); no seed-1
  θ_600 exists. The seed-1 guard therefore needs a seed-1 gate re-run
  with `--ckpt-interval 100` (~650 s) — run ONLY if seed 0 finds a
  passing α. Do not burn it speculatively.

## What would falsify it (a test that could kill it)
- Checkpoint check (mandatory, FIRST, 2 min): look in `checkpoints/`
  for (a) a comp76 gate checkpoint whose `extra` carries `theta_600`,
  or (b) a comp68/comp70 gate periodic checkpoint at step 500 or 600.
  (θ_500 is an acceptable substitute for θ_600 — teacher forcing ends
  at 600, so step 500 is still inside the supervised period and close
  to the good region; the spec says so explicitly so the runner does
  not burn a re-run over a 100-step difference.) If one exists, the
  candidate is eval-only. If none exists, run ONE 68-gate re-run,
  seed 0, 2000 steps, `--ckpt-interval 100`, and take the step-600
  file. θ_final is the matrix-24 clean run's final weights (reproduced
  by the re-run itself if one was needed).
- Interpolation evals, seed 0 (mandatory): θ(α) for α ∈ {0, 0.25, 0.5,
  0.75, 1.0}, each evaluated on the 68 gate (rcopy, 2000-step eval
  protocol — free-running, no teacher forcing): rcopy ≥ 90% AND pop
  ≥ 10% AND depth ≥ 2.0 AND probe act loss ≤ 0.30 AND gold split
  output pop ≥ 40%. All five legs must hold at SOME α. α=1.0 is the
  known-failing endpoint (rcopy 100.0%, pop 6.2%, probe 0.668 raw) —
  it must reproduce approximately, as a sanity check that the eval
  path is correct; if α=1.0 does NOT reproduce the matrix-24 numbers,
  the eval is broken — fix it, do not claim a pass.
- Per-α table (mandatory, report it): rcopy, pop, depth, probe, gold
  split, eval loss at each α. The shape of the table IS the verdict:
  mid-α pass with both endpoints failing = WiSE-FT shape (clean PASS);
  α=0 pass only = stop-at-600 shape (PASS with the simpler reading —
  the fix is early stopping, not interpolation, and the verdict says
  so); no α passing = KILLED (the segment does not cross a good
  region).
- Seed-1 guard (only if seed 0 finds a passing α): seed-1 gate re-run
  with `--ckpt-interval 100` if no seed-1 θ_600 exists, then the same
  α sweep on seed 1. The passing α (same value as seed 0, not
  re-tuned) must pass all five legs on seed 1 too. If the SAME α
  passes both seeds = PASS (the fix is seed-robust). If seed 0 passes
  at α=0.5 and seed 1 passes only at a DIFFERENT α = WEAKENED PASS
  (the segment helps, but the α is init-dependent — the fix is a
  procedure with a tuning knob, not a robust point). If no α passes
  on seed 1 = WEAKENED PASS (seed-0-only fix, same status as 68/70).
- Loss-barrier diagnostic (mandatory, report it): eval loss at each α.
  If loss is high at mid-α and low at both ends, the segment crosses a
  barrier — record it; the drift is a discrete circuit change, and the
  follow-up is 79, not more interpolation.
- Verdict rule (stated up front): some α passes all five legs on BOTH
  seeds at the SAME α = PASS (the stack is seed-robust by checkpoint
  interpolation — the init-fragility line closes, and the joint runs
  from the interpolated seed-0 weights under 59's falsifier). Same-α
  pass on seed 0 only = WEAKENED PASS. Different-α passes =
  WEAKENED PASS (init-dependent α). No α passing = KILLED (the good
  region is not on the segment; L2-SP and the cross-seed soup die
  with it).
- Joint headline (only if the interpolation passes on seed 0): 59's
  falsifier verbatim from the interpolated seed-0 weights — rcopy
  ≥ 90% AND MQAR > flat transformer 46.7% AND parity len 32 > 80% in
  ONE model, 2000 joint steps; MQAR sweep ≥ 40% at 64 pairs; parity
  100% at 16/32/64; double-dissociation ablations clean. The joint
  EVALUATES the interpolated weights (the interpolation is a procedure
  applied to trained weights, not a training method — the joint itself
  trains normally from the passing init, then the same α is applied to
  its final weights; if the joint's own segment does not pass, the
  verdict is WEAKENED PASS on the gate half only, stated as such).

## Prototype plan
- Model: `comp68.py` unchanged. No new model code at all. The only new
  code is an eval script: load two checkpoints, form θ(α), load into
  the model, run the gate eval (rcopy + probe + gold split). Reuse the
  68 gate trainer's eval path — do not write a new eval.
- Step 1 (2 min, before anything else): `ls checkpoints/` and inspect
  `extra` keys (theta_600) of any comp76 gate checkpoint, or look for a
  step-500/600 periodic file. Record what exists in the result JSON.
- Step 2 (only if Step 1 finds nothing): ONE 68-gate re-run, seed 0,
  2000 steps, `--ckpt-interval 100`, on the already-wired
  `train_comp68.py` (+ `--resume` if a partial checkpoint exists).
  ~650 s. Take the step-600 periodic file as θ_600 and the run's final
  weights as θ_final.
- Step 3: interpolation evals at α ∈ {0, 0.25, 0.5, 0.75, 1.0} on seed
  0 (~60–120 s each — eval only). Then, only if seed 0 finds a passing
  α, the seed-1 guard (re-run + sweep, ~650 s + evals).
- Cost control: best case ≈ 0.25 h (evals only); worst case ≈ 0.45 h
  (gate re-run) + 0.25 h (seed-1 guard) ≈ 0.7 h. Local CPU. Claim the
  job in comms/tasks.md before building (coordination rule). Evals
  first, re-runs only if the checkpoint is gone.

## Sources
- Wortsman et al. 2022, Robust fine-tuning of zero-shot models, CVPR
  2022 (OpenAlex, 1,155 citations): WiSE-FT — interpolating fine-tuned
  and zero-shot weights improves robustness with no inference cost.
  The interpolation precedent.
- Frankle et al. 2020, Linear Mode Connectivity and the Lottery Ticket
  Hypothesis, arXiv:1912.05671 (OpenAlex, 300 citations): checkpoints
  along a trajectory are often linearly connected — no loss barrier on
  the segment. The connectivity precedent.
- Izmailov et al. 2018, Averaging Weights Leads to Wider Optima and
  Better Generalization, arXiv:1803.05407 (OpenAlex, 2,118 citations):
  SWA — the averaging precedent 76 tested and killed; 82 differs by
  operation (single interpolated point, not a trajectory average) and
  the spec states the difference as the claim.
- Candidate 76 (SWA / EMA Stack Gate): KILLED (matrix 24) — the
  ablation that motivates this candidate (EMA gold pop peaks 38.2% at
  step 600, then collapses to 1.0% while rcopy stays 98.5%) and the
  finding it inherits (averaging blurs the circuit; a single point
  might not).
- Candidate 68 (Teacher-Forced Stack with Entropy Floor): WEAKENED
  PASS — θ_600 is the end of its teacher-forcing anneal, and the
  seed-0 failure (rcopy 100.0%, pop 6.2%, depth 23.02) is the
  endpoint this candidate interpolates away from.

## Result (fill in only after running it)

**Verdict: KILLED (matrix 25, Nov 18–19, 2026).** No α passes all five
legs; the segment hypothesis is dead, and with it L2-SP and the
cross-seed soup (survey §5 decision chain).

Per-α gate table (seed 0, eval tau 0.1, θ_final = step-1900 periodic
— 100 steps short of the true final weights, trainer saves finals
only on a gate pass):

| α | rcopy | pop | depth | probe | gold out-pop | eval loss |
|---|-------|-----|-------|-------|--------------|-----------|
| 0.00 | 97.12% | 0.01% | 29.83 | 1.3942 | 0.01% | 0.2321 |
| 0.25 | 99.37% | 0.19% | 29.68 | 1.2414 | 0.78% | 0.0615 |
| 0.50 | 99.51% | 2.73% | 26.72 | 0.9520 | 11.61% | 0.0493 |
| 0.75 | 99.69% | 4.83% | 24.46 | 0.7852 | 20.58% | 0.0121 |
| 1.00 | 100.0% | 6.19% | 23.00 | 0.6617 | 26.31% | 0.0001 |

Bars: rcopy ≥90% AND pop ≥10% AND depth ≥2.0 AND probe ≤0.30 AND gold
out-pop ≥40%. Every α fails pop and probe (best pop 6.19% at α=1.0,
best probe 0.6617 at α=1.0). No loss barrier: eval loss falls
monotonically 0.2321 → 0.0001, a continuous slide, not a discrete
circuit change. α=1.0 reproduces the known endpoint (gate re-run:
rcopy 100%, pop 6.16%, depth 23.02, gold pop 26.14%) — eval path sane.

The sharp finding: θ_600 itself has pop 0.01% and gold output pop
0.01% with rcopy 97.12% — the raw weights at step 600 never pop at
all. 76's "gold pop peaks 38.2% at step 600" was the EMA's number, not
the raw model's; the good region was never in the raw trajectory. The
controller solves rcopy almost perfectly while never popping even at
the end of teacher forcing — the soft-stack decoupling is total from
step 600 on, and the segment from θ_600 to θ_final only slides the pop
rate from 0% to 6%, never near the 10% bar. No seed-1 guard (spec: only
if seed 0 finds a passing α). No joint (same condition).

Gate re-run (needed — no theta_600 checkpoint existed): seed 0, 2000
steps, --ckpt-interval 100, resumed from step 1200 after a runtime
SIGTERM; reproduced the matrix-21 clean run bit-identically
(rcopy 100%, pop 6.16%, depth 23.02, final train loss
0.0003050501355028246 — identical because the trajectory is
deterministic). The wrapper (scripts/run-82-gate-rerun.sh) preserved
step-600 (checkpoint pruning would otherwise have deleted it by step
800) and protected the matrix-21 result file.

Eval bug found and fixed mid-run: eval_interp82.py first ran
_eval_task at the fresh model's default tau=1.0 (the function does not
set tau; training leaves tau ~0.1), giving α=1.0 rcopy 56.28% while
pop/depth/probe — all measured at tau 0.1 — reproduced. Fixed by
setting tau 0.1 before the eval; the table above is the corrected
run. Results: results/torch-comp82-interp.json,
results/torch-comp82-gate-rerun.json.
