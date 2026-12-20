# Leg structure — staged arms + probe trim (adopted Dec 19, 2026)

Thomas approved Dec 19 ~19:28 EST ("approved everything" on the extreme
kernel run, logs/extreme-kernel-run-2026-12-19.md items #2/#3/#4).
This file is the convention. Every proof leg built from candidate 321
onward follows it unless its QUEUE row declares an exception below.
319 (running) and 320 (critic decider) are exceptions, see bottom.

## Verdict from the backtest (308-317, actual result JSONs)

Staged arms would have missed nothing that mattered, and the saving is
real but smaller than the extreme run's 2.29x paper number, because
promoted legs in this batch were the expensive ones (308 dp2 slow,
314 wide slow).

Stage-1 gap = plain seed0 val − candidate seed0 val, full 3000 steps.
Promote if gap > −0.02.

| cand | candidate arm | stage1 gap0 | mean gap | promote | final |
|---|---|---:|---:|---|---|
| 308 | dp2 | +0.0220 | +0.0204 | yes | KILLED (control band) |
| 309 | full | −0.0269 | −0.0271 | no | KILLED |
| 310 | scim | diverged all probe lrs | — | probe kill | KILLED stability |
| 311 | hybrid64 | −0.0060 | +0.0011 | yes | KILLED (calibration bar) |
| 312 | mlp3 | −0.0599 | −0.0582 | no | KILLED |
| 313 | hier4 | −0.2257 | −0.2214 | no | KILLED |
| 314 | ternwide | +0.1166 | +0.1107 | yes | PASS |
| 315 | trans1 | −0.0642 | −0.0636 | no | KILLED |
| 316 | sparse8 | −0.0409 | −0.0539 | no | KILLED |
| 317 | swiglu6 | +0.0847 | +0.0711 | yes | KILLED (control band by 0.0046) |

- Promote rate 4/10 legs (4/9 headline legs) = 40-44%, under the 50%
  kill gate from the extreme run. No PASS missed. No promote-worthy
  candidate missed: closest non-promote is 309 at −0.0269, final mean
  −0.0271, nowhere near the +0.05 band.
- Why −0.02 is safe: a true +0.05 mean pass needs seed0 gap to
  undershoot the mean by 0.07 to be missed. Observed |seed0 gap −
  mean gap| over 308-317: max 0.0136 (317), mean 0.0053. The threshold
  has ~5x headroom over the worst observed seed noise. Arithmetic
  form: gap0 ≤ −0.02 means mean > +0.05 requires seed1 gap > +0.12,
  a seed swing never observed here (max |seed1−seed0 gap| 0.027).
- This is NOT the old early-kill@1500. Stage 1 runs the full horizon
  (3000 steps, or the leg's full step count). No mid-training cut, no
  slow-starter bias (Scrap's finding that step-1500 false-kills ~70%
  of slow starters does not apply).
- Diagnostic-arm loss is the one real cost. On non-promoted legs the
  diag arm would not have run, and two diag leads came from killed
  legs: 312 mlp6narrow +0.0489 (spawned 317) and 315 halftrans
  +0.0406. Fix adopted below: a distinct-hypothesis diag arm runs
  seed0 in stage 1. Seed0 alone would have flagged both leads
  (+0.0475, +0.0343).

### Saving, recomputed from actual leg times (train_seconds in JSONs)

308-317 excluding 310 (probe-death, no headline): actual total
37,988s over 9 legs.

- Staged arms only: 27,517s → 1.38x
- Probe trim only: 32,328s → 1.18x
- Both: 21,857s → 1.74x (0.85 → 1.48 candidates/hour on this mix)
- Typical plain-shape legs only (311,312,313,315,316,317): actual
  19,850s, both changes 8,830s → 2.25x; with diag-seed0 preserved
  ~10,172s → 1.95x.
- Forward model, typical 4-arm leg (~3,308s today): promote rate
  25% → ~1,628s/leg, ~2.0x, 1.09 → 2.21 candidates/hour per GPU
  stream (~1.85x with diag-seed0). Promote rate 40% → 1.70x.
  Long-run promote rate should fall below the 308-317 batch (that
  batch was mega/ternary-era near-misses; 279-306 gaps were mostly
  −0.25 to −1.0, near-zero promotes).

## The protocol

Staging happens INSIDE one runner/session. One leg, one launch, the
runner applies the pre-registered promote rule itself and continues
into stage 2 in the same session. No second kernel push, no queue
latency, no re-verify. The rule is written in the spec before launch;
the runner logs stage1 gap and the promote decision in the summary.

Stage 0 — probes (trimmed, see below).
Stage 1 — candidate seed0 + decisive-baseline seed0, full horizon.
  Plus diag seed0 if the spec pre-registers the diag as a distinct
  hypothesis (allocation/mechanism variant), not a pure ablation.
  Decisive baseline = the arm named in the binding PASS band: plain
  for plain-band legs; the in-leg control when the binding band is
  control-relative (321 quad vs ternwide, 323 vs 314). Spec names it;
  driver checks it before launch. (318 shows why: ternlal beat plain
  by +0.118 and still lost to both controls — plain-gap staging on a
  control-relative leg promotes everything and saves nothing.)
Promote if stage1 gap (baseline − candidate, seed0) > −0.02.
Stage 2 (promoted only) — candidate seed1, baseline seed1, every
  control arm both seeds, diag seed1 (or both seeds if diag was not
  in stage 1), any reference/audit arms.
Verdict — PASS only after stage 2 completes, bands exactly as
  pre-registered (>0.05 vs plain, >0.02 vs control, or the leg's
  declared bands). No verdict on stage 1 alone except the kill form:
  "KILLED stage1, gap0 X ≤ −0.02 full-horizon seed0, seed1/controls
  not run per LEG-STRUCTURE". A stage1 kill claims nothing about the
  control band.
Multi-candidate legs (322): stage each candidate arm against the
  baseline seed0 independently; promote per arm; shared baseline
  seed0 runs once.
Divergence: candidate diverges at headline lr → ranked-probe fallback
  as today. Candidate diverges at all probe lrs → killed on
  stability, controls never run (310 precedent, unchanged).

## Probe trim

Was: every arm × 3 lrs {1.25, 2.5, 5}e-3 × 600 steps.
Now: candidate + control arm(s) only × 2 lrs {1.25, 2.5}e-3 × 400
steps, schedule_steps = full horizon, warmup 100 (unchanged shape).

Backtest 308-318 (39 arm-lr choices): chosen lr was 2.5e-3 30 times,
1.25e-3 9 times, 5e-3 never. Plain chose 2.5e-3 every leg; every
diag arm 311-317 chose 2.5e-3. So:
- Plain/baseline lr inherited, not probed (plain 2.5e-3; ternwide
  control 1.25e-3 from 314/318). Recipe-change legs (319/320) probe
  the baseline arm — inheritance only holds while the recipe holds.
- Diag lr inherited 2.5e-3 (wide-shape diag inherits the wide lr).
- 5e-3 dropped from the grid, with a fairness extension: if 2.5e-3
  beats 1.25e-3 by ≥0.05 val, add a 5e-3 × 400 probe (optimum may
  sit above the grid; 304 historically chose 5e-3). Symmetric: if
  1.25e-3 beats 2.5e-3 by ≥0.05, add 6.25e-4 × 400.
- Close margin: if the two probe vals are within 0.015, extend both
  probes to 600 steps before choosing. (8 of 22 candidate/control
  margins in 308-318 were <0.015; smallest 0.0052, 318 ternbase.)
- 400 vs 600 steps cannot be backtested directly — no val@400 was
  recorded. The arm/lr-set trim backtests exact (same chosen lr on
  every arm 308-318); the step trim is covered by the close-margin
  extension. Divergence detection still works at 400: 310 scim
  diverged at steps 179/266/353, all inside 400. 309's headline
  divergence at 2.5e-3 with fallback to 1.25e-3 is preserved because
  the ranked list still holds both lrs.
- Radically new state type / unknown lr sensitivity (SCIM-class):
  spec may pre-register full 3-lr × 600 candidate probe, reason
  declared. Default is trimmed.

## T4x2 parallelism — billing unknown, quota-check leg queued

No T4x2 kernel has ever run in this workspace; every kernel metadata
is single-GPU enable_gpu, and past quota deltas match single-card
session time. Session-billed vs card-billed is genuinely unknown —
do not assume the extreme run's 70% session-billed prior.
Q-eff-t4x2-quota-check (QUEUE.md, parallel row): one cheap T4x2
kernel (~4-5 min session: 2 procs pinned CUDA_VISIBLE_DEVICES 0/1,
plain-shape 1000 steps each, nvidia-smi both cards, per-proc s/step
vs single-card 0.111), quota read live immediately before push and
after completion on the same account with no other kernel running on
that account in between. Delta ≈ session wall → session-billed,
adopt T4x2 for stage2/control parallelism (~1.85x candidates per
quota-hour). Delta ≈ 2× wall → card-billed, wall-clock only, use
when quota is ample. If Kaggle grants only one card, report that and
stop, no retry burn. Driver verifies the exact accelerator metadata
for T4x2 at build time and records it in the leg log — the field
value is not guessed here. Scheduling: whichever account frees first
after the fp16 bench (Andrew) / 320 (Thomas); never collide with 319,
320, or Q-kernel-fp16.

## Exceptions (unstaged, declared in QUEUE row)

- Measurement/decider legs where both arms are the question: 320
  CRITIC 8K (era kill/keep needs both seeds regardless of seed0),
  recipe factorials (319, running unstaged, untouched).
- Re-baseline legs (plain itself is being re-measured).
- Any leg whose spec declares staging would bias its question, with
  the reason written before launch. Convenience is not a reason.

## Runner checklist (per leg spec)

1. Spec names: candidate arm, decisive baseline, control(s), diag
   class (distinct-hypothesis → stage1 seed0; ablation → stage2),
   bands unchanged, promote threshold −0.02.
2. Probes per trim above; inherited lrs named.
3. Runner order: verify/leak gates all arms → probes → stage1 →
   promote check logged → stage2 if promoted → summary with
   stage1_gap0, promoted bool, arms_run list. Expected-JSON count in
   the queue row must state both branches (promoted / stage1-kill).
4. Timing guard projects the promoted (worst-case) total.
5. Verdict wording per above; stage1 kill never claims control band.
