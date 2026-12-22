# Checkpoint / resume wiring — notes

Date: Nov 18, 2026. Reliability fix approved by Thomas Nov 17 ~21:57 EST, done after matrix 24 landed. Helper `prototypes/torch_lab/checkpoint.py` was already written and standalone-tested; this note covers wiring it into the trainers and verifying it.

## What was wired

All 10 trainers got `--resume` + `--ckpt-interval` (default 500), `import checkpoint`, a resume block after optimizer/scheduler creation, `periodic_save` after each optimiser step, loop changed to `range(start_step, steps)`, and `"resumed_from"` in the result JSON. Existing final pass-only saves (`checkpoints/<name>.pt`) untouched; periodic files are separate and pruned to the 2 newest by the helper. Smoke runs (200 steps) never hit a multiple of 500, so no periodic saves there.

Per-trainer prefixes (`{prefix}-step{N}.pt` in `checkpoints/`) and what's in `extra`:

- `train.py` — `f"{model_name}-{task}"`. Extra: `rng`, `total_steps`. `--all` passes resume/interval through.
- `train_comp68.py` — `comp68-gate` (+ `-seedN` if seed != 0). Extra: `entropy_traj`, `floor_active`, `floor_eligible`, `rng`, `total_steps`.
- `train_comp68_joint.py` — `comp68-joint` (+ `-seedN`). Same extra as comp68 gate.
- `train_comp70.py` — `comp70-gate` (+ `-seedN`). Extra adds `DriftTrigger` state. `DriftTrigger` gained `state()` / `restore()` (probe_traj, episodes, episode_remaining, cooldown_remaining, episodes_fired) so a mid-episode kill resumes inside the same episode/cooldown.
- `train_comp70_joint.py` — `comp70-joint` (+ `-seedN`). Same trigger-state extra (imports `DriftTrigger` from train_comp70).
- `train_rev72.py` — `rev72-gate` (+ `-seedN`). Extra: `rng`, `total_steps`. The task premise that it lacked `torch.set_num_threads(2)` was stale — it was already present (line 40); nothing changed there.
- `train_comp76.py` — `comp76-gate` (+ `-seedN`, + `-ema{ema_start}` if != 600). Extra: `ema_state`, `theta_600`, `entropy_traj`, floor counters, `rng`, `total_steps`. Periodic save placed AFTER the EMA update so the saved shadow includes that step.
- `train_comp76_joint.py` — `comp76-joint` (+ `-seedN`, + `-ema{ema_start}` if != 600). Same EMA extra. Init-ckpt load moved to after optimizer creation (checkpoint.load needs the optimizer); a periodic checkpoint takes precedence over `--init-ckpt`; the `init_ckpt` default path is set before the resume block so the result JSON records it even when resuming.
- `train_load74.py` — `f"{prefix}-{task}"` (+ `-raw` if whiten off, + `-seedN`). Extra: `rng`, `total_steps`.
- `train_load75.py` — `f"{prefix}-{task}"` (+ `-soft` if read soft, + `-seedN`). Extra: `rng`, `total_steps`.

## How to use it

`python train_comp76.py --steps 2000 --seed 0 --resume` — resumes from the latest `comp76-gate-step*.pt` if one exists, else starts fresh. **Relaunch with the identical command and the same `--steps`:** tau anneal and the cosine `T_max` both depend on total steps, so a checkpoint is only valid for a run with the same total steps. Resuming with a different `--steps` prints a loud WARNING (tau/LR schedules will differ) but does not refuse.

## Bugs found by verification and fixed (all in all 10 trainers)

1. **Scheduler rebuild.** Replaying `sched.step()` in a loop to advance the schedule silently re-anneals: `CosineAnnealingLR.get_lr()` in torch 2.15 chains each step from the CURRENT `group["lr"]`, so applying the early-schedule ratios to the already-annealed loaded LR drove it to ~eta_min (observed resumed step-51 LR 0.00020535 vs clean 0.00029809). Fix: `sched.last_epoch = resumed_from + 1; sched._step_count = resumed_from + 2`, keep the loaded LR (it already equals the post-step-S value). Verified: resumed LR sequence then matched clean exactly.
2. **Global RNG.** The SCM teacher forcing draws `torch.rand` in the forward pass (`scm.py:134`, `m = torch.rand(B) < self.teacher_p`), so a resumed run diverged even with bit-exact weights/optimizer/LR (observed step-51 loss 0.466251 resumed vs 0.507432 clean). Fix: `torch.get_rng_state()` saved in checkpoint `extra`, restored with `torch.set_rng_state()` on resume. Batch generation itself uses per-call seeded generators (`tasks.py`), so only the global RNG needed saving.
3. **Total-steps guard.** Checkpoints store `total_steps` in extra; on resume with a different `--steps` the trainer prints a loud WARNING that tau/LR schedules will differ. Does not refuse, just warns.
4. **Trio methodology flaw (verification, not wiring).** A 30-step run is NOT a prefix of a 60-step run — tau and `T_max` depend on total steps, so run A (30 steps) diverged from run C (60 steps) through step 29. Verification trios were corrected to same-steps (A=B=C=60; B resumes from A's step-50 checkpoint). This is the same reason a checkpoint is only valid for the same total `--steps` (see above).

## Verification

- Clean-vs-clean determinism (comp68 gate, 60 steps, run twice): bit-identical on all fields. Runs are deterministic, so resume-vs-clean differences are real signal, not noise.
- Probe comp68 gate, resume from step 50: after both fixes, resumed steps 51-59 LR and loss BIT-IDENTICAL to clean.
- Probe comp76 gate, resume from step 50: LR and loss identical at steps 51-55; 0 differing EMA tensors, 0 differing model tensors, 0 differing optimizer state entries, param groups equal.
- Trios (A = 60-step run, B = same run resumed from A's step-50 checkpoint, C = fresh 60-step clean run; B vs C compared): **all 10 trainers GREEN — every eval field bit-identical.** Only `final_train_loss*` differs, a known short-run artifact: the resumed run's loss list only covers post-resume steps, so its last-50 mean covers fewer steps. On long runs where the resumed portion covers the last 50 steps, it matches exactly (see kill test).
  - Batch 1: train.py, rev72, comp68 gate, comp70 gate (comp70 trio used `--theta 0.0 --probe-start 0` to force the trigger; `episodes_fired` and `forced_trigger_check` matched).
  - Batch 2: comp68 joint, comp70 joint, comp76 gate, comp76 joint (comp76 trios used `--ema-start 0` so the EMA shadow is live in the checkpoints).
  - Batch 3: load74, load75 (`--task copy`).

## Kill-and-resume test (mandatory, real 2000-step gate)

- Command: `train_comp76.py --steps 2000 --seed 0`, comp76 gate seed 0 (default ema-start 600, interval 500).
- Run 1: launched, SIGTERM'd just after step 1000 completed (log's last line: step-1000 EMA snapshot; process lived 355 s). Latest checkpoint `comp76-gate-step1000.pt` (2,885,475 bytes, carries live EMA shadow + theta_600). No stale `.tmp` files left.
- Run 2: same command + `--resume`. Log: `resumed from .../checkpoints/comp76-gate-step1000.pt at step 1000`. Finished in 336.4 s (resumed portion only), exit 0.
- Result vs matrix-24 clean reference (`results/torch-comp76-gate-rcopy.json`, 683.4 s): **bit-identical on every field that reflects the trained model** — heldout rcopy EMA 0.99501953125, raw 1.0, pop 0.0428, mean depth 24.9636, probe EMA 0.8767 / raw 0.6677, gate FAIL, final train loss 0.0003050501355028246, and the 1200/1400/1600/1800/2000 EMA-vs-raw trajectory snapshots identical. The original matrix-24 result file was restored afterwards (verified identical to its backup).
- The only 5 differing fields are expected resume artifacts, not divergence:
  - `seconds` 683.4 -> 336.4 (resumed run only times its own portion).
  - `ema_vs_raw_trajectory` and `action_entropy_trajectory` lack the pre-kill 600/800/1000 entries (those dicts live in the killed process's memory, not in the checkpoint); the 1200-2000 entries are identical.
  - `mean_tf_rate` 0.1503 -> 0.0 (resumed run's tf list only covers steps 1001-1999, where p_tf = 0).
  - `resumed_from` None -> 1000 (by design).

## Known limitations / follow-ups for the coordinator

- If full trajectories are wanted in resumed results, `ema_vs_raw_trajectory`, `action_entropy_trajectory` (comp76) and the tf-rate list would need to go into checkpoint `extra`. Left as-is: final numbers are unaffected, and the kill test covers the exact shipped files. Flagging rather than changing post-test.
- `train_rev72.py` quirk (pre-existing, NOT changed): its `ROOT = Path(__file__).resolve().parents[4]`, so its result JSON lands in `/home/hatch/results/`, not the workspace `results/`; its checkpoints still go to the workspace `checkpoints/` via `checkpoint.py`.
- load74/load75 result filenames include `-lam0.0` (lam default 0.0 != 0.1), e.g. `torch-load74-copy-s60-lam0.0.json` — easy to trip over when comparing runs.
- Kill-test checkpoints `comp76-gate-step1000.pt` / `comp76-gate-step1500.pt` are left in `checkpoints/`; a later `--resume` on the comp76 gate would pick up step 1500.

## Addendum — resume guard fix (Wed Nov 18 ~20:00 EST, matrix 25)
- **Bug:** a 200-step smoke with `--resume` crashed with `ZeroDivisionError` at the `final_train_loss` line (`sum(losses[-50:]) / len(losses[-50:])`). Cause: the smoke resumed from `trm_anchor-mqar-step1500.pt` (saved by the 2000-step 78 headline), so `range(1501, 200)` executed zero steps and `losses` was empty. The trainer DID warn ("checkpoint was saved by a 2000-step run, but this run has steps=200") and then proceeded anyway.
- **Fix (checkpoint.py):** `latest(prefix, before_step=None)` — only checkpoints with step < before_step are eligible. All 13 wired trainers now pass their total steps (`before_step=steps`). A smoke whose checkpoints are all past its step count starts fresh instead of resuming. Headline resumes unaffected (2000-step run still resumes from step 1500; 1500-step run resumes from step 1000, not step 1500 — which would also have executed zero steps).
- **Belt-and-braces:** `checkpoint.mean_last(values, n=50)` returns NaN on an empty list; all 13 wired trainers' `final_train_loss` lines use it now (joint trainers: per-task lists). A zero-step run can no longer crash on the division even if one ever occurs.
- **Verified without training** (box was busy with matrix 25): read-test against the real checkpoints dir — `latest('trm_anchor-mqar', before_step=200)` → None, `before_step=2000` → step1500, `before_step=1500` → step1000; `mean_last([])` → NaN, `mean_last(range(100))` → 74.5. All 14 edited files compile. Live check (78 mqar 200-step smoke WITH --resume, ~15 s) left for the matrix-25 runner at the next natural gap.
- **Scope note:** the same unguarded division still exists in the unwired/legacy trainers (train_bincount, train_comp63/66, train_gpu, train_knn, train_load56/58/64/67, train_rmc*, train_trm_adr/rgt/sgr, train_comp59, train_comp68_joint_gpu) — they never call `latest()`, so they can't hit this via resume. Left alone.
