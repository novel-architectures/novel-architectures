# Matrix 22 — working notes (Cosmo)

## Claim + pacing

- Claimed in `comms/tasks.md` 2026-11-17 ~16:20 EST, committed immediately (6713c7e). Usage ~78% at claim; target ~95% by Wed Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM, 1B untouched. Cosmortis owns 60/61/62/65 and is paused on heavy work until the Fri Nov 20 reset — no collision. 53/60/61/62/65 not touched.
- The Kaggle GPU track (WT2 d=128, 68-joint d=128) and phase-17 research (72+) ran in parallel; their commits landed mid-matrix (e.g. 3c1f665) and were left alone. Repo was already up to date at sync time.

## 67 headline — run history (four deaths, one landing)

- Cosmortis's two attempts on his box died the same way: log frozen at the torch-import warning, no JSON. He would not relaunch before the reset.
- Cosmo attempt 1 (local CPU, `train_load67.py --task mqar --steps 2000 --train-pairs 64 --lam 0.0 --refine on --residual on --seed 0`): ran ~59 min, CPU time growing steadily, log empty (this trainer prints nothing during training — empty log is normal here, not a freeze). Killed by a runtime restart, no JSON. The freeze did NOT reproduce.
- Cosmo attempt 2 (same command, relaunch 17:13 EST): ran clean to completion in 4891.2 s, JSON printed to the log. The `sleep 600` watcher reported "PROCESS GONE / NO-JSON-YET" only because the run had *finished* (normal exit) between checks — the JSON was in the relaunch log the whole time. Lesson for the next runner: check the log content, not just the process, before declaring a death.
- The headline took ~81 min, not the spec's ~38 min (which was 64's refine-off control headline, 2296 s). The residual-on smoke already showed the 2× cost (620.8 s vs 299.5 s off, 200 steps).
- Prefix artifact: `--prefix` defaults to `load64` in `train_load67.py` (line 834; the internal default at line 407 is `load67` but the CLI default wins). The headline was written as `torch-load64-mqar-lam0.0-tp64.json`; renamed to the load67 name, content untouched (`"model": "load64"` inside). No collision: the matrix-19 control is the `-refoff` file.
- Cosmo's box was missing `load67.py` / `train_load67.py` (the local workspace had never synced them); copied verbatim from the repo before launching. Smoke was NOT re-run, per the brief — Cosmortis's marginal pass stands.

## 70 — build verification (all before any gate ran)

- `comp70.py` = `comp68.py` copied, class renamed only. Verified: same param count (176,744), identical state dict at the same seed.
- `train_comp70.py` = `train_comp68.py` + `DriftTrigger` (probe every 100 steps from 1200, θ=0.30, episode 100 steps at p_tf=1.0/w_act=1.0, cooldown 100, max 3) + probe-act-loss probe on a fixed batch (64 rcopy rows, seed 777001 — training uses seeds 1000+step, eval 90000+i, so the probe batch is never trained on). Probe uses the current training tau, so it is comparable to 68's logged act loss: it reproduces 68's seed-0 act loss at step 1200 almost exactly (probe 0.164 vs 68's 0.16).
- `DriftTrigger` unit-tested standalone with simulated probe values before use: episodes at exactly the expected steps, cooldown respected, after-values filled at the first probe ≥ episode_end + cooldown, cap at 3.
- Forced-trigger build check: PASS (probe 1.061 → 0.499, `forced_trigger_check` True), reproduced exactly on a re-run at write-up. Its JSON shares the smoke filename, so it is saved separately as `torch-comp70-gate-rcopy-s200-forced.json`; the real smoke JSON was backed up and restored.
- Gate smoke reproduces 68's smoke exactly (every number identical), including `smoke_pass` False on the entropy leg (ent200 0.318 < 0.5). 68's own smoke was False on the same leg and the gate ran in matrix 21; the stop condition is a collapse to ~0.01, which 0.318 is not.
- Tau confound, recorded honestly: the probe act loss is measured at the current training tau, which anneals 0.41 → 0.10 over steps 1200–2000. A fixed controller would show rising CE as tau sharpens, so part of every probe trajectory's rise is the anneal, not the controller. 68's 0.16 → 0.64 trajectory has the same confound, so the comparison is apples-to-apples — but the absolute 0.30 bar is tau-dependent, and a future trigger should probably probe at a fixed tau.
- Joint episode note: the single joint episode fired at step 1900 (probe 0.325) and covered the last 100 steps, so the joint's eval numbers are measured on post-episode weights. That is per spec (the trigger stays active in the joint run), and the episode log reports it. The gate seed-0 episodes, by contrast, show the trigger failing to hold the controller even immediately after full supervision (probe 0.319 at trigger → 0.367 at the very next probe, the last step of the episode).

## 71 — build verification

- `trm_adr.py`: `ADRModel` builds the ADR block and attn block first, then emb/head, then ln — mirroring `build_model("trm_attn")`, whose `[trm(), attn()]` argument is evaluated before `SequenceModel.__init__` creates emb/head. Verified: all shared weights equal to trm_attn's at the same seed, 108,352 params, and probe-only forward logits exactly equal to the control's. (The first draft built emb/head first and the inits did NOT match — caught by the check, fixed before any training.)
- The detector reads query positions from the batch mask (never hard-coded); gold first-post-flip query position is computed from the batch's flip index + 1 (22 for the standard layout). Detector math is detached, so probe-only training cannot change the backward graph.
- Probe-only training confirmed exact: reset-off ablation 82.42% vs trm_attn seed 1's recorded 82.4%.
- The probe kill is a plateau, not noise: D steps 4× at the flip and is flat across all four post-flip positions; answer entropy is ~2.05 at every post-flip position. The mechanism's story (disagreement spikes at the flip) is half right — the step is real, the spike is not.

## What did not get done / open threads

- 67's standard chain (copy/switch/charlm) was not run — the spec makes it conditional on the headline passing, and it did not.
- 70's joint ran from seed 1 only, per the falsifier (better gate seed). No seed-0 joint — the gate failed there and the spec forbids proceeding from a failed gate.
- 71's switch headlines and MQAR guard were not run — the probe killed it first, per the spec.
- 68's seed-0 drift remains the open problem for the composition line: the trigger fixes shallow drift, not a settled basin. Next probes are the constant anchor, then Professor Forcing (both named in the 70 spec).
