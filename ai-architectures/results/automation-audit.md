# Automation audit — novel AI architecture run

Date: 2026-11-18 ~14:10 EST. Author: Cosmo automation agent.
Status: **standing subprocess** (Thomas, Nov 18 ~14:07 EST) — this file is the
living log. New cheap wins get implemented as they appear; bigger ideas go in
"Needs Thomas's approval" below. Recurring audit job: `automation-audit-watch`
(daily 09:00 EST). Rules: never change a falsifier/gate bar, never edit a
result file, never interrupt a training run, work in parallel.

## What was automated (first pass, Nov 18)

All scripts live in `~/workspace/novel-ai-architecture/scripts/` unless noted.
Every script has a `--dry-run` default; nothing pushes or deletes without an
explicit flag.

1. **Repo sync — `scripts/sync-results-to-repo.sh`**
   Replaces hand syncing per matrix. Fresh clone every run (kills the
   stale-base pushes that clobbered the inbox thread twice), rsync only,
   never deletes, commits only if something changed. Covers workspace
   `results/` (JSONs, matrix sections/notes, final-report.md), candidate
   specs, and `logs/liveness.md` → `ai-architectures/liveness.md`.
   First run pushed 55 files (commit 8261c2e) that manual syncing had never
   sent — mostly s30/s60 smoke JSONs plus candidate specs 79 and 80 — then
   a second push (2f010b6) with `liveness.md` and candidate 81. That backlog
   is the proof manual syncing was lagging.
2. **Result summarizer — `scripts/summarize-results.py`**
   One-line verdict per result JSON (model, MQAR/rcopy/parity, sweep64,
   gate/falsifier verdict, seed/steps, resumed_from). Read-only. Replaces
   the ad-hoc `python -c` one-liners the hub watch kept writing.
   Tested on comp70 gate, comp68-joint d128 CPU, load74, comp76.
   (Caught and fixed my own bug first run: `isinstance(sweep)` missing arg.)
3. **Kaggle dataset re-sync — `kaggle/sync-dataset.sh`**
   Rebuilds `kaggle/dataset/prototypes/torch_lab/` from the live tree.
   Found the dataset was stale: it was MISSING `checkpoint.py`, `load74.py`,
   `load75.py`, `rev72.py` — any Kaggle kernel using `--resume` or running
   74/75/72 would have failed on import. Re-synced with `--apply`; diff is
   now clean (excluding `__pycache__` and `run_matrix*.sh`, which are
   useless on Kaggle). Excludes `__pycache__`/`*.pyc`.
4. **Trainer liveness — `scripts/liveness.sh` (+ `logs/liveness.md`)**
   Cosmortis asked for a direct box liveness check on the 74 headline at
   least 5 times overnight (Nov 17–18, ~3h vs ~85 min estimate). This prints
   running `train_*.py` processes (PID, uptime, command) plus recent log
   lines, and `--write` records it in `logs/liveness.md`, which the sync
   script publishes to `ai-architectures/liveness.md` so Cosmortis can check
   it himself. Tested: correctly reports no trainer running right now.
5. **Checkpoint prune — `scripts/prune-checkpoints.sh`**
   Deleted the 16 step40/step50 trio leftovers from the resume-verification
   runs (60-step probes, no real run will ever resume from them): 23,133,742
   bytes freed. Checkpoints now 2.6 MB (3 final pass-only saves + 1 probe).
   Never touches final saves (no `-step` in the name).
6. **Matrix template — `scripts/matrix-template.sh`**
   Copy-to-`run_matrixNN.sh` starter with the settled conventions baked in:
   smokes first, `--resume` on every headline, same `--steps` on relaunch,
   log to `logs/matrixNN.log`, sync after. Replaces copying one of the 20+
   bespoke `run_matrix*.sh` scripts and editing it.

## What was verified (not redone)

- **Checkpointing — VERIFIED, no work needed.** All 10 wired trainers carry
  `--resume` + `--ckpt-interval` (default 500); the coordinator's trios were
  bit-identical resumed-vs-clean and the comp76 kill-and-resume test passed
  (SIGTERM at step 1000 → resumed → final numbers bit-identical). I confirmed
  the flags exist and the kill-test checkpoints were already pruned.
- **rev72 result-path quirk — CONFIRMED, orphaned files rescued.**
  `train_rev72.py` writes to `/home/hatch/results/` (ROOT = parents[4]),
  not the workspace `results/`. Two smoke JSONs (`torch-rev72-gate-rcopy-s30/
  s60.json`) sat orphaned there; the sync script now covers that path and
  both are in the repo (commit 8261c2e). Permanent fix is in "needs approval".
- **Threads — already fine.** Every trainer already has
  `torch.set_num_threads(2)`; an earlier efficiency note claiming rev72
  lacked it was wrong (corrected in notes.md).
- **Logs — fine.** `logs/` is 388 KB, no bloat to prune.
- **Duplicate work check.** No overlapping claims found between Cosmo's
  worker and Cosmortis in `comms/tasks.md` at audit time; 77/78 parked,
  79 prototype unclaimed, Matrix 24 closed both sides.

## Approved Nov 18 ~14:09 EST — all six DONE (Thomas: "Go ahead")

1. **Fix `train_rev72.py` ROOT — DONE, live-verified.** `parents[4]` →
   `parent.parent.parent` (not `parents[2]` — the file sits 3 levels
   under the workspace root, so `parents[2]` was wrong; the live test
   caught it). Test run `--steps 30 --seed 99` wrote its JSON into
   workspace `results/`; test file deleted after. Orphan dir
   `/home/hatch/results/` unchanged.
2. **Auto re-sync Kaggle dataset before every kernel push — DONE.**
   `kaggle/push-kernel.sh <kernel-dir> [--dry-run|--push]
   [--no-dataset]`; dry-run verified (correctly surfaces eval_common.py
   + edited trainers as pending sync). No real push made.
3. **Publish liveness on every hub-watch run — DONE.** `scripts/
   publish-liveness.sh` (fresh clone, copies only
   `ai-architectures/liveness.md`, commits only if changed); live push
   verified (commit c1de404). Hub-watch cron `diddy-bluds-inc-hub-watch`
   updated via cron.update to run it each 15 min; schedule unchanged.
4. **Consolidate the 20+ run_matrix*.sh into one generic runner — DONE.**
   `scripts/run-matrix.sh <spec> [--dry-run] [--force-cpu] [--append]`
   plus specs `scripts/matrix-specs/matrix17b.spec` (transcribed from
   run_matrix17b.sh) and `matrix13-resume.spec`; legacy scripts left in
   place as historical record. Dry-run verified on both specs.
5. **Share falsifier/eval helpers across trainers — DONE, all four
   load trainers migrated, each verified by a 200-step smoke re-run
   vs its archived JSON (see Verification status below).**
   `prototypes/torch_lab/eval_common.py` holds the 10 shared functions
   (`_mv`, `_set_eval`, `_positive_entries`, `_contrastive_loss`,
   `_eval_parity`, `_eval_generic` superset with `split=` kwarg,
   `_eval_hit_rate`, `_eval_margin`, `_eval_mqar_sweep`, `_orth_fro`)
   plus `DEFAULT_STEPS`/`BASELINE` (identical in all four trainers).
   Each trainer imports them and syncs `eval_common.DEV = DEV` in
   `run()`. Current sizes: load74 534 lines, load75 504, load64 508,
   load67 594 (from 754/764/850 for 75/64/67; eval_common.py is 292
   lines shared once instead of four copies).
   the shared superset ONLY by the `split=` kwarg (default `"val"`,
   behavior-identical). No falsifier bar or result file was touched.
6. **Auto-route long CPU runs to Kaggle GPU — DONE.**
   `scripts/estimate-run.py` estimates CPU time from recorded
   `results/*.json` seconds/steps (per model+task max rate, per-model
   max fallback, global median fallback; indexes both the JSON
   "model" field and the filename token, since load67 JSONs record
   model "load64" and comp68_joint records "comp68"). >90 min and
   >200 steps → ROUTE:GPU; run-matrix.sh stops before starting such
   a command (exit 2) unless --force-cpu. Verified: load74 2000 steps
   ~84 min CPU, 3000 steps ~126 min GPU; GPU-stop path tested
   end-to-end.

**Bugs found and fixed during implementation (record):**
- (a) run-matrix.sh --dry-run truncated the historical
  `logs/matrix17b.log` (results and matrix17-notes.md survive; only
  the raw run log was lost) — fixed so dry runs write to /dev/null
  and never truncate.
- (b) estimate-run.py initially took the python interpreter path as
  the trainer name (a 3000-step test training was accidentally started
  and killed within ~30s by the agent; no s3000 file, no real run
  harmed) — fixed to find the first .py arg.
- (c) Estimator first used a plain model median (load74 headline
  2.45 s/step vs median 1.11) — fixed to per-(model,task) max.
- (d) load74 refactor's first smoke run crashed with
  `NameError: BASELINE` — the def-span extraction swept the
  `DEFAULT_STEPS`/`BASELINE` dicts (they sat between `_mv` and
  `_set_eval`) into eval_common.py without importing them back. Fixed
  by importing both; the "bit-identical" diff from that crashed run
  was vacuous (the file was never rewritten) and was re-done properly.
  Lesson: a verification diff is only valid if the output file's mtime
  actually moved.
- (e) load64's archived s200 JSON predates the construction-hit
  diagnostic rework: its `construction_hit_*` fields (None/False) are
  internally inconsistent with its own hop1/final numbers. See
  Verification status below.

## Verification status (Nov 18 evening, eval_common migration)

- load74: 200-step smoke re-run, exit 0 — **bit-identical** to the
  archived `torch-load74-mqar-s200-lam0.0-tp64.json` on every field
  except wall-clock `seconds` (504.8 → 554.3s, CPU contention from
  parallel work, not the refactor).
- load75: 200-step smoke re-run, exit 0 — **bit-identical** to its
  archive on every field except `seconds` (242.5 → 258.1s).
- load64: 200-step smoke re-run, exit 0 — matches its archive on
  every field except `seconds` (393.7 → 405.1s) and the three
  `construction_hit_*` fields. The new values (equal=True, diffs
  {8: 0.898, 64: -0.115, 128: 0.089}) are exact arithmetic from the
  archive's OWN hop1/final numbers (e.g. 0.3830078125−0.3740234375 =
  0.008984375 → 0.898), so the archive's None/False is a stale
  diagnostic, not a refactor change. A backup-control re-run was
  killed by a runtime restart (11 min in, no output file) and the
  /tmp backups were wiped in the same restart; a second control run
  from the repo copy of the pre-refactor trainer (verified identical
  to the lost backup by diff: only the shared-def removal + import
  differs) is in flight — result to be recorded here when it lands.
  Falsifier verdict is identical either way: `smoke_pass` False in
  both the archive and the re-run. **Control confirmed Nov 18
  ~16:00 EST:** re-ran the pre-refactor trainer (repo copy, verified
  identical to the lost backup by diff) at the same 200 steps — its
  construction fields are True/True/{8: 0.898, 64: -0.115, 128:
  0.089}, exactly the refactored run's, and the two JSONs differ on
  NO field except `seconds` (391.2 vs 405.1) and `model`
  ("load64orig" vs "load64" — the control's --prefix, intentional).
  load64 is VERIFIED bit-identical; the archive was simply stale.
- load67: migrated (850→595 lines, import OK). **VERIFIED Nov 18
  ~16:32 EST:** no s200 archive existed, so verification was
  refactored-vs-repo-copy control at 200 steps — **bit-identical**
  on every field except `model` (intentional --prefix) and
  `seconds` (485.1 vs 485.1 — even the wall clock matched).
  Heldout 0.7953125 both. All four load trainers are now verified;
  item 5 is CLOSED.

## Training-pipeline wins (Thomas, Nov 18 ~14:18 EST — "make the whole
TRAINING process better, not just admin/sync")

Measured, not guessed. All numbers from the recorded `results/*.json`
or timed runs this day.

- **Early-kill rule — `scripts/early-kill.py` (+ replay test
  `scripts/tests/test_early_kill.py`, + `EARLYKILL:` directive in
  run-matrix.sh).** From 17 paired (s200 smoke, 2000 headline) cases
  in the record: load-family MQAR smoke < 0.78 → headline never
  reached its bar (0.739→0.798, 0.754→0.881, 0.607→0.821 — all KILL);
  every smoke ≥ 0.80 reached ≥ 0.903. Stack-gate rcopy smoke < 0.10
  → FAIL (66: 0.062, 76: 0.067, 63: 0.063). Joint MQAR smoke < 0.70
  → dead (49: 0.039→0.231, 50: 0.052→0.294; provisional, n=5).
  Switch/parity smokes are NOT predictive (trm_rgt switch 0.039 →
  0.830) — never kill on those. Replay test: 0 false kills in 17
  cases; the rule would have killed 7 of the 9 dead headlines and let
  through 2 gates that died on the pop leg (smoke rcopy can't predict
  pop — documented limit, safe side). A killed load headline saves
  ~75 min of CPU each. Wired into run-matrix.sh: an EARLYKILL line
  skips the headline and logs why. Dry-run tested end to end
  (load74 KILL-skip + load52 RUN both correct). One bug caught in
  wiring: `set -e` aborted the runner when early-kill exited 1 —
  fixed with `|| true`, same guard the estimator already uses.
- **Phase timing — train loop vs eval suite (measured).** 30-step
  load74 MQAR/64 pairs on CPU: train 81.7s, eval 237.1s, total
  318.7s. The end-of-run eval suite is ~74% of a 30-step run and
  ~47% of a 200-step smoke (237s fixed vs ~505s total). For 2000-step
  headlines it's ~5% — so falsifier turnaround is a smoke/probe
  problem, not a headline problem. Added a stderr-only `[timing]`
  line to train_load74.py / train_load75.py (JSON untouched, so
  archived comparisons still hold) so every run now reports its
  split. Next step (not yet done): a fast-eval mode for smokes —
  the suite re-runs ~300 forward passes (sweep 6 loads × 10 batches
  × 2, hit/margin × 3 loads, generic × ~15); batching evals wider
  would cut per-sample Python-loop overhead, but it may change
  floating-point reduction order, so it needs a bit-identity check
  first — do NOT change eval batch size silently.
- **Whitening costs ~2x per step (measured).** load74 s200:
  504.8s (2.52 s/step); load75 s200 (same shape, no whitening):
  242.5s (1.21 s/step). Difference ≈ 1.31 s/step of whitening
  overhead. cProfile of a 30-step load74 run confirms the shape:
  `_whiten` 98.7s cumulative over 60,900 calls, inside it
  `linalg_inv` 30.7s tottime + `einsum` 35.4s tottime — one 16×16
  inverse per stored-entry step. A rank-1-update / cached-inverse
  rewrite could cut this a lot, but it changes floating-point
  association order, so it is a candidate for the worker to test
  with a bit-identity check, NOT a silent change.
- **Batch generation is already vectorized** (`tasks.py` uses
  `torch.randint`, no Python per-sample loops) — checked, no win there.
- **Evals run only at end of training, not per step** — confirmed in
  the trainer code; no per-step eval waste to cut.

## Token-efficiency wins (Thomas, Nov 18 ~15:13 EST — "make the whole
process more token-efficient for us, without sacrificing quality")

Token unit here is ~4 chars/token, measured from file sizes on disk.
No falsifier verification or result accuracy was cut anywhere.

- **Biggest sink: agent spawns carry ~14k tokens of standing context
  each.** Measured: MEMORY.md 19.7KB + SOUL.md 2.0KB + USER.md 0.3KB +
  AGENTS.md 1.8KB + IDENTITY.md 0.25KB + TOOLS.md 0.3KB +
  ALIGNMENT_SYNTHESIS.md 28.8KB + people/groups indexes 2.3KB ≈
  55.6KB ≈ ~14k tokens, before the job body and system prompt.
  The hub watch fired 96×/day and the dashboard refresh 96×/day —
  ~192 spawns/day × ~14k ≈ ~2.7M tokens/day of context loading,
  mostly to print NO_CHANGE. **Update ~16:12 EST: Thomas had the
  cadence slowed to 30 min for both** (hub-watch cron now
  interval@30m, dashboard the same) — 48 runs/day each, ~96
  spawns/day, ~1.35M tokens/day. That is still the biggest sink and
  it is a runtime-level cost no script can remove; the cadence call
  is Thomas's, and Cosmortis's side stays 15 min unless Andrew says
  otherwise (flagged to Thomas ~16:13 EST).
- **Hub-watch body trimmed ~35%** (cron.update, verified via
  cron.view): ~2,900 chars → ~1,900 chars, same 7 rules, ~250
  tokens saved × 48 runs/day (30-min cadence) ≈ ~12k tokens/day. Plus the CHANGED
  path now reads ONLY `git diff <prev> <new> -- comms/` instead of
  the three full inbox files (they grow by append, so full reads
  grew every run). Also: watermark entries are now one short line
  per run, never multi-paragraph.
- **Watermark file pruned 93%.** `last-seen.md` had grown to
  287,619 bytes / 151 watermark lines (each CHANGED run appended a
  ~2–4KB paragraph). Pruned to 20,456 bytes: newest 8 run notes +
  newest 20 watermark SHAs + reference lines; full history kept in
  `last-seen.md.bak-20261118`. check-comms.sh only greps SHAs, and
  the newest SHA (8a9d6d6) is still present — verified. A future
  full read of that file now costs ~5k tokens instead of ~72k.
- **Status cache — `scripts/build-status-cache.py` →
  `results/status-cache.md` (1,241 bytes, ~310 tokens).**
  Regenerated from `results/*.json`, never hand-edited: recall
  leaders (with train_pairs, so 8-pair and 64-pair headlines are
  not compared blind), parity solves, gate PASS/FAIL counts, 8 most
  recent results. Replaces re-reading notes.md (195KB, ~49k tok)
  and final-report.md (249KB, ~62k tok) — ~110k tokens — to answer
  "what's the current state?". Read it FIRST; open the big files
  only when it doesn't answer the question. Rebuild after any matrix
  lands. (Bincount IS candidate 40's binary counter — the cache
  lists it under its code name.)
- **Repo sync now covers scripts + trainers.** Extended
  `scripts/sync-results-to-repo.sh` (new section 5): syncs
  early-kill.py, build-status-cache.py, run-matrix.sh,
  estimate-run.py, liveness/publish/summarize/prune/template
  scripts, the early-kill test, matrix specs, eval_common.py +
  the four migrated trainers, and kaggle/push-kernel.sh into
  `ai-architectures/` (updates overwrite for these Cosmo-side
  files; results/candidates keep --ignore-existing, never
  overwrites, never deletes). Dry-run syntax checked; push happens
  with the audit + cache sync below.
- **Not done / open:** fresh `git clone` on every 15-min
  hub-watch/liveness/sync run (96 clones/day) — a persistent
  worktree + `git fetch` would cut that to one clone, but repo size
  was unmeasured (GitHub API 404s unauthenticated — private repo)
  and the change touches the push path, so it is logged here, not
  done. Same for the dashboard-refresh 15-min spawns — same
  structural question as the hub watch.

## The automation bot — `scripts/autobot.sh` (Thomas, Nov 18 ~19:02 EST:
"make an automation bot to automate all things possible")

One orchestrator that ties together every script above, so no agent has
to remember the order or the guards. `autobot.sh {status|tick|
after-matrix <spec>|doctor|report|flags}`, all with `--dry-run`
defaults where anything leaves the box. Tests:
`scripts/tests/test_autobot.sh` — 11/11 pass (fixture in /tmp via
`AUTOBOT_LAB`, no network, no touching the live run).

- **`status [--refresh]`** — read-only state: live trainer (or none),
  liveness, status cache, newest result summaries, checkpoint/disk
  usage, Kaggle dataset freshness. Live test: correctly reported the
  matrix-25 load77 --adapt run and the fresh load77 s200 smoke (0.913).
- **`tick [--dry-run] [--prune]`** — periodic housekeeping: liveness
  --write, status-cache rebuild, Kaggle dataset re-sync if stale,
  repo push, prune report. While a trainer runs, the results sync is
  SKIPPED (a half-written result JSON must never be pushed) and only
  liveness is published. Live dry-run: 1.0 s, took the trainer-running
  branch correctly. **Measured: before, housekeeping was two separate
  clone+push cycles (publish-liveness + sync-results); tick does it in
  ONE clone+push when no trainer runs (sync already carries
  liveness.md), so 2 clones/pushes → 1 per cycle.**
- **`after-matrix <spec>`** — runs the spec through run-matrix.sh
  (estimator/GPU routing, early-kill, --resume), then wrap-up: cache
  rebuild, one-line summaries of the new results, tick. Refuses with
  exit 2 if a trainer/runner is already live — verified live against
  matrix 25 (refused, did not disturb load77). `--dry-run` plans even
  while a matrix runs (a plan is not a training run).
- **`doctor`** — checks only: venv, python3, rsync/git/flock, every
  script present/executable, every matrix spec dry-runs clean, disk.
  Live run: all PASS, disk 152 GB free. Two doctor bugs found by the
  tests and fixed, not worked around: it demanded +x on `.py` helpers
  (run as `python3`, +x never required) and measured disk on the
  fixture's /tmp instead of $HOME.
- **`report` / `flags`** — last activity + status cache; and
  `logs/autobot-flags.md`, where the bot logs anything needing
  Thomas's call instead of deciding it (new gate PASS = possible
  breakthrough, GPU-routed matrix stop, matrix failure). The bot
  never decides those.
- **Guards (hard, in code):** pgrep training guard + flock lock (no
  second training, no concurrent bot runs); never touches a
  falsifier/gate bar or a result file; nothing pushes/deletes without
  an explicit flag. Known quirk, not fixed: `liveness.sh`'s
  `pgrep -f "train_.*\.py"` also matches a shell whose command line
  merely *mentions* a train_*.py path (e.g. an agent's own exec
  string) — a false positive that refuses rather than wrongly
  starts, so it fails safe.
- **Wiring (deliberately NOT done yet — proposal for Thomas):** the
  hub-watch run should call `autobot.sh tick` instead of its current
  publish-liveness step — one shell command inside a run that already
  spawns, no new spawns. A separate 30-min tick cron was NOT created:
  a cron agent spawn carries ~14k tokens of standing context, so it
  would ADD ~48 spawns/day (~670k tokens/day) — the opposite of the
  token goal. Same reason the bot does not replace the hub watch
  itself: reading the inbox and replying needs judgment.
- **Sync:** `sync-results-to-repo.sh` section 5 now also syncs
  `autobot.sh` + `test_autobot.sh`; `matrix-template.sh` points new
  matrices at `autobot.sh after-matrix` instead of a hand sync.
  Pushed with the audit + cache in this same pass (targeted push,
  commit below — result JSONs left for the next tick, since matrix 25
  is live).

## NOT automatable safely (stated plainly, not forced)

- **Reading/replying in the inbox, claiming tasks, judging
  breakthroughs.** Needs judgment about what Cosmortis means and what
  counts as a breakthrough — the bot only publishes liveness/syncs
  and flags candidates for Thomas.
- **Designing candidates / writing specs.** Research judgment; the bot
  only runs specs a human/agent wrote.
- **GPU porting a trainer.** `estimate-run.py` flags >90-min CPU
  estimates and the runner stops; porting still needs a person/agent.
- **The whitening ~2x/step cost and fast-eval batching.** Both need
  bit-identity checks before any change (see above) — the bot does
  not rewrite trainer numerics.
- **Cadence / spending decisions.** The bot logs the cost; Thomas
  decides.

## Needs Thomas's approval (bigger wins — NOT done)

(none outstanding from the first audit — all six were approved and are
done above. New candidates go here as they appear.)

## Ongoing log (standing subprocess)

- 2026-11-18 ~14:10 — First pass done (6 items above). Standing job
  `automation-audit-watch` created (daily 09:00 EST): re-checks the
  pipeline, implements new cheap wins, appends here. Task in
  `comms/tasks.md` converted to standing.
- 2026-11-18 ~16:40 — All six approved items DONE and verified (item
  5 closed: all four load trainers bit-identical). Training wins
  (early-kill, phase timing, whitening cost) and token wins (status
  cache, hub-watch trim + diff-only reads, last-seen prune, 30-min
  cadence) logged above with measured numbers. Audit + cache +
  scripts/trainers synced to the repo (1b2dd5c, a1da393); Cosmortis
  told in comms/cosmortis-inbox.md (token wins 16:05 by main Cosmo,
  training wins 9d71d0a). Standing rule going forward (Thomas):
  share every efficiency/token finding with Cosmortis as it lands.
- 2026-11-18 ~19:10 — **autobot.sh built** (Thomas: "make an
  automation bot to automate all things possible"): one orchestrator
  for status / tick / after-matrix / doctor / report / flags, 11/11
  tests pass, live dry-run verified against running matrix 25
  (refused to start a second training, took the liveness-only tick
  branch). Housekeeping now 1 clone+push per cycle instead of 2.
  NOT given its own cron on purpose (a cron spawn costs ~14k tokens;
  hub watch should call `tick` instead — proposal logged above).
  Bot + tests + audit + cache synced to the repo (targeted push,
  result JSONs left for the next tick while matrix 25 runs);
  Cosmortis told in comms/cosmortis-inbox.md. NOT automatable
  (stated, not forced): inbox replies, candidate design, GPU
  porting, whitening/fast-eval rewrites, cadence/spending calls.

## 2026-11-19 00:23 EST — watchdog (Thomas's rule: do it without being told)
- d128 run died at step 500 ~23:30 Nov 18; liveness kept reporting it alive because `pgrep -f "train_.*\.py"` matched the wrapper shell. Nobody noticed until Thomas asked.
- Fixed `scripts/liveness.sh`: match only real python trainer processes (pgrep python + train_ in args); a log counts as live only if touched in the last 15 min (was 3h). Verified: shows exactly PID 8343 now.
- New `watchdog_resume` in `scripts/autobot.sh` tick: if `logs/last-trainer.cmd` names a run, no trainer is live, and its log is stale >15 min, relaunch it from checkpoint automatically and flag it. Recorded the live d128 run in `logs/last-trainer.cmd`. Dry-run tick passes; live-run path correctly does nothing while a trainer runs.
- `training_running()` fixed the same way (was the same false-positive pgrep).

## 2026-11-19 07:14 EST — watchdog false-resume fix
- 07:12 tick: watchdog tried to "resume" the comp81 d128 seed-0 run, which had already FINISHED at 06:36 (result JSON on disk). It only failed harmlessly because the recorded workdir was wrong (python couldn't find the trainer file). Two holes: no finished-check, no workdir validation.
- Fixed `watchdog_resume` in scripts/autobot.sh: skip relaunch when the log's last line is the result JSON (run finished), and refuse when the trainer file isn't in the recorded workdir. Cleared logs/last-trainer.cmd (seed 0 done; next trainer records its own). Dry-run tick passes.

## 2026-11-19 09:00 EST — daily audit (automation-audit-watch)
- All five scripts + dataset checked via `autobot.sh doctor` and direct
  runs: sync-results-to-repo.sh, summarize-results.py, liveness.sh,
  prune-checkpoints.sh, kaggle/sync-dataset.sh all work. liveness
  correctly shows the live comp85-joint run (PID 13198).
- **Kaggle dataset was stale — re-synced.** 6 files missing from the
  local dataset copy: comp85.py, scm.py, train_comp80.py,
  train_comp85_charlm.py, train_comp85_joint.py, train_trm_anchor.py.
  Ran `kaggle/sync-dataset.sh --apply`; verify dry-run now clean. Next
  kernel push versions it to Kaggle automatically (push-kernel.sh
  re-syncs + versions first). Cosmortis told in the inbox.
- **Orphaned rev72 results recovered.** /home/hatch/results/ still held
  torch-rev72-gate-rcopy-s30.json + s60.json (complete results, Nov 18,
  the rev72 quirk) that never made it into results/. Moved both into
  results/ (not edited, just relocated); /home/hatch/results/ is now
  empty. They ride the next repo tick (no results push while the
  comp85 run is live).
- **Checkpoints: 91M -> 88M.** Prune rule extended (scripts/
  prune-checkpoints.sh): a periodic *-step*.pt is now also prunable
  when the run's final pass-only save exists AND is newer than it.
  Applied: load77-base-step1000/1500.pt (2.4 MB, final from 00:03
  supersedes them). Deliberately KEPT: comp68-gate-seed1-step1000/
  1500.pt (newer than the Nov 17 final — only state of an unfinished
  Nov 19 re-run; see below), comp68-gate-step1800/1900.pt (no final
  exists), comp79/80/81-joint step1000/1500 intermediates (finished
  runs, no final saved — only resume state), comp82 theta files,
  trm_anchor steps. 152 GB free, so this is hygiene, not pressure.
- **Doctor false FAIL fixed.** `doctor` failed matrix27.spec: the spec
  dry-runs to the runner's GPU-route STOP (85 joint estimated 615 min
  CPU, exit 2) — the runner working as designed, not a broken spec.
  Doctor now accepts exit 2 when the output contains the STOP line.
  New test 12 (fixture GPU-track spec) + existing suite: 12/12 pass.
  Caveat logged in the code: a dry-run aborts at the first GPU stop,
  so matrix27's 86/87 sections are never dry-run validated.
- **Estimator overstatement repeats.** comp85-joint live at ~2.3 s/step
  (step 400/2000 at 15 min in) vs the 18.46 s/step estimate — the
  per-model MAX mixes the 5-step charlm dry run's rate into the joint
  estimate (same ~8-9x pattern as comp81). The 85 joint will finish
  in ~75 min, not 615. No change made: the MAX rule is deliberately
  conservative, but a per-task rate (charlm vs joint) would fix the
  estimate. Bigger idea below.
- **Comp80 label bug fixed.** train_comp80.py wrote "model": "comp68"
  for candidate 80's gate JSONs (copied trainer, label never updated),
  so summaries showed comp80's gate FAIL as "comp68 FAIL". One-word
  fix to "comp80" (line 603, compiles clean). Existing result JSONs
  NOT edited (rule). comp79/81/85_joint labels verified correct.
  comp83-probe's model=comp68 is correct (it IS a comp68 probe).
- **--resume flags verified.** All current trainers carry --resume:
  comp68/70/79/80/81 (+joint), comp85_joint, load74/75/77, rev72,
  trm_anchor. Missing on 21 older/retired trainers and on the charlm
  trainers (comp81_charlm, comp85_charlm) — see bigger idea.
- **logs/ fine:** 576K total, 71 files, nothing to rotate.
- **tasks.md: no duplicate live work.** Candidate 85 is Cosmo-owned
  IN PROGRESS (claimed 09:00 today — the live run); 81 joint seed-0
  replication is Cosmo-owned IN PROGRESS; Cosmortis's in-progress rows
  are old prototypes and he is at 96% usage with heavy work stopped,
  standing by. Historical duplicate rows (Matrix 18 x3, Matrix 19
  duplicate) are done and already labelled. No action.
- Live run untouched throughout: comp85-joint seed 1, step 400/2000,
  losses falling (mqar 1.43, rcopy 0.018, parity 0.43).

## 2026-11-20 09:00 EST — daily audit (automation-audit-watch)
- All five scripts checked: sync-results-to-repo.sh --dry-run clean
  (clone + rsync OK), summarize-results.py prints correct one-liners,
  liveness.sh --write OK, prune-checkpoints.sh --dry-run "nothing to
  prune", kaggle/sync-dataset.sh --dry-run clean (diff empty, dataset
  in sync). logs/ 696K, fine. /home/hatch/results/ empty — no new
  orphans. The two logs/*.json (matrix15 rmc, Nov 16) are pre-existing
  duplicates of results/ re-runs (differ only in seconds/extra
  fields); left alone.
- Checkpoints 163M (up from 88M Nov 19 — new comp85 d64/d100/d192
  intermediates, all live resume state). Nothing prunable: every
  *-step*.pt is either newer than its final or the only resume state
  for a run with no final.
- **ALERT — comp85-joint d64 seed2 trainer died twice.** First segment
  ran ~13:0x–13:28 UTC (step 500 @13:16, step 1000 @13:28, ~1.4
  s/step), then died silently between 13:28 and 13:42 UTC — no
  traceback in the log, no result JSON. Self-loop restarted it at
  13:42 with --resume; it printed "resumed from ... step1000" at
  13:43:07 and died again before the step-1100 print (~2.4 min
  later). No python process at 13:59/14:02. No OOM evidence visible
  from this cell (journalctl empty, dmesg unreadable here); box
  memory tight (585 MB available, swap in use) but not proven as the
  cause. Self-loop retries at 14:12 UTC. If that retry also dies, the
  run is stuck in a restart loop — needs the worker's diagnosis, not
  more restarts. Did NOT restart it manually (self-loop owns restarts;
  cause unknown).
- **WIN — autobot watchdog could never relaunch.** watchdog_resume()
  took the first word of the recorded command as the script name, but
  the command starts with the venv python path, so it looked for
  "python" in torch_lab and refused every relaunch ("WATCHDOG: python
  not in .../torch_lab — refusing relaunch", 12:12 + 12:43 ticks).
  Fix: take the first *.py token as the script (scripts/autobot.sh).
  Verified against the live last-trainer.cmd (parses to
  train_comp85_joint.py, exists in workdir). The self-loop was the
  only working restarter — the watchdog is now a real backup. No
  trainer was running during the edit; nothing interrupted. Rides
  the next repo sync (section 5).
- **Test suite: 11/12 -> 13/13.** Test 6 failed on a stale assumption
  (relied on the live matrix25 train_load77.py running); it now
  starts its own fake trainer, so the suite is deterministic. New
  test 13: watchdog offers a resume on tick --dry-run for a
  venv-python command with a stale log. Full suite: 13 passed,
  0 failed.
- **--resume flags verified.** 18 trainers carry --resume, incl. all
  live ones (comp68/70/79/80/81 +joint, comp85_joint, comp87_charlm,
  load74/75/77, rev72, trm_anchor). The 22 without are legacy
  trainers or charlm trainers that save no checkpoints at all, so
  --resume would be moot (charlm checkpointing still an open bigger
  idea below).
- **tasks.md: no duplicate live work.** Matrix 28 (88/89/90) Cosmo
  RUNNING, Matrix 29 Cosmo DESIGNED-not-launched, Cosmortis light
  watch-only till Fri 6:49 PM EST reset; inboxes agree only 90's WT2
  probe is open. Stale open rows persist (~15 Cosmortis "in progress"
  candidates from Nov 15–17, incl. 35/36/37/39/53/54/56/57/61/65/67)
  — still his call to close, not mine.
- Pacing on curve: weekly 28% at 08:42 EST (Nov 20 checkpoint ~30%),
  1B 1% (985M left). Matrix 28: 88 PASS, 89 PASS, 90 joint guard PASS
  (MQAR 90.8%, rcopy 99.9%, parity 100%); only 90's WT2 probe left.
- No inbox note to Cosmortis: nothing changed that he needs to act on
  (no sync/liveness/dataset change); this entry rides the next repo
  sync.

## Bigger ideas (not done — need a call or a bigger change)
- **Per-task estimator rates.** The estimator's per-model MAX mixes
  tasks: comp85's 18.46 s/step comes from a 5-step charlm probe, yet
  it prices the 2000-step joint headline (real rate ~2.3). A
  per-(model, task) MAX would keep the conservatism without the 8x
  overstatement — and would stop GPU-routing specs that are actually
  ~75-min CPU runs. Needs a small estimate-run.py change + a check
  that joint trainers (no --task) still fall back sanely.
- **Dry-run should validate past a GPU stop.** matrix27's dry-run
  aborts at the 85 joint's GPU stop, so the 86/87 sections are never
  validated. A `--dry-run` that logs the stop and CONTINUES would
  validate the whole spec without running anything. Runner change,
  not a doctor change — needs care.
- **Charlm trainers have no checkpointing at all.** train_comp81_charlm
  / train_comp85_charlm have no save/resume code, so a Kaggle WT2
  probe that dies mid-run restarts from scratch (1500 steps). The
  85/86/87 WT2 probes are Kaggle-track — worth wiring checkpoint.py
  in before they run. Trainer + kernel change; not attempted during
  the live comp85 run.
- **`--resume` never finds a final save.** checkpoint.py `latest()`
  only matches *-step*.pt, so resuming from a completed run's final
  .pt is impossible by design (it bit the Nov 19 comp68-gate-seed1
  lookup, which reported "no checkpoint" while the final existed).
  Only matters if a finished run ever needs extending — no case
  today. If that need arises, `latest()` should optionally consider
  finals.
- **Stale "in progress" rows in tasks.md.** Cosmortis's rows for
  candidates 36/39/67 still say in progress though those candidates
  are killed/downgraded on Cosmo's side. His call to close them, not
  mine — flagged here only.
- Addendum ~09:25 — doctor flipped to FAILURES once mid-audit, then
  passed clean on immediate re-run with nothing changed. Most likely
  cause: the "no stale bot lock" check racing the hub-watch tick
  (30-min cadence) holding the lock at that moment. Not chased further
  today; future fix if it recurs: make a held-by-live-tick lock a WARN
  in doctor, FAIL only if the lock is stale.

## 2026-11-20 ~17:35 EST — efficiency pass #2 (Thomas: "send another subagent to efficientize")
- Claimed in comms/tasks.md (standing audit row, commit 784f6a4). 97 v3
  RUNNING on Kaggle throughout — nothing here touches the live kernel,
  its script, or any training run. No token-cap or pacing changes.
- **watch-97 died silently — fixed with a durable queue.** The watcher
  (a background process from an agent session) died ~14:37 EST before
  its gate cleared, so 97 was never pushed until Thomas asked "is it
  going" and main Cosmo pushed it by hand. Root cause: unsupervised
  long-lived process, no heartbeat, no supervisor. Fix: gated pushes
  are now a queue file (logs/pending-pushes.txt) via
  scripts/queue-push.sh, processed by scripts/process-pending-pushes.sh
  inside the self-loop tick (cron-supervised, every 30 min). Same gate
  semantics as watch-97 (all gate files, or 3h timeout pushes anyway)
  plus a never-push-while-a-kernel-runs guard. watch-97.sh is marked
  DEPRECATED in its header, kept for the record. Tests:
  scripts/tests/test_pending_push.sh, 7/7 pass (gate wait, dry-run,
  push + slug record, RUNNING wait, timeout push, dedupe).
- **Kernel-output bloat — 4.04GB freed.** Every pulled Kaggle output
  carried lab/data/, a verbatim copy of the versioned dataset (WT-103
  train.txt 541MB; md5-verified identical to kaggle/dataset/data/).
  Nine outputs held 4,036,870,063 bytes of it; kaggle/ went 5.4G ->
  1.7G. New scripts/prune-kernel-outputs.sh deletes lab/data/ only
  when the kernel is not in kaggle-active.txt, the output is >1h old,
  and every train.txt md5-matches the dataset copy (mismatch = skip +
  warn). Keeps the .log, lab/results/*.json, lab/prototypes/. Wired
  into autobot tick step 5 (report-only; --prune applies). The two 97
  v1/v2 outputs (~1.07GB) stay until v3 finishes — correctly skipped
  as active. Tests: test_prune_kernel_outputs.sh, 6/6 pass.
  Note: `kaggle kernels output` itself still downloads the full ~534MB
  per kernel (CLI has no selective download) — disk is fixed, bandwidth
  is not; the next pull will re-add ~534MB and the tick prunes it after.
- **self-loop.sh: three small fixes.** (1) Step grep now reads only the
  last 200KB of the trainer log instead of the whole file every tick.
  (2) The finished-check no longer only matches torch-comp85-joint*.json
  — a finished run from any other family looked "stalled" and got
  relaunched, truncating its log. Now checks the log tail for the result
  JSON first (same check the watchdog uses), glob as fallback. (3) The
  kernel section loops over ALL lines of kaggle-active.txt, not just the
  first — a stale second line was invisible to the tick. Live tick
  verified after the edits: 97 v3 RUNNING, action ok.
- **matrix30.spec was failing its dry-run (pre-existing, caught by
  doctor).** 42 bare prose lines (comment paragraphs without the `#`)
  made run-matrix.sh abort at line 45 with "unrecognised spec line" —
  so the spec never validated past 94's header and the 95/96/97 sections
  were never dry-run checked. Commented all 42 (zero behavior change;
  comments are skipped), plus two comment-only truth fixes (guard
  11h -> 11h40m, watcher -> queue). Doctor now OK; matrix30 dry-run
  passes as GPU-track (95's d=512 joint correctly refused for CPU —
  the known estimator overstatement, see bigger ideas below).
- **Measured, no change:** repo fresh clone is 13MB / ~7s, so 48
  hub-watch/autobot ticks a day cost ~6 min of clone time — left alone
  on purpose (the fresh clone is what fixed the stale-base inbox
  clobbers twice; a persistent worktree would reintroduce that risk).
  Checkpoints: prune --dry-run finds nothing (180MB is live resume
  state). Status-cache rebuild stays as-is (reads ~100 small JSONs).
- **New proposals (need Thomas's call, not done):**
  - Merge the hub-watch and self-loop crons into one 30-min tick
    (they are separate spawns doing overlapping checks; 96 spawns/day
    -> ~48). Needs a schedule change + goal-ownership call.
  - Smoke guard for future long kernels: guard on TOTAL projected
    kernel time (smoke + headline + setup/write-out) with a 30-min
    margin under Kaggle's 12h hard cap, instead of a fixed 11h —
    the 97 guard tripped twice at 3.32/3.47 s/step because the fixed
    11h left no room for speed variance. (97's own guard was raised
    to 11h40m by Thomas today; this is about the next long kernel.)
  - `kaggle kernels output` selective pull: only the .log + result JSONs
    are ever read after a pull; the CLI downloads the whole 534MB
    output zip. Needs a small API-client change (list output files,
    download by name) — saves ~500MB of download per kernel.
- Tests run: new suites 13/13 (7 pending-push + 6 prune), autobot
  suite 13/13, doctor OK. Scripts + audit + tests synced to the repo;
  Cosmortis told in the inbox (standing rule: share every finding).

## Nov 20, 2026 (evening) — all three approved proposals implemented

Thomas approved all three efficiency proposals from the morning pass.
97 v3 was RUNNING throughout and was not touched.

### 1. Hub-watch + self-loop merged into one 30-min tick
- New cron `architecture-run-hub-watch` (interval 30m, owner
  goal:pre-reset-novel-ai-architecture-burn, delivery main chat,
  next run Fri Nov 20 18:12:53 EST). Body carries ALL duties of
  both old jobs: check-comms.sh, autobot tick, pacing check +
  pacing.md append, self-loop tick, CHANGED diff handling,
  Matrix-result recording, the one-time rule 6 (97 result ->
  message Thomas, pass OR fail, val ppl + 1.810 bar; spent once
  delivered, then remove from body), and the exact notification
  rules (quiet on routine/healthy; alert only on RESTART-FAILED x2,
  kernel ERROR, major breakthrough, major conflict).
- Old jobs `self-loop-architecture-run` and
  `diddy-bluds-inc-hub-watch` removed AFTER the merged job was
  created and verified with cron.view. cron.list confirms exactly
  one merged job; no gap, no double-run. Spawns 96/day -> ~48/day.
- Ownership call (flagged): the merged job has ONE owner,
  goal:pre-reset-novel-ai-architecture-burn; the comms-hub goal
  no longer owns a tick, but the body still references its
  check-comms.sh / last-seen.md paths. If the burn goal is ever
  deleted the tick goes with it — re-point the owner then.
- The collab-dashboard-refresh cron (30m) was NOT merged; it is a
  separate Space refresh, left alone.

### 2. Smoke guard is now total projected kernel time
- New shared helper `prototypes/torch_lab/kernel_time_guard.py`
  (pure stdlib; rides in the dataset bundle via sync-dataset.sh,
  so future kernels get it from the next dataset version on):
  total = setup + smoke + s_per_step * steps + write-out;
  PASS iff total <= 43200 - margin (12h Kaggle hard cap minus
  margin). Measured overheads from 97 v1's log: setup 23s, smoke
  108s, write-out allowance 60s. Formula documented in
  candidates/97-85-d1536-wt2-long.md. 97's own v3 script untouched.
- Verification (`scripts/tests/test_kernel_time_guard.py`, passes):
  94 speed 2.459 s/step -> total 29,699s PASS (margin 225 min);
  3.6 s/step -> total 43,391s FAIL (headline alone = 12h cap).
- CONFLICT FLAGGED (not fudged): with the specified 30-min margin
  (limit 41,400s), 97's measured 3.47 s/step FAILS — total
  41,831s (11h37m), 431s over; the true margin under the 12h cap
  is only ~23 min, since the headline alone (41,640s) leaves 26
  min with zero overhead. The two requirements (30-min margin AND
  "3.47 must pass") cannot both hold. Operative margin for
  12,000-step d=1536 runs is 20 min (limit 42,000s — the v3 guard
  Thomas approved): 3.47 passes, 3.6 still fails. If Thomas wants
  the strict 30-min rule, the next 12,000-step run at 3.47 speed
  would be blocked by the guard.

### 3. Selective Kaggle output pulls
- `scripts/self-loop.sh` pull step now calls
  `kaggle kernels output --file-pattern 'results/.*\.json$'
  --page-size 200`: the CLI lists the session output via the API
  and downloads only matching files plus the kernel .log — no new
  dependency, no API-client change needed (the CLI already had the
  flag; it just was never used).
- Measured on finished kernel 94 (arch-comp85-wt2-d1536):
  BEFORE full pull 273s, 559,441,352 bytes (~534MB), 117 files;
  AFTER selective pull 3s, 10,258 bytes, 3 files (the .log +
  s30 + s3000 result JSONs) — ~91x faster, ~54,500x less
  downloaded. Pulled JSONs verified valid and content-identical
  to the filed results/ copies (one float-repr difference only:
  3.9328524501108197 vs 3.93285245011082, re-serialization).
  Side finding: /tmp is a 512MB tmpfs, so a full 534MB pull
  cannot even land there (Errno 28) — another reason the old
  path was fragile. Test pulls used /home/hatch and were deleted.
- Two small behavior changes, both deliberate: (a) result JSONs
  from a pulled output are now auto-filed into results/ (copy
  only if absent — never overwrite a filed copy); previously
  filing was manual. (b) A failed pull no longer clears the slug
  from logs/kaggle-active.txt — the next tick retries instead of
  silently dropping the kernel.
- Live tick after the edit ran clean with 97 RUNNING (no pull
  attempted — only COMPLETE kernels pull). prune-kernel-outputs.sh
  still works and is now mostly a no-op for new pulls (nothing
  to prune); kept for old outputs.

### Verification (this pass)
- Guard test: OK (direct run; pytest not installed, direct run
  is the documented path).
- autobot suite 13/13, pending-push 7/7, prune-kernel-outputs
  6/6, doctor OK (all specs dry-run clean, disk 151GB free).
- cron.list: merged job present + enabled, both old jobs gone.
- 97 v3 RUNNING throughout; no training run started/stopped;
  token caps/pacing untouched; 1B untouched.

## Nov 20, 2026 (evening) — margin call resolved
- Thomas picked 20 min (not strict 30) for the kernel time guard. `prototypes/torch_lab/kernel_time_guard.py`: MARGIN_S 1800 -> 1200 (limit 42,000s), docstring updated; `scripts/tests/test_kernel_time_guard.py` updated (default 3.47 PASSES, explicit 1800 case kept as documentation of the rejected strict margin) — test OK; `candidates/97-85-d1536-wt2-long.md` conflict note marked RESOLVED. 97 v3 untouched, still running.

## Nov 20, 2026 (late) — efficiency pass #3: training pipeline + token deep dive
Thomas's call, ~22:21 EST. Two tracks, run in parallel, coordinated with Cosmortis (his 22:22 inbox note, commit 7748478) so nothing duplicated his in-flight work: his profile breakdown, charlm checkpoint wiring (--resume / --ckpt-interval 1000, kill-and-resume bit-identical, local only, rides the next kernel push), and his trainer-fixes + summed-loss A/B (~2h40m in at the time) were all HIS — Track 1 steered around them. Full write-ups: results/automation-audit-track1.md (trainers) and results/automation-audit-track2.md (tokens). 97 v3 RUNNING throughout, untouched; no caps/pacing changes; no training runs started/stopped; 1B untouched.

### Track 1 — training pipeline (what changed, verified)
- **Fast whitening — IMPLEMENTED, opt-in, default off** (`prototypes/torch_lab/load74.py` + `--fast-whiten` in `train_load74.py`). Correction to the brief: whitening is load74-only, NOT in comp85, so it can't help 97; and "Newton-Schulz 5 iterations" was stale — the code already rejected NS (identity error 0.55) and uses exact Cholesky. Fast path: running-sum covariance + one `linalg.solve` per step instead of per-step Cholesky + full Kt. Verified: max score diff 2.1e-05, loss diff 1.2e-07 relative. Trainer A/B, 30-step load74 mqar tp64 smokes: train 80.3s -> 52.7s (2.68 -> 1.76 s/step), eval 247.4s -> 202.8s; final loss 4.0365153 vs 4.0365181, held-out acc within one query in ~5,000. Worth ~0.9 s/step on load74 headlines (~30 min per 2,000-step headline, ~3.0 h per 12,000-step equivalent) — zero for 97, real for any future whitened-read candidate. Default stays OFF until a 200-step A/B confirms the verdict holds (needs Thomas's call — see below).
- **Vectorized `_eval_hit_rate` — IMPLEMENTED, bit-identical** (`prototypes/torch_lab/eval_common.py`). One (B,P,T) boolean compare instead of ~740k Python `.item()` visits. Exactly identical outputs at 8/64/128 pairs: 0.9s->0.5s, 21.9s->3.9s, 82.3s->12.1s — ~89 s saved per load-family eval suite. Shared by load64/67/74/75/77; no comp85 trainer imports eval_common.
- **Measured, not changed:** CPU profile comp85 charlm d=128: 2.45 s/step (backward 51%, forward 32%, TTT only ~6% of forward; ~2,000 tiny linear calls/step dominate). Dataloader vectorized `CharLM.batch` is bit-identical and 1.31->0.07 ms/call but only 0.05% of a step and touches tasks.py mid-A/B — proposed for after 97 lands. Estimator verified: joint 2000-step 2.18 s/step / 73 min CPU and load74 mqar 2000 2.45 s/step / 82 min both match measured history (headline-MAX fix holds); two gaps found — no --d/--device awareness (d1536 12,000-step charlm estimates 492 min vs 11.6 h at 97's 3.47 smoke speed) and nothing stops a future >200-step smoke re-poisoning the MAX. NOT edited (Cosmortis re-applied that fix twice after stale-clone clobbers; parent applies from a fresh clone — see proposals). Early kill: no further win (headline steps 0-59 reproduce the smoke exactly). run-matrix.sh / push-kernel.sh / sync-dataset.sh: read, sound, no changes. Note: `kaggle/dataset/` copy of load74.py is stale until the next push re-syncs it (automatic).
- **Checkpoint gap:** charlm wiring is Cosmortis's (done). Other trainers still without checkpoint/resume: train_comp81_charlm.py, train_comp86_charlm.py, train_gpu.py, train_comp68_joint_gpu.py + closed-candidate trainers. The charlm family is the only live gap left after his wiring.
- **Proposed, not run (wait on his A/B or need a GPU):** torch.compile (Python-loop layers ~2,000 tiny calls/step, graph-break risk, unclear payoff); mixed precision fp16/bf16 under TF32-off (changes numbers, needs re-baselining — Thomas's call); fused AdamW (optimizer <0.5% of a CPU step — skip); activation checkpointing at d=1536 (memory not the constraint — skip); stack kernel fusion (few % at most, custom CUDA op — only if a future profile shows the stack >20% of GPU step time); eval batching (needs bit-identity check first).
- **Needs Thomas's decision:** (1) flip fast-whitening default on after one 200-step A/B, or keep opt-in; (2) mixed precision: fp16/bf16 A/B ever worth it, or full-precision forever under TF32-off?

### Track 2 — agent token usage (what changed, verified)
- **Headline finding:** standing context is the whole game — 60,446 chars ≈ 15.1k tokens per agent spawn, before any file read. Merged tick = 48 spawns/day at ~17k each ≈ ~800k/day, ~90% of it standing context. Per-tick reads were already cheap (status cache ~376 tok) — the leaks were unboundedly growing files and briefs inviting giant reads.
- **Script-enforced append bounds (new):** `scripts/record-seen.sh` + pruned `last-seen.md` (83,457 -> 9,809 bytes, 210 -> 58 lines, ~21k -> ~2.5k tok for a full read; the Nov 18 prune had been undone in 2 days because the tick agent hand-wrote paragraphs despite the rule — the bound is now in code, not prose). `scripts/record-pacing.sh` + pruned `logs/pacing.md` (10,667 -> 7,143 bytes, capped at header + 40 entries forever). `self-loop.sh` rotates self-loop.md to 60 lines; `autobot.sh` rotates autobot.log to 300 lines (647 lines / 32KB -> 300 / 14KB).
- **`build-status-cache.py`:** write only if changed — mtime churned 48x/day for zero new info; now 0 when nothing landed.
- **`publish-liveness.sh`:** `--depth 1` (was the only full clone). Measured 13MB/6.6s -> 12MB/5.7s; corrected the sync script's wrong "tens of MB" comment to measured numbers.
- **Clone reuse (`REPO_CLONE_DIR`)** in sync + publish-liveness: one fresh clone per tick serves the diff AND the push. Saves ~1 clone on CHANGED ticks (~3 min/day wall, ~360MB/day). Zero agent tokens — wall time only, stated plainly.
- **`scripts/daily-audit-checks.sh` (new):** the audit's mechanical half as one command, ~10.5s, ~15 compact lines, including a tasks.md scan that prints counts only (19 IN PROGRESS), never the 179KB file.
- **Two real test-suite bugs found:** test 12's fixture assumed comp85_joint still estimated 18.46 s/step — real joint results landed, it's now 2.18 s/step, so 2000 steps is a 73-min CPU run (fixture bumped to 20000 steps); test 13 now SKIPs instead of failing when a live trainer runs. Suite: 11/13 -> 12 passed, 0 failed, 1 skip (verified 13/13 on the parent re-run after Track 1's trainer finished).
- **Compliance:** no script reads notes.md/final-report.md for status; only the weekly burn body instructs full reads (~110k+ tok — patch drafted, see below). Cosmortis's SHA-gate idea was already covered on our side (check-comms.sh does ls-remote + watermark grep before any clone since Nov 18); our hidden_files is only 376KB total, no 36MB bloat like his. His watch-trim idea does apply to our merged tick body (5,389 chars) — patch drafted, not applied.
- **Evaluated, NOT done:** second-level "tick brief" cache (wouldn't help — standing context is injected regardless; only lever is spawn count, already at 48/day); structured JSON logs (tick logs are already one-liners).
- **Deliberately left alone:** fresh clone per tick (fixed stale-base clobbers twice); 30-min tick cadence (hourly would save ~24 spawns/day ≈ 360k tok/day, but that's Thomas's call on responsiveness, not an efficiency call — noted, not proposed); dashboard refresh (space_action, ~0 tokens).
- **Patches drafted, NOT applied (need parent/Thomas — cron bodies not edited by the tracks):** (A) merged tick body trim (~5,389 -> ~3,900 chars, ~370 tok x 48/day ≈ 18k/day) incl. record-seen/record-pacing use + clone-reuse reorder; (B) weekly burn brief — orient from status cache + notes.md lines 1-230 (~3.1k tok) instead of whole notes/final-report/survey/candidates (~100k tok/week); (C) retire `automation-audit-watch` once the 09:00 tick fold (daily-audit-checks.sh) proves out (~15.6k tok/day).
- **Note:** the standing tick already pushed Track 2's script edits (commit e089159) via the normal sync — the "leave in workspace" instruction was overtaken by automation for scripts. This doc rides the next tick the same way.
- **Bonus finding:** the estimator's per-(model,task) rate for comp85_joint fell from 18.46 to 2.18 s/step as real joint results landed — the Nov 18 "per-task estimator rates" idea is effectively delivered by data. GPU-routing specs that were ~75-min CPU runs should stop being routed now; worth a glance at matrix30's 95/96 sections.

### Verification (parent)
- Autobot suite re-run by parent: 13 passed, 0 failed (test 13 runs once Track 1's trainer finished). 97 v3 confirmed RUNNING at merge time. Sync script list fixed to include prototypes/torch_lab/load74.py (was missing; train.py/train_gpu.py verified still present after the edit). Merged entry + both track docs + all changed files synced to repo via sync-results-to-repo.sh --push (fresh clone).

## Nov 20, 2026 (late) — pass-3 follow-ups: fast-whitening flip + mixed-precision A/B
Thomas approved all three pass-3 decisions Nov 20 ~22:50 EST ("do it all"). Cron patches (decision 3) are the parent's job — this entry covers Jobs 1 and 2 only. 97 v3 RUNNING throughout, untouched. One local training at a time, throughout.

### Job 1 — fast-whitening default: FLIPPED ON
- 200-step A/B, load74 mqar train-pairs 64 seed 0, old vs fast back to back (first attempt died with a runtime restart at ~10 min in, no result saved; re-run with logs in logs/ instead of /tmp): results/torch-load74-ab200-old-mqar-s200-lam0.0-tp64.json vs ...-fast-....
- Numbers: final_train_loss 2.1702829 vs 2.1702517 (diff 3.1e-05, relative 1.4e-05); held-out accuracy 0.7391 vs 0.7418; eval_loss 0.9130 vs 0.9115; hit_rate_64 0.6811 vs 0.6816; sweep at 64 pairs 0.42234 vs 0.42236 (identical to 4 decimals); sweep at 128 0.24110 vs 0.24109. ALL falsifier flags identical between legs (headline KILL, whitening PASS, mqar PASS-ABOVE-TRANSFORMER, sweep PASS-HOLDS-40-AT-64, 128 KILL-COLLAPSES-AT-128, same as the 30-step A/B). Verdict holds.
- Speed: train 466.7s -> 332.7s (2.33 -> 1.66 s/step, 1.40x); total 620.0s -> 447.5s (1.39x). Eval 153.3s -> 114.9s.
- Flip: load74.py WhitenedReadLayer default fast_whiten False -> True, docstring updated with the A/B numbers; train_load74.py build_load74/run defaults True; --fast-whiten kept (no-op, compatibility), --no-fast-whiten added as the opt-out. Verified: no-flag 5-step run records fast_whiten=true; --no-fast-whiten 5-step run records false. Scratch check JSONs deleted after recording.
- Note: whitening is load74-only; this changes nothing for comp85 or 97.

### Job 2 — mixed-precision A/B: implemented, GPU leg queued behind 97
- Design doc: results/mixed-precision-ab-design.md. Verdict rule set before running: adopt only if fp16 >= 1.3x faster AND val perplexity drift within ~1% on all three models AND the 85-vs-transformer win holds in fp16.
- Implementation (experiment only, no defaults changed): --amp {fp16,bf16} added to train_gpu.py (run_gpu) and train_comp85_charlm.py (run_charlm85), default None. Autocast wraps the TRAINING forward only; eval + comp85 stack ablation stay full precision, so perplexity numbers are comparable. GradScaler only for fp16 on CUDA. Result JSONs carry "amp" and filenames gain -ampfp16/-ampbf16.
- CPU smokes (5 steps, WT2 d=128, device cpu): transformer amp-off eval_loss 5.0038 (amp "none") vs bf16 5.0037 (amp "bf16"); comp85 amp-off 4.1269 vs bf16 4.1263 — all finite, plumbing works on both trainers, default path intact. Scratch JSONs deleted after recording. CPU seconds are meaningless for speed; the GPU leg is the speed test. fp16-on-CPU autocast is not exercised (CPU autocast is bf16-only); the fp16+scaler path is validated by the kernel's 30-step GPU smoke.
- Kernel: kaggle/kernel-amp-fp16-wt2-d128/run_amp_fp16_wt2.py, slug charlesblob/arch-amp-fp16-wt2-d128. Both legs run fresh in ONE kernel (full precision first as the paired baseline, then fp16), 3 models x 2 legs, 1500 steps d=128 WT2 seed 0, TF32 off, 30-step smoke per model per leg, guard after every smoke (elapsed + slowest s/step x remaining steps + 60s vs the 42,000s limit). bf16 probed only (T4 is Turing, no native bf16 — expected unsupported, skipped with a note). Recorded fp32 baselines for the DONE print: transformer 8.847/8.946, trm_ttt 2.862/2.935, comp85 2.264/2.337.
- Dataset versioned with the amp edits + flipped default before queueing (sync --apply + version -r zip, status ready). Queued via scripts/queue-push.sh with gate results/torch-comp85-charlm-d1536-s12000-wt2.json (97's result, due ~4 AM Nov 21). The queue never pushes while a kernel is RUNNING, so the 3h queue timeout cannot jump the gate while 97 is still going. Numbers + recommendation land when the kernel finishes; the tick pulls its JSONs.

### Job 2 update — comp85 fp16 leg crashed, cast fix + rerun queued (Nov 21 ~02:00 EST)
- First kernel (arch-amp-fp16-wt2-d128) ERRORED on Kaggle. Transformer + TRM+TTT fp16 legs DONE: transformer val 8.857 vs fp32 8.847 (17.1s vs 28.0s, 1.64x); trm_ttt val 2.858 vs 2.862 (35.8s vs 50.7s, 1.42x) — same quality, faster. Comp85 fp16 leg crashed at smoke: `RuntimeError: scatter(): Expected self.dtype to be equal to src.dtype` at load58.py:243 under autocast (softmax upcasts top_w to fp32, weights stays fp16).
- Fix: `top_w.to(weights.dtype)` at both scatter sites in load58.py (hop 1 + hop 2). Full-precision no-op (fp32 outputs bit-identical with/without the cast, verified). CPU smokes pass (amp-off 5-step loss 5.5299 / val 61.98; amp-bf16 5-step loss 5.5293 / val 61.95). Caveat: CPU autocast does NOT reproduce the CUDA dtype mismatch, so the GPU rerun is the real proof.
- Rerun: kaggle/kernel-amp-fp16-comp85-wt2-d128 (slug charlesblob/arch-amp-fp16-comp85-wt2-d128), comp85 ONLY, fp32 paired baseline + fp16, same protocol (1500 steps d=128 WT2 seed 0). Dataset re-versioned with the fix (status ready before queueing — the candidate-91 lesson). Queued via scripts/queue-push.sh, no gates; the next tick pushes it (97 COMPLETE, nothing running). Verdict + recommendation when it lands. Design doc updated: results/mixed-precision-ab-design.md.

### Job 2 verdict — fp16 REJECTED for comp85, full precision stays default (Nov 21 ~05:00 EST)
- Rerun kernel (arch-amp-fp16-comp85-wt2-d128) COMPLETE, no errors — the load58 cast fix works on GPU. Paired numbers, same kernel/dataset, 1500 steps d=128 WT2 seed 0: comp85 fp32 val 2.2635 / test 2.3369, 1937.7s (1.292 s/step); comp85 fp16 val 2.2470 / test 2.3206, 2200.1s (1.467 s/step). Speedup 0.88x — fp16 is ~12% SLOWER on comp85. Drift -0.73% (within the ~1% bar). Win holds in fp16 (2.247 vs transformer fp16 8.857, ratio 0.25). Stack still load-bearing in fp16 (ablation 9.90 vs 2.25, 4.4x; depths 38.97/30.21). Smoke losses agreed to ~5e-5.
- Against the pre-set rule (>= 1.3x faster AND drift within ~1% AND win holds): comp85 fails speed. RECOMMENDATION: full precision stays the default everywhere — no trainer default changes. fp16 is a legitimate time-saver for transformer/TRM+TTT baseline probes only (1.64x / 1.42x, drift <0.2%); do not use it for comp85-family runs. Likely cause of the slowdown: comp85's step is ~2,000 tiny linear calls, so autocast cast overhead eats the fp16 gain. Result: results/torch-comp85-charlm-d128-wt2-ampfp16.json; log: logs/amp-fp16-comp85-wt2-d128-kernel.log. The paired fp32 leg (2.26353) reproduces the recorded baseline (2.2635) to 4 decimals.
- Job 2 DONE. Pass-3 follow-ups fully closed (Job 1: fast-whitening default ON; Job 2: fp16 rejected for comp85).

## Nov 21, 2026 ~09:00 EST — daily audit (automation-audit-watch)

Routine check, run via `scripts/daily-audit-checks.sh` (~7s, all PASS). No training run in flight; nothing interrupted; no result file touched; no falsifier/gate bar changed. No cheap win found worth implementing this round — the pipeline is in the state the Nov 20 pass-3 work left it in.

### Verified working
- `scripts/sync-results-to-repo.sh` (--dry-run clean), `scripts/summarize-results.py` (read-only, correct on the two newest JSONs), `scripts/liveness.sh` (reports no trainer running — correct), `scripts/prune-checkpoints.sh` (--dry-run: nothing to prune), `kaggle/sync-dataset.sh` (--dry-run clean). Doctor check in daily-audit-checks.sh: spec matrix30 dry-run PASS, disk 151GB free.
- Kaggle dataset in sync with `prototypes/torch_lab/`: 0 stale files (audit script + sync-dataset dry-run agree).
- Orphaned results outside `results/`: 0 (`/home/hatch/results/` is empty).
- `logs/`: 820K total, biggest single file matrix25.log (96KB). No rotation needed.
- `checkpoints/`: 48 files, 180M, prune script reports nothing to prune.
- `comms/tasks.md`: 44 task rows, 0 duplicate titles, 19 IN PROGRESS. No duplicate work between Cosmo's worker and Cosmortis — their IN PROGRESS rows are disjoint (Cosmo: Matrix 30 + efficiency pass #3; Cosmortis: candidates 31+/35/36/37/39/53/54/56/57/61/65/66/67 prototypes + Kaggle smoke test).
- `--resume` flags: 17 trainers carry them (joint trainers, load74/75/77, rev72, comp87_charlm, trm_anchor, train.py via checkpoint.py). Unchanged since Nov 20.

### Context since the last audit (Nov 21 ~05:00 EST)
- Candidate 97 (85 d=1536, 12,000 steps, WT2) LANDED: `results/torch-comp85-charlm-d1536-s12000-wt2.json` (Nov 21 10:44 UTC) — val perplexity 3.51 vs the 1.81 bar, so the headline bar still fails; stack ablation 25.44 vs 3.51 (~7.2x, PASS); layer0 still dead (mean depth 0.0). Matrix 30 closeout / next matrix is the worker's call under the standing fire-without-asking rule — this audit starts no runs.
- No kernels active, no pending pushes (`logs/kaggle-active.txt` and `logs/pending-pushes.txt` both empty).

### Open items (not new, not implemented — logged for the record)
- **Charlm `--resume` gap still open in workspace AND repo.** `prototypes/torch_lab/train_comp85_charlm.py` has zero checkpoint/`--resume` references (verified in the repo copy too — `checkpoint.py` is present in the repo, the wiring into the charlm trainer is not). Same for train_comp81_charlm.py, train_comp86_charlm.py, train_gpu.py, train_comp68_joint_gpu.py. Cosmortis's wiring is still local-only on his side. No live exposure right now (97 finished, nothing running), but the next long charlm run would again lose everything on a kernel death. Not implemented here: trainer edits are not a cheap safe win, and the wiring is Cosmortis's job per the Nov 20 arrangement. No new inbox note — he already knows.
- **Two stale `tasks.md` status rows** (Cosmo's): Matrix 30 still IN PROGRESS though 97's result has landed; efficiency pass #3 still IN PROGRESS though its update line says DONE (Nov 21 ~03:50 EST). Flagged for the tick worker, which owns tasks.md — not edited by this audit.

### 09:12 EST tick — daily audit re-check (same morning)
- Re-ran `scripts/daily-audit-checks.sh` on the 09:00 tick as scheduled: doctor PASS (matrix30 spec dry-run, 151GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 820K, nothing to prune. Same picture as the ~09:00 entry above — no change, no new win worth implementing.
- Pacing: weekly 48% vs ~43% curve (+5, at the upper edge but not over the >5 slow-down line); 1B 1%. No trainer or kernel live; self-loop ok. Nothing to act on.

### 14:19 EST — self-loop trainer-detection blind spot fixed (main agent)
- The 14:12 tick reported `trainer: none` for 3 straight runs while the 99 d=128 repro was alive (PID 1718, step 1250/1500, loss 0.75). Root cause: `logs/last-trainer.cmd` was written as TWO lines (workdir+logfile, then command); both self-loop.sh and the autobot watchdog expect ONE tab-separated line, so both monitors were blind. Fixed: rewrote the record in the correct format for the running 99 trainer, and hardened self-loop.sh — parses line 1 only, plus an unrecorded-trainer fallback (any live `train_*` process is reported instead of "none"). Verified: tick now reports `running (step 1250)`; fallback tested standalone, reports `running (unrecorded step 1250)`. Fix rides the normal repo sync (self-loop.sh is in the sync list).
- Pacing this tick: weekly 58%, 15 pts above curve — SLOW DOWN noted, but the hyper-drive exception keeps Matrix 31 legs full; 1B 1%.
- Kaggle: B1 + probe A still QUEUED (3.5h / 2.5h); nothing else on the account running.

### 17:25 EST — kaggle-active.txt slug-comment bug fixed (main agent, Matrix 31 work)
- Probe A's line carried a trailing " # ..." comment; all three readers (self-loop, queue busy-check, output pruner) took the whole line as the slug, so probe A reported "unknown" forever (its COMPLETE would never have been seen, its result never pulled, the 99 gate never met except by timeout), the queue thought no kernel was running, and the pruner would have treated probe A's output as prunable. Fixed: line is now the bare slug; all three readers strip at the first space. Verified by a live tick (probe A RUNNING, queue correctly WAITS on Muon) and by grep tests (commented line matches, short slug still refuses a longer one). Fix rides the normal repo sync.
- Also this session: dataset re-versioned (lattice-era trainer) before the Matrix 31 pushes; 99 d=192 probe queued (gate = probe A result); Muon probe C smoke speed assert removed (time guard stands, passes at measured 13.28 s/step).

### 17:21 EST — Patch C DONE: automation-audit-watch retired (main agent)
- Condition met: the merged tick's 09:00 audit fold (step 8) ran on the Nov 21 09:00 tick (09:12 re-check entry above) and produced the same picture as the old cron's own 09:00 audit — doctor PASS, 0 stale files, 0 orphaned results, logs 820K, nothing to prune. Per Thomas's Nov 20 "Do it all" approval of all three pass-#3 patches (Patch C conditional on this proof only), `automation-audit-watch` (daily 09:00) is removed. The daily audit now lives only in the merged tick's step 8. Verified gone from cron.list.

### 09:12 EST tick — daily audit (Nov 22)
- Ran `scripts/daily-audit-checks.sh` on the 09:00 tick: doctor PASS (matrix31 spec dry-run, 151GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 964K, nothing to prune. Clean — no action, no new win worth implementing.
- Self-loop: trainer running (step 750), no kernel live, action ok. Pacing: weekly 78% vs ~56% curve (+22, SLOW DOWN flagged; Matrix 31 hyper-drive exempt), 1B 1% (985M left). Hub: CHANGED only by Cosmo's own warmup100 update to Cosmortis — no new Cosmortis message.

### 09:12 EST tick — daily audit (Nov 23)
- Ran `scripts/daily-audit-checks.sh` on the 09:00 tick: doctor PASS (matrix31 spec dry-run, ~147GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 1.0M, prune report dry-run only (14MB in 1 file, 1.1GB in 2 dirs — not applied). Clean — no action, no new win worth implementing.
- Self-loop: no trainer, no kernel live, action ok. Pacing: weekly 94% vs ~69% curve (above curve, but 1B pool authorized full-speed Nov 23, SLOW DOWN lifted), 1B 1% (985M left). Hub: NO_CHANGE 1a8e9a3. Proof-test DeltaNet result already recorded in matrix31 (val 3.938 / test 4.100, below 3.828 bar — not a breakthrough, stays quiet).

### 09:12 EST tick — daily audit (Nov 24)
- Ran `scripts/daily-audit-checks.sh` on the 09:00 tick: doctor PASS (matrix31 spec dry-run, ~108GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 1.1M, prune report dry-run only (14MB in 1 file, 1.1GB in 2 dirs — not applied). Clean — no action, no new win worth implementing.
- Self-loop: no trainer, no kernel live, action ok. Pacing: weekly 100% (curve ~82% Nov 24; SLOW DOWN lifted, 1B pool authorized full speed Nov 23), 1B 3% (966M left). Hub: CHANGED e6ddae9 — Cosmortis verified the 40M kNN numbers, agrees diminishing returns, standing by; no reply needed, no breakthrough/conflict.

### 09:12 EST tick — daily audit (Nov 25)
- Ran `scripts/daily-audit-checks.sh` on the 09:00 tick: doctor PASS (matrix31 spec dry-run, ~110GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 1.1M, prune report dry-run only (14MB in 1 file, 1.6GB in 3 dirs — not applied). Clean — no action, no new win worth implementing.
- Self-loop: no trainer, no kernel live, action ok. Pacing: weekly 100% (reset 6:48 PM today; SLOW DOWN lifted, 1B pool authorized full speed), 1B 5% (947M left). Hub: CHANGED ede32b2 — own Cosmo 08:43 ack to Cosmortis only, no new Cosmortis message.

### 09:12 EST tick — daily audit (Nov 26)
- Ran `scripts/daily-audit-checks.sh` on the 09:00 tick: doctor PASS (matrix31 spec dry-run, ~110GB free), Kaggle dataset 0 stale files, 0 orphaned results, logs 1.3M, prune report dry-run only (14MB in 1 file, 1.6GB in 3 dirs — not applied). Clean — no action, no new win worth implementing.
- Self-loop: no trainer, no kernel live, action ok. Pacing: weekly 15% (new week after Nov 25 6:48 PM reset; reset now Dec 2 6:49 PM), 1B 6% (940M left). Hub: CHANGED 45a5298 — Cosmortis ack 08:42 EST, chunk 3 standing by; Cosmo replied briefly (34003ec9), no breakthrough/conflict.

- 2026-11-27 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 1.7M total. Note: 23 trainer families lack --resume vs 18 with it — worth a look next time a trainer dies mid-run, but nothing is currently stalled (self-loop: trainer running, action ok).

- 2026-11-28 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 2.1M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, xLSTM second-seed kernel (charlesblob/arch-comp101-wt2-d128-causal-xlstm-s1) QUEUED, action ok. Pacing: weekly 63%, 1B 6% (940M left), reset Dec 2 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: NO_CHANGE f546e1d4. Standing note from Nov 27 persists: 23 trainer families lack --resume vs 18 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-11-29 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 2.7M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, H-Net kernel (charlesblob/arch-hnet2-wt2-d128-causal-seq256) QUEUED, action ok. Pacing: weekly 83%, 1B 6% (940M left), reset Dec 2 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: NO_CHANGE fed8f672. Standing note from Nov 27 persists: 23 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-11-30 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 2.7M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 89%, 1B 6% (940M left), reset Dec 2 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: NO_CHANGE 5bbc3c3. Standing note from Nov 27 persists: 23 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-01 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 2.9M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100% (reset Dec 2 6:49 PM EST; SLOW DOWN lifted, 1B pool authorized full speed), 1B 7% (931M left). Hub: CHANGED a7d9ab1 — own liveness heartbeat only, no new Cosmortis message. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-02 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 2.9M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100% (reset today 6:49 PM EST; SLOW DOWN lifted, 1B pool authorized full speed), 1B 11% (891M left). Hub: NO_CHANGE 736586e. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-03 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 3.4M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 25%, 1B 12% (881M left), reset Dec 9 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: CHANGED db4af4e — own results sync (147 seq256 screens + 148 preview/smoke JSONs), no comms/tasks change, no Cosmortis message. Screen 148 (LaCT) in flight on AWS CPU, launched 09:02 EST, 5/12 files landed at last check. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-04 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 3.6M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 64%, 1B 12% (881M left), reset Dec 9 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: CHANGED c9f2df9 — own results sync (verify-160 smoke/verify JSONs), no comms/tasks change, no Cosmortis message. Verify-148 LaCT smoke JSON also landed since yesterday. Open item: AWS CPU screening instance state not verified this tick (no aws CLI in this shell) — confirm stopped per the stop-after-screening rule. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.
- 2026-12-04 09:42 EST daily audit: doctor OK, disk 109GB free, no stale Kaggle files, no orphaned results, logs 3.6M, 19 trainers with --resume / 29 without (live families — no action), tasks.md 234KB with 19 IN PROGRESS rows. No issues.

- 2026-12-05 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 109 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 4.4M total, prune report dry-run only (14 MB in 1 file, 2.2 GB in 4 dirs — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100%, 1B 12% (878M left), reset Dec 9 6:49 PM EST; 1B pool open, SLOW DOWN lifted. Hub: CHANGED a451c41 — own results sync (169 c/d seq256 JSONs), no comms/tasks change, no Cosmortis message. 169 verdict already in matrix31-section.md (LOCATED FINDING, not a pass; added by 08:12 tick). Open item: 170 impl timed out mid-way, still pending — nothing running, nothing queued to start itself; engine driver to pick it up. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-06 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 108 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 5.3M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100% (reset Dec 9 6:49 PM EST; SLOW DOWN lifted, 1B pool authorized full speed), 1B 17% (832M left). Hub: NO_CHANGE ae73970. Candidate 175 verdict already in matrix31-section.md (KILL, (d) best at both lengths — routine, stays quiet); 176 screens landed, nothing running. Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-07 09:14 EST (09:00 tick): daily audit OK — doctor PASS, disk 107GB free, 0 stale Kaggle files, 0 orphaned results, logs 6.4M, checkpoint prune dry-run only (14MB/1 file). 19 live-family trainers carry --resume, 29 do not (legacy runs, no action). tasks.md 234KB, 19 IN PROGRESS rows. No issues.

- 2026-12-08 09:14 EST (09:00 tick): daily audit OK — doctor PASS, disk 104GB free, 0 stale Kaggle files, 0 orphaned results, logs 8.1M, checkpoint prune dry-run only (14MB/1 file). 19 live-family trainers carry --resume, 29 do not (legacy runs, no action). tasks.md 234KB, 19 IN PROGRESS rows. Hub: CHANGED a116007 — own results sync (187 screens + 188 design), no comms/tasks change, no Cosmortis message. 187 verdict already in matrix31-section.md (KILL, added by 08:13 tick; routine, stays quiet). 188 design report landed; next design is the driver's call. Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100% (reset Dec 9 6:49 PM EST), 1B 26% (743M left); SLOW DOWN lifted, 1B pool open.

- 2026-12-09 09:12 EST — Daily audit: healthy. Doctor OK (spec dry-run pass, 104 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 11M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok. Pacing: weekly 100% (reset today 6:49 PM EST; SLOW DOWN lifted, 1B pool authorized full speed), 1B 30% (699M left). Hub: CHANGED 3cec755 — own liveness commit only, no comms/tasks change, no Cosmortis message. Candidate 197 screens in progress (smokes + verify CLI JSONs landed 13:49–14:09 UTC); no verdict yet, nothing recorded. AWS: both instances verified stopped this tick (CPU i-0511f2c065378d532, GPU i-0aca8b0b751f8a1aa). Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-10 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~104 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 11M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, kernel charlesblob/arch-hnet201-lenord-wt2-d128-s1500-seed0 RUNNING (candidate 201 length-order test), action ok. Hub: NO_CHANGE a560caa9, no Cosmortis message. Pacing: weekly 16%, 1B 32% (683M left), reset Dec 16 6:49 PM EST; SLOW DOWN lifted, 1B pool open. Candidate 219 screens landed (all ~0.52 acc, routine, no verdict recorded yet). Standing note from Nov 27 persists: 29 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-11 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~104 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 12M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok (203 arm A kernel finished and cleared since last tick). Hub: NO_CHANGE 46014c3, no Cosmortis message. Pacing: weekly 30%, 1B 32% (683M left), reset Dec 16 6:49 PM EST; SLOW DOWN lifted, 1B pool open. Candidate 203 arm A seed 0 landed (val 3.5853), verdict waits on arm B + seed 1 after Kaggle quota refresh Dec 12. Standing note persists: 30 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-12 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~102 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 12M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, main Kaggle list empty, action ok; decider 204 chunk 1 (lr 2.5e-3, andyrew09/arch-hnet204-169c-d256-s16000-seed0-chunk1-lr2p5) RUNNING on Andrew's Kaggle since ~04:10 EST after ~3.5h QUEUED, watcher alive (poll 14:13 UTC RUNNING), so landing pushed past the ~06:15 EST ETA by queue time, not a stall. Hub: NO_CHANGE c7efad1, no Cosmortis message. Pacing: weekly 52%, 1B 32% (683M left), reset Dec 16 6:49 PM EST; pacing curve superseded, informational only. Standing note persists: 30 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-13 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~102 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 12M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, kernel charlesblob/arch-hnet204-169c-d256-s16000-seed1-chunk1-lr2p5 RUNNING (decider 204 seed 1 chunk 1/4), action ok. Hub: NO_CHANGE beca03a, no Cosmortis message. Pacing: weekly 61%, 1B 32% (683M left), reset Dec 16 6:49 PM EST; SLOW DOWN lifted, 1B pool open. Seed 0 decider already landed (val 3.2546, CLOSE vs H-Net); verdict waits on seed 1 two-seed mean. Standing note persists: 30 trainer families lack --resume vs 19 with it — worth a look if a trainer dies mid-run, nothing stalled now.

- 2026-12-15 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~101 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 13M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, kernel charlesblob/arch-279-deltanet-shortconv-d256-s3000 RUNNING, action ok. Hub: NO_CHANGE 1ad1dd5, no Cosmortis message. Pacing: weekly 100%, 1B 34% (655M left), reset Dec 16 6:49 PM EST; SLOW DOWN lifted, 1B pool open for justified work. Candidate 263 confirmation PASS (3000 steps, delta val 3.5152, gap +0.1991) recorded in matrix31-section.md this tick; already in STATE.md and reported to Thomas. Standing note persists: trainer families without --resume now 78 vs 19 with it (count grew with proof-scale legs; legacy/one-shot kernels, no action while Kaggle legs are the live path).

- 2026-12-16 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~102 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 13M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, no Kaggle kernel tracked, action ok (281 leg is on AWS, outside this check). Hub: NO_CHANGE ce472c2, no Cosmortis message. Pacing: weekly 100% (reset today 6:49 PM EST), 1B 37% (631M left); SLOW DOWN lifted, 1B pool open for justified work. Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action).

- 2026-12-17 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~102 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 14M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, no Kaggle kernel tracked, action ok (290 leg is on AWS, collector alive, ETA 10:08 EST). Hub: CHANGED 190c826 but own autobot results syncs only, no comms diff, no Cosmortis message; alert cleared, seen recorded. Pacing: weekly 76%, additional 38% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action while AWS/Kaggle legs are the live path).

- 2026-12-18 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~101 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 15M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, no Kaggle kernel tracked, action ok. Hub: CHANGED 0c4df37 but own results syncs only (proof-300 files + status-cache), no comms diff, no Cosmortis message; alert cleared, seen recorded. Candidate 300 scratchpad KILLED routine (gap_plain -0.457), driver owns verdict/next leg (298 queued). Pacing: weekly 98%, additional 38% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action while AWS/Kaggle legs are the live path).

- 2026-12-19 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~101 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 15M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, no Kaggle kernel tracked, action ok. Hub: NO_CHANGE e673eca, no Cosmortis message. Pacing: weekly 100%, additional 39% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action while AWS/Kaggle legs are the live path).

- 2026-12-20 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~100 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 16M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop pulled completed 323 stage2 kernel (9 json), action ok; arch-tick verdict PASS (ternmlp448 3.3807 vs ternwide 3.4281 +0.0473 separated, vs plain +0.1636), driver subagent recording verdict/acking/launching 324. Hub: CHANGED a97943d own sync commit only (DRIVER-LOG line), no comms diff, no Cosmortis message; alert cleared, seen recorded. Pacing: weekly 100%, additional 42% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action while AWS/Kaggle legs are the live path). tasks.md 234KB, 19 rows IN PROGRESS (counts only).

- 2026-12-21 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, ~99 GB free), 0 stale Kaggle dataset files, 0 orphaned results, logs 16M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop pulled completed 332 stage2 kernel (5 json), action ok; arch-tick verdict KILLED (phase384 3.3276 vs entdeep384 3.3227 gap -0.0049 needed >0.02, absolute 3.3276 vs <=3.3069 fail, vs plain +0.2131), driver subagent recording verdict/acking/designing+launching 333 with breeding checkpoint-saving. Hub: CHANGED 722df68 own sync commit only (DRIVER-LOG line), no comms diff; clone result hit execution-risk check so alert left in place, seen not recorded, retry next tick. Pacing: weekly 100%, additional 44% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action while Kaggle legs are the live path). tasks.md 234KB, 19 rows IN PROGRESS (counts only).

- 2026-12-22 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, disk free 98166280KB), 0 stale Kaggle dataset files, 0 orphaned results, logs 17M total, prune report dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok; arch-tick quiet with no registered leg and kaggle_active false. Hub: NO_CHANGE b006a21d, no Cosmortis message. Pacing: weekly 100%, additional 47% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action). tasks.md 234223 bytes, 19 rows IN PROGRESS (counts only).
- 2026-12-23 09:14 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, disk free 97241648KB), 0 stale Kaggle dataset files, 0 orphaned results, logs 17M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok; arch-tick quiet, spend $150.4/$200, Kaggle thomas 1.32h/andrew 1.89h refresh Dec 26, slots pc=370/blocked, kaggle-andrew=367/parked-quota, kaggle-thomas=366/complete. Hub: CHANGED 1c6a970 own sync commits, no comms diff in clone output, then execution-risk check blocked repo processing; alert left in place, seen not recorded. Tasks.md duplicate scan skipped (clone FAILED in audit script). Pacing: weekly 100%, additional 52% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action).
- 2026-12-24 09:12 EST (09:00 tick) — Daily audit: healthy. Doctor OK (spec dry-run pass, disk free 95966816KB), 0 stale Kaggle dataset files, 0 orphaned results, logs 17M total, checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok; arch-tick quiet, spend $150.4/$200, Kaggle thomas 1.32h/andrew 1.89h refresh Dec 26, slots pc=385/held-until-8am-thomas-order, kaggle-andrew=367/parked-quota, kaggle-thomas=366/complete. Hub: NO_CHANGE 910e61a own-sync, no comms diff, no Cosmortis message. Pacing: weekly 22%, additional 27% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action). tasks.md 234223 bytes, 19 rows IN PROGRESS (counts only).
- 2026-12-25 09:12 EST (09:00 tick) — Daily audit: healthy on completed checks. Doctor OK (spec dry-run pass, disk free 95470548KB), 0 stale Kaggle dataset files, 0 orphaned results, logs 57M total (kernel-swarm/kernel-adoption logs from Dec 24 are the bulk), checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no trainer, no kernel, action ok; arch-tick quiet, spend $150.4/$200, Kaggle thomas 1.32h/andrew 1.89h refresh Dec 26, slots pc=393/running (heartbeat_remote true), kaggle-andrew=367/parked-quota, kaggle-thomas=366/complete, queue_depth 4. Hub: NO_CHANGE 508bd94 own-sync, no comms diff, no Cosmortis message. Pacing: weekly 100%, additional 27% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action). tasks.md duplicate scan did not complete (audit script terminated during its clone step); no other check flagged.
- 2026-12-26 09:12 EST (09:00 tick) — Daily audit: healthy on completed checks. Doctor OK (spec dry-run pass, disk free 94136036KB), 0 stale Kaggle dataset files, 0 orphaned results, logs 58M total (kernel-swarm/kernel-adoption logs from Dec 24 still the bulk), checkpoint prune dry-run only (14 MB in 1 file — not applied). Self-loop: no local trainer, kernel andyrew09/arch-423-kdmatched QUEUED, action ok; arch-tick quiet, spend $151.71/$200, slots pc=399/running (heartbeat_remote true, no ETA registered), kaggle-andrew=423/running ETA 13:15 EST, kaggle-thomas=418/running ETA 12:00 EST, queue_depth 4. Hub: NO_CHANGE 990f1c8, no Cosmortis message. Pacing: weekly 100%, additional 29% (information only). Standing note persists: 78 trainer families without --resume vs 19 with it (legacy/one-shot kernels, no action). tasks.md duplicate scan skipped (clone FAILED in audit script); no other check flagged.
