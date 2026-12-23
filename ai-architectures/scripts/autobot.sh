#!/bin/bash
# autobot — the automation bot for the novel-AI-architecture run.
#
# One orchestrator that ties together everything the Nov 18 automation
# passes built: the generic matrix runner, early-kill, GPU routing,
# checkpoint resume, eval helpers, repo sync, liveness publishing, the
# status cache, result summarising, checkpoint pruning and the Kaggle
# dataset re-sync. Before this bot, each of those was a separate script
# an agent had to remember to call in the right order; the bot is the
# order, the guards, and the log.
#
# Subcommands (all --dry-run by default where anything leaves the box):
#   status [--refresh]   read-only state: liveness, status cache, newest
#                        results, checkpoint/disk usage, dataset freshness
#   tick [--prune]       periodic housekeeping: liveness --write, rebuild
#                        status cache, re-sync the Kaggle dataset if stale,
#                        push results+liveness to the repo (ONE clone/push),
#                        prune report. Flags anything needing Thomas.
#                        While a trainer is running, the results sync is
#                        SKIPPED (a half-written result JSON must never be
#                        pushed) and only liveness is published.
#   after-matrix <spec>  run a matrix spec, then wrap up: rebuild the
#                        cache, summarise the new results, tick. Refuses
#                        if a trainer/runner is already running.
#   doctor               checks only: venv, kaggle CLI, scripts, specs
#                        (dry-run each), cache freshness, disk. No writes.
#   report               last tick/after-matrix summary + status cache.
#   flags                things logged as needing Thomas's call.
#
# Safety rules (hard, baked in — see also results/automation-audit.md):
#   - never change a falsifier/gate bar, never edit a result file
#   - never start a second training while one runs (pgrep guard + flock)
#   - never interrupt a training run in flight
#   - never decide anything that needs Thomas (breakthrough calls,
#     cadence changes, spending): those go to logs/autobot-flags.md
#   - nothing pushes or deletes without an explicit --push/--prune flag
#     on the underlying script; tick --dry-run touches nothing remote
#
# Usage:
#   autobot.sh status [--refresh]
#   autobot.sh tick [--dry-run] [--prune]
#   autobot.sh after-matrix <spec> [--dry-run] [--force-cpu]
#   autobot.sh doctor | report | flags
# Exit codes: 0 ok, 1 failed step, 2 refused (training already running
# or another bot run holds the lock), 3 usage error.
set -u
LAB="${AUTOBOT_LAB:-$HOME/workspace/novel-ai-architecture}"
SCRIPTS="$LAB/scripts"
LOGS="$LAB/logs"
RESULTS="$LAB/results"
LOGFILE="$LOGS/autobot.log"
FLAGS="$LOGS/autobot-flags.md"
LOCKFILE="$LOGS/autobot.lock"

log() {  # log <msg> — to stdout and, unless dry-run, to autobot.log
  echo "[autobot] $*"
  if [ "${DRY_RUN:-0}" != 1 ]; then
    mkdir -p "$LOGS"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOGFILE"
  fi
}

training_running() {
  # A real python trainer or the matrix runner is live. Never start
  # another one. Match the python process name, not the full command
  # line — a wrapper shell merely mentioning a train path is NOT a
  # trainer (that false positive hid a dead d128 run Nov 18-19).
  for pid in $(pgrep python 2>/dev/null || true); do
    case "$(ps -o args= -p "$pid" 2>/dev/null)" in *train_*.py*) return 0 ;; esac
  done
  pgrep -f "run-matrix\.sh" >/dev/null 2>&1
}

# Watchdog: if the recorded trainer died, resume it from checkpoint.
# logs/last-trainer.cmd holds one TAB-separated line:
#   workdir <TAB> logfile <TAB> full trainer command (with --resume)
# Only fires when NO trainer is live, the log is stale >15 min, and no
# result JSON for that run exists yet (finished runs never relaunch).
watchdog_resume() {
  local rec="$LOGS/last-trainer.cmd"
  [ -f "$rec" ] || return 0
  local wdir logf cmdline
  IFS="$(printf '\t')" read -r wdir logf cmdline < "$rec"
  [ -n "$cmdline" ] || return 0
  training_running && return 0
  [ -f "$logf" ] || return 0
  [ -n "$(find "$logf" -mmin +15 2>/dev/null)" ] || return 0
  # Finished runs never relaunch: the trainer prints its result JSON
  # as the log's last line. A duplicate relaunch of a finished run
  # (seed 0 d128, Nov 19 07:12 tick) only failed harmlessly because
  # the recorded workdir was wrong — do not rely on that.
  if tail -1 "$logf" | grep -q '^ *{.*"model"'; then
    log "WATCHDOG: $logf already has a result JSON — run finished, not relaunching"
    return 0
  fi
  # The trainer file must exist in the recorded workdir, or the
  # relaunch would die with "can't open file" (same Nov 19 incident).
  case "$cmdline" in *.py*) ;;
    *) log "WATCHDOG: no .py in recorded command, skipping: $cmdline"; return 0 ;;
  esac
  # The command starts with the interpreter (venv python), not the trainer:
  # take the first *.py token as the script. Taking the first word made the
  # watchdog look for "python" in the workdir and refuse every relaunch
  # (seen 2026-11-20 12:12/12:43 ticks). Only the first *.py token counts.
  local script="" tok
  for tok in $cmdline; do
    case "$tok" in *.py) script="${tok##*/}"; break ;; esac
  done
  [ -n "$script" ] && [ -f "$wdir/$script" ] || { log "WATCHDOG: trainer script '${script:-?}' not in $wdir — refusing relaunch"; return 0; }
  if [ "$DRY_RUN" = 1 ]; then
    log "WATCHDOG: trainer dead, log stale >15m — would flag, not relaunch (dry run)"
    return 0
  fi
  # Pipeline (Nov 22 2026): local training is banned — real runs are
  # Kaggle-only. The watchdog used to relaunch dead local trainers;
  # that resurrected superseded runs and hung ticks in do_wait, so it
  # now reports and flags instead of relaunching.
  log "WATCHDOG: trainer dead, log stale >15m — NOT relaunching (local training banned): $cmdline"
  flag_for_thomas "watchdog-trainer-dead" "local trainer died, not auto-resumed (Kaggle-only now): $cmdline"
}

acquire_lock() {
  # Re-entrant within one bot run: after-matrix calls tick in-process,
  # and a child tick inherits AUTOBOT_LOCKED, so it must not re-lock.
  [ "${AUTOBOT_LOCKED:-0}" = 1 ] && return 0
  mkdir -p "$LOGS"
  exec 9>"$LOCKFILE"
  if ! flock -n 9 2>/dev/null; then
    echo "[autobot] REFUSED: another autobot run holds the lock ($LOCKFILE)" >&2
    exit 2
  fi
  # FD_CLOEXEC on the lock fd (pipeline fix, Nov 22 2026): a trainer
  # child used to inherit fd 9, so the lock stayed held until the
  # trainer exited and later ticks refused. With close-on-exec, any
  # exec'd child drops the fd and the lock is released when this
  # process exits.
  python3 -c "import fcntl; fcntl.fcntl(9, fcntl.F_SETFD, fcntl.FD_CLOEXEC)" 2>/dev/null || true
  export AUTOBOT_LOCKED=1
}

flag_for_thomas() {  # flag_for_thomas <tag> <one-line text>
  local tag="$1"; shift
  mkdir -p "$LOGS"
  [ -f "$FLAGS" ] || printf '# Things needing Thomas\n\n' > "$FLAGS"
  # One line per flag; dedupe on the exact text.
  if ! grep -qF "$*" "$FLAGS" 2>/dev/null; then
    printf -- '- %s [%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$tag" "$*" >> "$FLAGS"
    log "FLAG for Thomas [$tag]: $*"
  fi
}

cmd_status() {
  local refresh=0
  [ "${1:-}" = "--refresh" ] && refresh=1
  echo "== autobot status ($(date '+%Y-%m-%d %H:%M %Z')) =="
  if training_running; then
    echo "-- a training run is LIVE (do not start another):"
    pgrep -af "train_.*\.py" 2>/dev/null | head -3
  else
    echo "-- no trainer running."
  fi
  echo "-- liveness:"
  bash "$SCRIPTS/liveness.sh" 2>/dev/null | grep -v '^#' | head -8
  if [ "$refresh" = 1 ]; then
    python3 "$SCRIPTS/build-status-cache.py"
  fi
  if [ -f "$RESULTS/status-cache.md" ]; then
    echo "-- status cache ($(stat -c %y "$RESULTS/status-cache.md" | cut -d. -f1)):"
    cat "$RESULTS/status-cache.md"
  else
    echo "-- status cache MISSING — run: autobot.sh status --refresh"
  fi
  echo "-- newest results:"
  python3 "$SCRIPTS/summarize-results.py" $(ls -t "$RESULTS"/*.json 2>/dev/null | head -3) 2>/dev/null || echo "  (none)"
  echo "-- disk: checkpoints $(du -sh "$LAB/checkpoints" 2>/dev/null | cut -f1), results $(du -sh "$RESULTS" 2>/dev/null | cut -f1), free $(df -h "$LAB" | awk 'NR==2{print $4}')"
  echo "-- kaggle dataset freshness (dry-run):"
  bash "$LAB/kaggle/sync-dataset.sh" --dry-run 2>/dev/null | grep -v '^---' | head -5
  echo "== end status =="
}

cmd_tick() {
  # Flags: --dry-run (plan only), --prune (also delete step40/50 ckpts)
  local prune=0
  for a in "$@"; do
    case "$a" in
      --dry-run) DRY_RUN=1 ;;
      --prune) prune=1 ;;
      *) echo "usage: $0 tick [--dry-run] [--prune]" >&2; exit 3 ;;
    esac
  done
  acquire_lock
  log "tick start (dry-run=$DRY_RUN prune=$prune)"
  # 1. Liveness snapshot — always safe, even mid-training.
  #    Dry run: print only, do not write logs/liveness.md.
  if [ "$DRY_RUN" = 1 ]; then
    bash "$SCRIPTS/liveness.sh" | head -4
  else
    bash "$SCRIPTS/liveness.sh" --write >/dev/null
  fi
  log "liveness written"
  # 1a. Legion dashboard pull (Dec 23 2026, Thomas: code only, no tokens).
  # Deterministic SSH pull, writes both status copies; failure keeps the
  # last good snapshot and never fails the tick. ~30m cadence here plus
  # the Space-action ingest cron; page flags stale after 10m honestly.
  if [ "$DRY_RUN" != 1 ]; then
    timeout 45 python3 "$HOME/workspace/legion-dashboard/pull-legion.py" >/dev/null 2>&1 && log "legion dashboard pulled" || log "legion dashboard pull failed (last good kept)"
  fi
  # 1b. Watchdog — auto-resume a dead recorded trainer (Thomas's rule
  # Nov 19: do this without being told).
  watchdog_resume
  # 1c. AWS leg watchdog (Dec 16, 2026): detached collectors die on VM/cell
  # restarts (282/283/280/286/287); restart a dead collector for the
  # registered leg and flag stray running instances. Report-only in dry
  # run; failure never fails the tick.
  DRY_RUN="$DRY_RUN" bash "$SCRIPTS/aws-leg-watchdog.sh" 2>&1 | while read -r l; do log "$l"; done || true
  # 2. Status cache — regenerated from result JSONs, cannot drift.
  #    Dry run: skip the write, just say so.
  if [ "$DRY_RUN" = 1 ]; then
    log "status cache: would rebuild (dry run)"
  else
    python3 "$SCRIPTS/build-status-cache.py" >/dev/null
    log "status cache rebuilt"
  fi
  # 3. Kaggle dataset — a generated copy; re-sync if stale. Local only.
  local stale
  stale="$(bash "$LAB/kaggle/sync-dataset.sh" --dry-run 2>/dev/null | grep -c '^>f' || true)"
  if [ "${stale:-0}" -gt 0 ]; then
    if [ "$DRY_RUN" = 1 ]; then
      log "kaggle dataset stale: $stale files would re-sync (dry run)"
    else
      bash "$LAB/kaggle/sync-dataset.sh" --apply >/dev/null
      log "kaggle dataset re-synced ($stale files)"
    fi
  else
    log "kaggle dataset fresh"
  fi
  # 4. Repo push — ONE clone/push via sync-results-to-repo.sh (it also
  #    carries liveness.md). While a trainer runs, a half-written result
  #    JSON must never be pushed, so results sync is skipped then and
  #    only liveness is published.
  if training_running; then
    log "trainer running — results sync SKIPPED (partial JSON risk); liveness only"
    if [ "$DRY_RUN" = 1 ]; then
      log "would run: publish-liveness.sh --push (skipped: dry run, no network)"
    else
      bash "$SCRIPTS/publish-liveness.sh" --push | tail -1
    fi
  else
    if [ "$DRY_RUN" = 1 ]; then
      log "would run: sync-results-to-repo.sh --push (skipped: dry run, no network)"
    else
      bash "$SCRIPTS/sync-results-to-repo.sh" --push | tail -1
    fi
    log "repo sync done"
  fi
  # 5. Checkpoint prune — report only, unless --prune. Same for the
  #    kernel-output prune (duplicate dataset copies in pulled outputs).
  if [ "$prune" = 1 ]; then
    if [ "$DRY_RUN" = 1 ]; then
      bash "$SCRIPTS/prune-checkpoints.sh" --dry-run | tail -2
      bash "$SCRIPTS/prune-kernel-outputs.sh" --dry-run | tail -2
    else
      bash "$SCRIPTS/prune-checkpoints.sh" --apply | tail -2
      bash "$SCRIPTS/prune-kernel-outputs.sh" --apply | tail -2
      log "checkpoints + kernel outputs pruned"
    fi
  else
    bash "$SCRIPTS/prune-checkpoints.sh" --dry-run | tail -2
    bash "$SCRIPTS/prune-kernel-outputs.sh" --dry-run | tail -2
  fi
  # 6. Flags for Thomas — new gate PASSes are candidates for a
  #    breakthrough call, which only he makes. Never decide here.
  local new_pass
  new_pass="$(find "$RESULTS" -name '*.json' -newermt '-2 hours' 2>/dev/null | while read -r f; do
    python3 -c "import json,sys; d=json.load(open('$f')); print('$f') if d.get('gate_bar')=='PASS' else None" 2>/dev/null
  done | head -5)"
  if [ -n "$new_pass" ]; then
    echo "$new_pass" | while read -r f; do
      flag_for_thomas "gate-pass" "gate PASS in $(basename "$f") — breakthrough call is Thomas's, not the bot's"
    done
  fi
  # Keep autobot.log bounded (track2, Nov 20): ~5 lines per tick × 48
  # ticks/day is ~12KB/day unbounded (was 647 lines / 32KB after 2 days).
  # Newest 300 lines (~14KB) covers ~2.5 days; older history is not
  # re-read by anything (report tails 15 lines). Skipped on dry runs.
  if [ "$DRY_RUN" != 1 ]; then
    tail -n 300 "$LOGFILE" > "$LOGFILE.tmp" && mv "$LOGFILE.tmp" "$LOGFILE"
  fi
  log "tick done"
}

cmd_after_matrix() {
  # after-matrix <spec> [--dry-run] [--force-cpu]
  local spec="${1:-}"; shift || true
  [ -n "$spec" ] && [ -f "$spec" ] || { echo "usage: $0 after-matrix <spec> [--dry-run] [--force-cpu]" >&2; exit 3; }
  local dry=0 force=""
  for a in "$@"; do
    case "$a" in
      --dry-run) dry=1 ;;
      --force-cpu) force="--force-cpu" ;;
      *) echo "usage: $0 after-matrix <spec> [--dry-run] [--force-cpu]" >&2; exit 3 ;;
    esac
  done
  DRY_RUN=$dry
  # The guard only bites on a real start. A --dry-run is a plan, not a
  # training run, so it must work even while a matrix is live.
  if [ "$dry" = 0 ] && training_running; then
    echo "[autobot] REFUSED: a training run is already live — not starting $spec" >&2
    exit 2
  fi
  acquire_lock
  local start_ts; start_ts="$(date +%s)"
  log "after-matrix start: $spec"
  local rc=0
  if [ "$dry" = 1 ]; then
    DRY_RUN=1 bash "$SCRIPTS/run-matrix.sh" "$spec" --dry-run $force | tail -20
  else
    # run-matrix.sh is the only thing that may start trainers, and it
    # carries the estimator (GPU routing), early-kill and --resume.
    bash "$SCRIPTS/run-matrix.sh" "$spec" $force || rc=$?
    if [ "$rc" = 2 ]; then
      flag_for_thomas "gpu-route" "matrix $spec stopped: a command was GPU-routed (>~90 min CPU) — needs a Kaggle port or --force-cpu, Thomas's call"
      log "after-matrix: GPU-routed stop (exit 2) — flagged for Thomas"
      exit 2
    elif [ "$rc" != 0 ]; then
      flag_for_thomas "matrix-failed" "matrix $spec exited $rc — a trainer failed; see logs/$(basename "$spec" .spec).log"
      log "after-matrix: FAILED exit $rc"
      exit 1
    fi
  fi
  log "after-matrix: matrix done in $(( ($(date +%s) - start_ts) / 60 )) min"
  # Wrap-up: cache + summaries of what this matrix produced + tick.
  if [ "$dry" = 1 ]; then
    log "wrap-up: status cache would rebuild (dry run)"
  else
    python3 "$SCRIPTS/build-status-cache.py" >/dev/null
    log "wrap-up: status cache rebuilt"
  fi
  echo "-- new results from this matrix:"
  find "$RESULTS" -name '*.json' -newermt "@$start_ts" 2>/dev/null | while read -r f; do
    python3 "$SCRIPTS/summarize-results.py" "$f"
  done | tee -a "$LOGFILE"
  DRY_RUN=$dry "$0" tick || log "wrap-up tick had a failed step (see above)"
  log "after-matrix done: $spec"
}

cmd_doctor() {
  local fail=0
  check() {  # check <name> <command...>
    local name="$1"; shift
    if "$@" >/dev/null 2>&1; then echo "PASS  $name"; else echo "FAIL  $name"; fail=1; fi
  }
  warn() {  # warn <name> <command...> — a WARN, not a FAIL
    local name="$1"; shift
    if "$@" >/dev/null 2>&1; then echo "PASS  $name"; else echo "WARN  $name"; fi
  }
  echo "== autobot doctor =="
  warn "venv python" test -x "$LAB/venv/bin/python"
  check "system python3" command -v python3
  check "rsync" command -v rsync
  check "git" command -v git
  check "flock" command -v flock
  for s in run-matrix.sh sync-results-to-repo.sh publish-liveness.sh liveness.sh prune-checkpoints.sh prune-kernel-outputs.sh process-pending-pushes.sh queue-push.sh self-loop.sh estimate-run.py; do
    check "script $s executable" test -x "$SCRIPTS/$s"
  done
  # .py helpers run as `python3 script.py`, so they need to exist and be
  # readable — executability was never required (and they are not +x).
  for s in build-status-cache.py summarize-results.py early-kill.py; do
    check "script $s present" test -r "$SCRIPTS/$s"
  done
  check "kaggle push-kernel.sh" test -x "$LAB/kaggle/push-kernel.sh"
  check "kaggle sync-dataset.sh" test -x "$LAB/kaggle/sync-dataset.sh"
  check "status cache exists" test -f "$RESULTS/status-cache.md"
  # A lock held by a LIVE tick is a WARN (the tick is doing its job),
  # not a FAIL; only a lock with no live holder is stale (FAIL).
  # (Pipeline fix, Nov 22 2026: the old check FAILED while a live
  # tick held the lock — a race, not a fault.)
  if flock -n "$LOCKFILE" -c true 2>/dev/null; then
    echo "PASS  no stale bot lock"
  elif pgrep -f "autobot.sh tick" >/dev/null || pgrep -f "self-loop.sh" >/dev/null; then
    echo "WARN  bot lock held by a live tick"
  else
    echo "FAIL  stale bot lock (no live tick)"; fail=1
  fi
  # Specs must at least dry-run cleanly (a broken spec wastes a matrix).
  # A GPU-route STOP (exit 2 + "STOP: estimated over") is NOT a broken
  # spec — the runner correctly refuses a >90-min CPU run, so the spec
  # is fine but GPU-track. Only a dry-run that fails WITHOUT that line
  # is a real spec failure (usage error, unrecognised line, ...).
  # Caveat: the dry-run aborts at the first GPU stop, so sections after
  # it (matrix27's 86/87) are never dry-run validated — see audit log.
  for spec in "$SCRIPTS"/matrix-specs/*.spec; do
    [ -f "$spec" ] || continue
    local spec_out; spec_out="$(bash "$SCRIPTS/run-matrix.sh" "$spec" --dry-run 2>&1)"
    local spec_rc=$?
    if [ "$spec_rc" = 0 ]; then
      echo "PASS  spec $(basename "$spec") dry-run"
    elif [ "$spec_rc" = 2 ] && echo "$spec_out" | grep -q "STOP: estimated over"; then
      echo "PASS  spec $(basename "$spec") dry-run (GPU-track, CPU refused by design)"
    else
      echo "FAIL  spec $(basename "$spec") dry-run"; fail=1
    fi
  done
  # Disk: fail under 1 GB free, warn under 5 GB. Measured on $HOME —
  # the bot's files all live under it (a scratch AUTOBOT_LAB on /tmp
  # would otherwise report the small tmpfs, not the real disk).
  local free_kb; free_kb="$(df -k "$HOME" | awk 'NR==2{print $4}')"
  if [ "$free_kb" -lt 1048576 ]; then echo "FAIL  disk free ${free_kb}KB"; fail=1;
  elif [ "$free_kb" -lt 5242880 ]; then echo "WARN  disk free ${free_kb}KB";
  else echo "PASS  disk free ${free_kb}KB"; fi
  echo "== doctor: $([ "$fail" = 0 ] && echo OK || echo FAILURES — see above) =="
  return "$fail"
}

cmd_report() {
  echo "== autobot report =="
  if [ -f "$RESULTS/status-cache.md" ]; then cat "$RESULTS/status-cache.md"; fi
  echo
  echo "-- last bot activity:"
  tail -15 "$LOGFILE" 2>/dev/null || echo "  (no autobot.log yet)"
  echo
  echo "-- flags for Thomas:"
  if [ -f "$FLAGS" ]; then tail -10 "$FLAGS"; else echo "  (none)"; fi
}

cmd_flags() {
  if [ -f "$FLAGS" ]; then cat "$FLAGS"; else echo "No flags for Thomas. (File: $FLAGS)"; fi
}

DRY_RUN=0
CMD="${1:-}"
case "$CMD" in
  status) shift; cmd_status "$@" ;;
  tick) shift; cmd_tick "$@" ;;
  after-matrix) shift; cmd_after_matrix "$@" ;;
  doctor) cmd_doctor ;;
  report) cmd_report ;;
  flags) cmd_flags ;;
  *) echo "usage: $0 {status [--refresh]|tick [--dry-run] [--prune]|after-matrix <spec> [--dry-run] [--force-cpu]|doctor|report|flags}" >&2; exit 3 ;;
esac
