#!/bin/bash
# self-loop.sh — Cosmo's own automation loop for the architecture run.
# One cheap pass, no big file reads. Called by the self-loop cron.
# Usage: self-loop.sh tick
set -u
LAB="$HOME/workspace/novel-ai-architecture"
LOG="$LAB/logs/self-loop.md"
STATUS_CACHE="$LAB/results/status-cache.md"
mkdir -p "$LAB/logs"
now="$(date '+%Y-%m-%d %H:%M')"

# 1. Trainer alive? (recorded in logs/last-trainer.cmd: workdir<TAB>logfile<TAB>command)
TRAINER="none"
if [ -f "$LAB/logs/last-trainer.cmd" ]; then
  LOGFILE="$(head -1 "$LAB/logs/last-trainer.cmd" | cut -f2)"
  if [ -n "${LOGFILE:-}" ] && [ -f "$LOGFILE" ]; then
    # live if the log was touched in the last 15 min AND a python trainer is running
    if [ $(( $(date +%s) - $(stat -c %Y "$LOGFILE") )) -lt 900 ] && pgrep -f "train_comp" >/dev/null; then
      # Tail only: a full-log grep on a multi-MB log every 30 min is
      # wasted work — the latest step is always near the end.
      STEP="$(tail -c 200000 "$LOGFILE" | grep -o 'step [0-9]*' | tail -1)"
      TRAINER="running ($STEP)"
    elif pgrep -f "train_" >/dev/null; then
      # Recorded log is stale but some trainer is alive (Nov 21 14:43:
      # the 99 log had finished while the CPU control was running, and
      # the tick wrongly said STALLED). Never call it stalled while a
      # trainer runs — the finished-check below only runs on STALLED.
      TRAINER="running (unrecorded)"
    else
      TRAINER="STALLED log=$LOGFILE"
    fi
  fi
fi

# Fallback: the recorded file can go stale or be written in the wrong
# format (Nov 21: a two-line file blinded the tick for 3 runs while the
# 99 repro was alive and advancing). If no trainer was found above but
# a train_* process is running, report it instead of "none" — a running
# trainer must never look like no trainer. One local trainer at a time
# is the run's invariant, so any live trainer means the box is busy.
if [ "$TRAINER" = "none" ] && pgrep -f "train_" >/dev/null; then
  NEWEST_LOG="$(ls -t "$LAB"/logs/comp*.log "$LAB"/logs/*charlm*.log "$LAB"/logs/*joint*.log 2>/dev/null | head -1)"
  if [ -n "${NEWEST_LOG:-}" ] && [ -f "$NEWEST_LOG" ] && [ $(( $(date +%s) - $(stat -c %Y "$NEWEST_LOG") )) -lt 900 ]; then
    STEP="$(tail -c 200000 "$NEWEST_LOG" | grep -o 'step [0-9]*' | tail -1)"
    TRAINER="running (unrecorded $STEP)"
  else
    TRAINER="running (unrecorded)"
  fi
fi

# 2. If stalled, DO NOT restart (pipeline, Nov 22 2026: local training
#    is banned — real runs happen on Kaggle only. The old auto-restart
#    resurrected superseded runs five times (the S3 zombie) and hung
#    the tick in do_wait, so the tick now reports and clears instead).
#    A finished run looks stalled too (no process, stale log) — check
#    whether it finished first (log-tail result JSON, then the
#    comp85-joint result-file fallback) and clear the record so
#    nothing can ever resurrect it. A leg listed in closed-legs.txt
#    is cleared the same way.
ACTION="ok"
if [[ "$TRAINER" == STALLED* ]]; then
  CMD="$(head -1 "$LAB/logs/last-trainer.cmd" | cut -f3-)"
  D="$(echo "$CMD" | grep -o '\-\-d [0-9]*' | awk '{print $2}')"
  SEED="$(echo "$CMD" | grep -o '\-\-seed [0-9]*' | awk '{print $2}')"
  STEPS="$(echo "$CMD" | grep -o '\-\-steps [0-9]*' | awk '{print $2}')"
  # Finished? Primary check is family-agnostic: the trainer prints its
  # result JSON as the log's last line when it finishes (same check the
  # watchdog uses). The comp85-joint result-file glob below is the
  # fallback — it only ever matched one family, so a finished run from
  # any other family looked "stalled" and got relaunched, truncating
  # its log. Either check saying yes means DONE.
  DONE=""
  if tail -5 "$LOGFILE" 2>/dev/null | grep -q '^ *{.*"model"'; then
    DONE="yes"
  else
  DONE="$(python3 - "$D" "$SEED" "$STEPS" <<'PYEOF'
import json, glob, sys
d, seed, steps = sys.argv[1], sys.argv[2], sys.argv[3]
for f in glob.glob("/home/hatch/workspace/novel-ai-architecture/results/torch-comp85-joint*.json"):
    try: r = json.load(open(f))
    except Exception: continue
    if str(r.get("d", 64)) == str(d or 64) and str(r.get("seed", 0)) == str(seed or 0) and str(r.get("steps")) == str(steps):
        print("yes"); break
PYEOF
)"
  fi
  if [ "$DONE" = "yes" ]; then
    mv "$LAB/logs/last-trainer.cmd" "$LAB/logs/last-trainer.cmd.finished-$(date +%Y%m%d-%H%M%S)" 2>/dev/null || true
    ACTION="finished — record cleared, no restart"
  elif [ -f "$LAB/logs/closed-legs.txt" ] && grep -qxF "$LOGFILE" "$LAB/logs/closed-legs.txt" 2>/dev/null; then
    mv "$LAB/logs/last-trainer.cmd" "$LAB/logs/last-trainer.cmd.closed-$(date +%Y%m%d-%H%M%S)" 2>/dev/null || true
    ACTION="closed leg — record cleared, no restart"
  else
    ACTION="STALLED (not restarted — local training banned; relaunch on Kaggle or by hand)"
  fi
fi

# 3. Active Kaggle kernel(s)? (one slug per line in logs/kaggle-active.txt)
#    Loops over ALL lines, not just the first — a stale second line used
#    to be invisible to the tick while still blocking gated pushes.
KERNEL="none"
if [ -f "$LAB/logs/kaggle-active.txt" ]; then
  while read -r SLUG; do
    [ -n "${SLUG:-}" ] || continue
    # Slugs are bare, one per line — but a hand-written trailing
    # " # comment" broke every status lookup (Nov 21: probe A's line
    # carried one, so the tick reported it "unknown" forever and the
    # queue thought no kernel was running). Strip at the first space.
    SLUG="${SLUG%% *}"
    [ -n "${SLUG:-}" ] || continue
    # Andrew-owned kernels are private to andyrew09: default creds get
    # permission-denied and the tick reports "unknown" forever (Dec 8:
    # gen-192-probe-kernel was RUNNING all along). Use his token for
    # status + output pull on andyrew09/* slugs.
    if [ "${SLUG%%/*}" = "andyrew09" ] && [ -f "$HOME/.kaggle-andrew/access_token" ]; then
      export KAGGLE_API_TOKEN="$HOME/.kaggle-andrew/access_token"
    else
      unset KAGGLE_API_TOKEN
    fi
    KSTATUS="$("$LAB/venv/bin/kaggle" kernels status "$SLUG" 2>/dev/null | grep -o 'RUNNING\|COMPLETE\|ERROR\|QUEUED' | head -1)"
    KERNEL="$SLUG ${KSTATUS:-unknown}"
    if [ "$KSTATUS" = "COMPLETE" ]; then
      KEY="$(echo "$SLUG" | cut -d/ -f2 | sed 's/^arch-//')"
      KDIR="$(ls -d "$LAB"/kaggle/kernel-* 2>/dev/null | grep -i "$KEY" | head -1)"
      # Fallback (Nov 29): dir name need not contain the slug suffix
      # (e.g. slug ...-s256 vs dir ...-seq256) — match by the id recorded
      # in the local kernel-metadata.json instead.
      if [ -z "${KDIR:-}" ]; then
        KDIR="$(grep -l "\"id\": *\"$SLUG\"" "$LAB"/kaggle/kernel-*/kernel-metadata.json 2>/dev/null | head -1 | xargs -r dirname)"
      fi
      if [ -n "${KDIR:-}" ]; then
        # Selective pull (Nov 20): only the kernel .log + lab/results/*.json.
        # The CLI lists the session output via the API and downloads just
        # the files matching --file-pattern — 10KB / ~3s instead of the
        # full 534MB / ~273s output zip (measured on 94, Nov 20).
        # --page-size 200 (max) keeps the listing to one page.
        # Kernels write result JSONs to /kaggle/working ROOT (proof-*.json),
        # not lab/results/ — the old 'results/.*\.json$' pattern matched
        # nothing, the CLI still exited 0 (log only), and the slug was
        # cleared with no JSON filed (Q-noise-floor, Dec 20: COMPLETE leg
        # invisible to the gate ~30min). Pull every output JSON instead.
        if "$LAB/venv/bin/kaggle" kernels output "$SLUG" -p "$KDIR/output" \
            --file-pattern '.*\.json$' --page-size 200 >/dev/null 2>&1; then
          # File any new result JSONs into results/ (never overwrite a
          # filed copy — the filed copy is the record).
          NJF=0
          for jf in "$KDIR/output/lab/results/"*.json "$KDIR/output/"*.json; do
            [ -f "$jf" ] || continue
            NJF=$((NJF+1))
            [ -f "$LAB/results/$(basename "$jf")" ] || cp "$jf" "$LAB/results/"
          done
          if [ "$NJF" -gt 0 ]; then
            sed -i '/^'"$(echo "$SLUG" | sed 's/\//\\\//g')"'$/d' "$LAB/logs/kaggle-active.txt"
            KERNEL="$SLUG COMPLETE output-pulled ($NJF json)"
          else
            # Guard: never clear the slug when no result JSON landed —
            # keep it so the next tick retries / the driver collects by
            # hand instead of the leg vanishing from every watcher.
            KERNEL="$SLUG COMPLETE pull-EMPTY no-json (slug kept, retry next tick)"
          fi
        else
          # Pull failed: leave the slug in place so the next tick retries
          # instead of silently dropping the kernel (the old code cleared
          # it regardless of the pull's exit code).
          KERNEL="$SLUG COMPLETE pull-FAILED (retry next tick)"
        fi
      fi
    fi
  done < "$LAB/logs/kaggle-active.txt"
  unset KAGGLE_API_TOKEN
fi

# 3b. Gated kernel pushes (logs/pending-pushes.txt, see queue-push.sh).
#     Replaces the old watch-97 background watcher, which died silently
#     Nov 20 when its agent session ended. The queue file is durable;
#     this tick (supervised by the scheduler cron) is the supervisor.
#     No-ops when the queue is empty; never pushes while a kernel runs.
bash "$LAB/scripts/process-pending-pushes.sh" >/dev/null 2>&1 || true

# 4. One-line log only. Never read notes.md / final-report.md here — status cache only.
# Keep the log bounded (track2, Nov 20): one line per tick, 48/day — an
# unbounded append would be ~4KB/day forever, and any future full read
# would cost more every day. Newest 60 lines (~8KB) is plenty; older
# history lives in the tick's own run records, not here.
echo "$now | trainer: $TRAINER | kernel: $KERNEL | action: $ACTION" >> "$LOG"
tail -n 60 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
echo "$now | trainer: $TRAINER | kernel: $KERNEL | action: $ACTION"
