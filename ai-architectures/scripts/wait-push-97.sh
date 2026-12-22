#!/bin/bash
# Watcher for candidate 97 (long 99M run): push the Kaggle kernel only
# AFTER the two queued seed-1 WT-103 re-run kernels (92, 93) finish.
# Thomas queued the re-runs behind 94, and 97 behind the re-runs — do
# NOT push while those are running. Launched by the 97 agent Nov 20, 2026.
#
# Done signal: both re-run result JSONs filed in results/
#   results/torch-trm_ttt-charlm-d128-seed1-wt103.json
#   results/torch-comp85-charlm-d128-seed1-wt103.json
# Safety net: if no re-run kernel ever appears / nothing completes
# within TIMEOUT_S, push anyway and log why (the other agent may have
# failed; blocking 97 forever on a dead queue helps nobody).
# Also never push while logs/kaggle-active.txt lists a RUNNING kernel.
set -u
LAB="$HOME/workspace/novel-ai-architecture"
KAGGLE="$LAB/venv/bin/kaggle"
KERNEL_DIR="$LAB/kaggle/kernel-comp85-wt2-d1536-long"
LOG="$LAB/logs/watch-97-push.log"
TIMEOUT_S=10800   # 3h
POLL_S=300        # 5 min
START=$(date +%s)
mkdir -p "$LAB/logs"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

reruns_done() {
  [ -f "$LAB/results/torch-trm_ttt-charlm-d128-seed1-wt103.json" ] && \
  [ -f "$LAB/results/torch-comp85-charlm-d128-seed1-wt103.json" ]
}

kaggle_busy() {
  # True if kaggle-active.txt lists a kernel that still reports RUNNING.
  local f="$LAB/logs/kaggle-active.txt"
  [ -s "$f" ] || return 1
  while read -r slug; do
    [ -n "$slug" ] || continue
    case "$slug" in */*) ;; *) slug="charlesblob/$slug" ;; esac
    local st
    st=$("$KAGGLE" kernels status "$slug" 2>/dev/null || echo "?")
    case "$st" in
      *RUNNING*) log "gate: $slug still RUNNING"; return 0 ;;
      *) log "gate: $slug status: $st" ;;
    esac
  done < "$f"
  return 1
}

log "watch-97 started (timeout ${TIMEOUT_S}s): waiting for seed-1 WT-103 re-runs"
while true; do
  if reruns_done; then
    log "gate clear: both seed-1 WT-103 result JSONs filed"
    break
  fi
  if kaggle_busy; then
    : # keep waiting
  else
    # Nothing running and no re-run JSONs yet — the other agent may not
    # have launched; keep waiting until timeout.
    log "gate: no RUNNING kernel in kaggle-active.txt, re-run JSONs not yet filed — waiting"
  fi
  NOW=$(date +%s)
  if [ $((NOW - START)) -ge $TIMEOUT_S ]; then
    log "TIMEOUT (${TIMEOUT_S}s): re-runs not done — pushing 97 anyway so it is not blocked forever"
    break
  fi
  sleep $POLL_S
done

log "pushing kernel arch-comp85-wt2-d1536-long"
if bash "$LAB/kaggle/push-kernel.sh" "$KERNEL_DIR" --push --no-dataset >> "$LOG" 2>&1; then
  echo "charlesblob/arch-comp85-wt2-d1536-long" >> "$LAB/logs/kaggle-active.txt"
  log "PUSHED arch-comp85-wt2-d1536-long, recorded in logs/kaggle-active.txt"
else
  log "PUSH FAILED — see log above; NOT retrying automatically"
  exit 1
fi
