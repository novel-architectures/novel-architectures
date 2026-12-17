#!/bin/bash
# Trainer liveness check — answers "is <candidate> alive?" from a file
# instead of a round of inbox messages.
# Cosmortis asked for a direct box liveness check on the 74 headline at
# least 5 times overnight (Nov 17-18, ~3h vs ~85 min estimate). This script
# prints (and records in logs/liveness.md) which train_*.py processes are
# running, how long they have been up, and the last log line, so the hub
# watch can answer that question without asking anyone.
#
# Usage: liveness.sh [--write]   (no flag = print only; --write also updates logs/liveness.md)
# Read-only except for the liveness.md write. Exits 0 even when nothing runs.
set -e
LAB="$HOME/workspace/novel-ai-architecture/prototypes/torch_lab"
LOGDIR="$HOME/workspace/novel-ai-architecture/logs"
OUT="$LOGDIR/liveness.md"
NOW="$(date '+%Y-%m-%d %H:%M:%S %Z')"
{
  echo "# Trainer liveness — $NOW"
  echo
  FOUND=0
  # Match ONLY a real python trainer process: pgrep on the process NAME
  # (python), then require train_ in its args. Matching the full command
  # line also catches the bash wrapper whose cmdline merely mentions the
  # trainer path — that false positive hid a dead d128 run on Nov 18-19,
  # liveness kept reporting it alive ~50 min after it died.
  for pid in $(pgrep python || true); do
    cmd=$(ps -o args= -p "$pid" 2>/dev/null | head -c 200 || true)
    [ -z "$cmd" ] && continue
    case "$cmd" in *train_*.py*) ;; *) continue ;; esac
    elapsed=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
    echo "- PID $pid (up $elapsed): \`$cmd\`"
    FOUND=1
  done
  [ "$FOUND" = 0 ] && echo "- No local train_*.py process running (local training banned; AWS/Kaggle legs below)."
  # Registered AWS leg (Dec 16, 2026): without this, liveness read "nothing
  # running" during every AWS proof leg — a stale-status trap.
  if [ -f "$LOGDIR/aws-active-leg.json" ]; then
    python3 -c "
import json,os
d=json.load(open('$LOGDIR/aws-active-leg.json')); leg=d.get('leg','?')
done=os.path.exists('$LOGDIR/collect-%s.done.json'%leg)
print('- AWS leg %s on %s (%s), ETA %s EST, collected=%s; collector status: logs/collect-%s.status' % (leg,d.get('iid','?'),d.get('ip','?'),d.get('eta_est','?'),done,leg))
" 2>/dev/null || true
  fi
  echo
  echo "Latest log lines:"
  for f in "$LOGDIR"/*.log; do
    [ -f "$f" ] || continue
    # Only logs touched in the last 15 minutes count as live — a run
    # that hasn't logged in 15 min is dead or stuck, not "live".
    if [ "$(find "$f" -mmin -15 2>/dev/null | wc -l)" -gt 0 ]; then
      echo "- $(basename "$f"): $(tail -1 "$f" | head -c 200)"
    fi
  done
} | tee /tmp/liveness-out.txt
if [ "${1:-}" = "--write" ]; then
  cp /tmp/liveness-out.txt "$OUT"
  echo "wrote $OUT"
fi
