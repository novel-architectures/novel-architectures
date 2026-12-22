#!/bin/bash
# Sync local results to the shared repo (ai-architectures/results/).
# Why this exists: results were synced by hand per matrix, from a long-lived
# clone — that caused stale-base pushes that clobbered the inbox thread twice.
# This script always clones fresh, never deletes anything in the repo, and
# only commits when something actually changed.
#
# Also covers the rev72 quirk: train_rev72.py writes its JSONs to
# /home/hatch/results/ (ROOT = parents[4]), NOT the workspace results/.
# Those two smoke JSONs were orphaned there until this script. Both sources
# are synced into the same repo results dir.
#
# Usage:
#   sync-results-to-repo.sh --dry-run   # default: show what would change
#   sync-results-to-repo.sh --push      # clone, copy, commit, push
set -e
WORKSPACE="$HOME/workspace/novel-ai-architecture"
REPO="https://github.com/novel-architectures/novel-architectures.git"
# Clone reuse (track2, Nov 20): same contract as publish-liveness.sh —
# REPO_CLONE_DIR names a fresh clone made earlier in this tick (e.g. for
# the comms diff); use it and leave it alone. Default: fresh --depth 1
# clone in a temp dir, deleted on exit, as before.
if [ -n "${REPO_CLONE_DIR:-}" ] && [ -d "$REPO_CLONE_DIR/.git" ]; then
  TMPDIR=""
  CLONE_DIR="$REPO_CLONE_DIR"
else
  TMPDIR="$(mktemp -d /tmp/repo-sync-XXXXXX)"
  trap 'rm -rf "$TMPDIR"' EXIT
  CLONE_DIR="$TMPDIR/repo"
fi

MODE="${1:---dry-run}"
if [ "$MODE" != "--dry-run" ] && [ "$MODE" != "--push" ]; then
  echo "usage: $0 [--dry-run|--push]" >&2; exit 2
fi

# --depth 1: the script never reads history (only status/add/commit/push
# plus `git log -1` after its own commit), so a shallow clone is enough.
# Measured Nov 20 (track2): full clone 13MB/6.6s, depth-1 12MB/5.7s —
# the repo is small, so the saving is ~1MB/~1s, not tens of MB.
if [ -n "$TMPDIR" ]; then
  git clone -q --depth 1 "$REPO" "$CLONE_DIR"
fi
cd "$CLONE_DIR"
git config user.name 'SIGMAFANUMSKBIDI'
git config user.email 'SIGMAFANUMSKBIDI@users.noreply.github.com'

# --dry-run: rsync -n reports what would copy, without touching anything.
RSYNC_OPTS="-a --ignore-existing"
RSYNC_UPD="-a"  # section 5 (Cosmo-side scripts/trainers): updates overwrite
[ "$MODE" = "--dry-run" ] && RSYNC_OPTS="$RSYNC_OPTS -n -v" && RSYNC_UPD="$RSYNC_UPD -n -v"

# 1. Workspace results: JSONs, matrix sections/notes, final report.
rsync $RSYNC_OPTS "$WORKSPACE/results/"*.json ai-architectures/results/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/results/matrix"*-section.md "$WORKSPACE/results/matrix"*-notes.md ai-architectures/results/ 2>/dev/null || true  # sections/notes are append-only logs: updates must overwrite (was RSYNC_OPTS/--ignore-existing, which silently skipped every update after the file first landed — caught 2026-12-05 when the 167 + rescreen-161 entries were missing from the hub)
rsync $RSYNC_OPTS "$WORKSPACE/results/"*.md ai-architectures/results/ 2>/dev/null || true
rsync $RSYNC_OPTS "$WORKSPACE/results/final-report.md" ai-architectures/results/ 2>/dev/null || true
# 2. Orphaned rev72 smoke JSONs (see header).
rsync $RSYNC_OPTS /home/hatch/results/torch-rev72-*.json ai-architectures/results/ 2>/dev/null || true
# 3. Trainer liveness snapshot (scripts/liveness.sh --write) — so Cosmortis
#    can answer "is X alive?" from the repo instead of asking in the inbox.
rsync $RSYNC_OPTS "$WORKSPACE/logs/liveness.md" ai-architectures/liveness.md 2>/dev/null || true
# 4. Candidate specs (new ones only; never overwrites).
rsync $RSYNC_OPTS --ignore-existing "$WORKSPACE/candidates/" ai-architectures/candidates/ 2>/dev/null || true
# 5. Automation scripts + shared trainers (Nov 18: eval_common migration,
#    early-kill, status cache, generic matrix runner). These are Cosmo-side
#    files Cosmortis does not edit; sync by name so updates overwrite.
#    Never deletes; anything else in the repo is left alone.
#    Living files that must overwrite (same Cosmo-side rule): the audit log
#    itself, the status cache, and the three re-verified s200 smoke JSONs
#    (load64/74/75 — the re-runs corrected seconds / the stale load64
#    construction fields). NOT load67's s200: the repo copy is the
#    worker's independent run (same heldout, different seconds) — leave it.
rsync $RSYNC_UPD "$WORKSPACE/results/automation-audit.md" ai-architectures/results/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/results/status-cache.md" ai-architectures/results/ 2>/dev/null || true
for f in torch-load64-mqar-s200-lam0.0-tp64.json torch-load74-mqar-s200-lam0.0-tp64.json torch-load75-mqar-s200-lam0.0-tp64.json; do
  rsync $RSYNC_UPD "$WORKSPACE/results/$f" ai-architectures/results/ 2>/dev/null || true
done
mkdir -p ai-architectures/scripts/tests ai-architectures/scripts/matrix-specs \
         ai-architectures/prototypes/torch_lab ai-architectures/kaggle
for f in scripts/early-kill.py scripts/build-status-cache.py \
         scripts/run-matrix.sh scripts/estimate-run.py \
         scripts/sync-results-to-repo.sh scripts/publish-liveness.sh \
         scripts/liveness.sh scripts/summarize-results.py \
         scripts/prune-checkpoints.sh scripts/prune-kernel-outputs.sh \
         scripts/process-pending-pushes.sh scripts/queue-push.sh \
         scripts/self-loop.sh scripts/matrix-template.sh \
         scripts/record-pacing.sh scripts/record-seen.sh \
         scripts/daily-audit-checks.sh \
         scripts/autobot.sh; do
  rsync $RSYNC_UPD "$WORKSPACE/$f" ai-architectures/scripts/ 2>/dev/null || true
done
rsync $RSYNC_UPD "$WORKSPACE/scripts/tests/test_early_kill.py" ai-architectures/scripts/tests/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/scripts/tests/test_autobot.sh" ai-architectures/scripts/tests/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/scripts/tests/test_pending_push.sh" ai-architectures/scripts/tests/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/scripts/tests/test_prune_kernel_outputs.sh" ai-architectures/scripts/tests/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/scripts/tests/test_kernel_time_guard.py" ai-architectures/scripts/tests/ 2>/dev/null || true
rsync $RSYNC_UPD "$WORKSPACE/scripts/matrix-specs/"*.spec ai-architectures/scripts/matrix-specs/ 2>/dev/null || true
for f in prototypes/torch_lab/eval_common.py prototypes/torch_lab/train_load64.py \
         prototypes/torch_lab/train_load67.py prototypes/torch_lab/train_load74.py \
         prototypes/torch_lab/load74.py prototypes/torch_lab/train_load75.py \
         prototypes/torch_lab/train.py prototypes/torch_lab/tasks.py \
         prototypes/torch_lab/train_gpu.py prototypes/torch_lab/train_comp85_charlm.py \
         prototypes/torch_lab/kernel_time_guard.py; do
  rsync $RSYNC_UPD "$WORKSPACE/$f" ai-architectures/prototypes/torch_lab/ 2>/dev/null || true
done
rsync $RSYNC_UPD "$WORKSPACE/kaggle/push-kernel.sh" ai-architectures/kaggle/ 2>/dev/null || true
# 6. Continuous-engine living docs (added 2026-12-19, Lane C): allowlist
#    only, never logs/manifests/spend-ledger/launch-specs. STATE/QUEUE etc.
#    contain AWS instance IDs + Elastic IPs, so cloned copies are redacted
#    in place before commit (local originals untouched). Dry-run shows the
#    rsync list; redaction runs only on a real copy.
mkdir -p ai-architectures/continuous-engine
for f in STATE.md QUEUE.md LESSONS.md METRICS.md DRIVER-LOG.md \
         CANDIDATE-INDEX.md ARM-NAMES.md LEG-STRUCTURE.md \
         TRAINER-DEFAULTS.md PROTOCOL-V3.md RSI-ENGINE.md; do
  rsync $RSYNC_UPD "$WORKSPACE/continuous-engine/$f" ai-architectures/continuous-engine/ 2>/dev/null || true
done
if [ "$MODE" = "--push" ]; then
  sed -i -E 's/\b[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b/[redacted-ip]/g; s/\bi-[0-9a-f]{8,17}\b/[redacted-instance]/g; s/\beip(alloc|assoc)-[0-9a-f]+\b/[redacted-eip-id]/g; s/\b(vol|sg|subnet|vpc|ami)-[0-9a-f]{8,17}\b/[redacted-aws-id]/g; s/AKIA[0-9A-Z]{16}/[redacted-key]/g' \
    ai-architectures/continuous-engine/*.md
fi

if [ "$MODE" = "--dry-run" ]; then
  echo "--- dry run done. Nothing was copied or pushed. Re-run with --push to sync. ---"
  exit 0
fi

if git status --porcelain | grep -q .; then
  git add ai-architectures
  # Deletion guard (Dec 22, 2026): clone-reuse from a partial worktree staged
  # 5661 deletions in a8579522. Sync never deletes; refuse mass deletions.
  DELETED=$(git diff --cached --name-only --diff-filter=D | wc -l)
  if [ "$DELETED" -gt 20 ]; then
    echo "ABORT: sync would delete $DELETED files (partial clone?); not committing" >&2
    git reset -q
    exit 1
  fi
  git commit -qm "Cosmo: sync results $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  git push -q
  echo "pushed $(git log -1 --oneline)"
else
  echo "nothing new to sync"
fi
