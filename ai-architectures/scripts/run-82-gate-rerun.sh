#!/bin/bash
# 82 gate re-run wrapper (matrix 25): one 68-gate re-run, seed 0,
# 2000 steps, --ckpt-interval 100, to capture the step-600 checkpoint
# that 82's interpolation needs.
#
# Two preservation problems, both handled here:
# 1. checkpoint.periodic_save prunes to the 2 newest periodic files,
#    so comp68-gate-step600.pt would be gone by step 800. A watcher
#    copies it to checkpoints/comp82-theta600.pt the moment it appears.
# 2. train_comp68.py writes its result to
#    results/torch-comp68-gate-rcopy.json — the matrix-21 reference
#    file. It is backed up first and restored after; the re-run's own
#    numbers land in results/torch-comp82-gate-rerun.json.
# The last periodic save (step 1900) is copied to
# checkpoints/comp82-theta-final.pt after the run (theta_final is the
# step-1900 point, 100 steps short of the true final weights — the
# trainer saves final weights only on a gate pass; recorded in the
# interp result JSON, not hidden).
# --resume: a restart resumes from the latest periodic checkpoint;
# the watcher is skipped if comp82-theta600.pt already exists.
set -e
LAB="$HOME/workspace/novel-ai-architecture"
TORCH_LAB="$LAB/prototypes/torch_lab"
PY="$LAB/venv/bin/python"

cd "$TORCH_LAB"

# Back up the matrix-21 reference result (restore after the run).
if [ -f "$LAB/results/torch-comp68-gate-rcopy.json" ] && \
   [ ! -f "$LAB/results/torch-comp68-gate-rcopy-matrix21.json" ]; then
  cp "$LAB/results/torch-comp68-gate-rcopy.json" \
     "$LAB/results/torch-comp68-gate-rcopy-matrix21.json"
  echo "[run-82] backed up matrix-21 comp68 gate result"
fi

# Watcher: preserve the step-600 periodic checkpoint.
if [ ! -f "$LAB/checkpoints/comp82-theta600.pt" ]; then
  ( for _ in $(seq 1 1200); do
      if [ -f "$LAB/checkpoints/comp68-gate-step600.pt" ]; then
        cp "$LAB/checkpoints/comp68-gate-step600.pt" \
           "$LAB/checkpoints/comp82-theta600.pt"
        echo "[run-82] preserved theta_600"
        break
      fi
      sleep 1
    done ) &
  WATCHER=$!
else
  WATCHER=""
  echo "[run-82] comp82-theta600.pt already exists, watcher skipped"
fi

"$PY" train_comp68.py --steps 2000 --seed 0 --ckpt-interval 100 --resume

[ -n "$WATCHER" ] && wait "$WATCHER" || true
if [ ! -f "$LAB/checkpoints/comp82-theta600.pt" ]; then
  echo "[run-82] ERROR: no theta_600 checkpoint captured" >&2
  exit 1
fi

# Last periodic save = theta_final (step 1900).
LATEST="$(ls "$LAB/checkpoints"/comp68-gate-step*.pt 2>/dev/null | sort -t- -k3 -V | tail -1)"
if [ -z "$LATEST" ]; then
  echo "[run-82] ERROR: no periodic checkpoint found for theta_final" >&2
  exit 1
fi
cp "$LATEST" "$LAB/checkpoints/comp82-theta-final.pt"
echo "[run-82] theta_final from $LATEST"

# Move the re-run's result aside; restore the matrix-21 reference.
if [ -f "$LAB/results/torch-comp68-gate-rcopy.json" ]; then
  mv "$LAB/results/torch-comp68-gate-rcopy.json" \
     "$LAB/results/torch-comp82-gate-rerun.json"
fi
if [ -f "$LAB/results/torch-comp68-gate-rcopy-matrix21.json" ]; then
  cp "$LAB/results/torch-comp68-gate-rcopy-matrix21.json" \
     "$LAB/results/torch-comp68-gate-rcopy.json"
  echo "[run-82] restored matrix-21 comp68 gate result"
fi
echo "[run-82] DONE"
