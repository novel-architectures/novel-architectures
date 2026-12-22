#!/bin/bash
# Phase 4 matrix 8: Omega (candidate 14 v1), Product-Key Memory
# (candidate 16), NSA (candidate 17).
# NOTE: OmegaLayer was fixed mid-phase-3: the inner gradient is now
# computed against the DETACHED previous state (first-order approx),
# because full backprop through the W-update chain cost ~20s/step.
# PKM slot usage / top-1 share and NSA branch gates are logged in
# each result JSON.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== omega mqar 2000 ==="; $PY train.py --model omega --task mqar --steps 2000
  echo "=== omega copy 1500 ==="; $PY train.py --model omega --task copy --steps 1500
  echo "=== omega charlm 1500 ==="; $PY train.py --model omega --task charlm --steps 1500
  echo "=== omega switch 2000 ==="; $PY train.py --model omega --task switch --steps 2000
  echo "=== pkm mqar 2000 ==="; $PY train.py --model pkm --task mqar --steps 2000
  echo "=== pkm copy 1500 ==="; $PY train.py --model pkm --task copy --steps 1500
  echo "=== pkm charlm 1500 ==="; $PY train.py --model pkm --task charlm --steps 1500
  echo "=== pkm switch 2000 ==="; $PY train.py --model pkm --task switch --steps 2000
  echo "=== nsa mqar 2000 ==="; $PY train.py --model nsa --task mqar --steps 2000
  echo "=== nsa copy 1500 ==="; $PY train.py --model nsa --task copy --steps 1500
  echo "=== nsa charlm 1500 ==="; $PY train.py --model nsa --task charlm --steps 1500
  echo "=== nsa switch 2000 ==="; $PY train.py --model nsa --task switch --steps 2000
  echo "=== MATRIX8 DONE ==="
} 2>&1 | tee ../../logs/matrix8.log
