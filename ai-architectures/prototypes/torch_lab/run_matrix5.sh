#!/bin/bash
# Phase 2 matrix 5: the untested combos.
# - ttt_hybrid / ttt_hybrid4 / ttt_delta_hybrid: TTT inside a hybrid
# - bounded_surprise: capped/normalised surprise gating (Titans done properly)
# - switch task: rule-change adaptation probe, all models
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== ttt_hybrid mqar 2000 ==="; $PY train.py --model ttt_hybrid --task mqar --steps 2000
  echo "=== ttt_hybrid copy 1500 ==="; $PY train.py --model ttt_hybrid --task copy --steps 1500
  echo "=== ttt_hybrid charlm 1500 ==="; $PY train.py --model ttt_hybrid --task charlm --steps 1500
  echo "=== ttt_hybrid4 mqar 2000 ==="; $PY train.py --model ttt_hybrid4 --task mqar --steps 2000
  echo "=== ttt_hybrid4 charlm 1500 ==="; $PY train.py --model ttt_hybrid4 --task charlm --steps 1500
  echo "=== ttt_delta_hybrid mqar 2000 ==="; $PY train.py --model ttt_delta_hybrid --task mqar --steps 2000
  echo "=== ttt_delta_hybrid charlm 1500 ==="; $PY train.py --model ttt_delta_hybrid --task charlm --steps 1500
  echo "=== bounded_surprise mqar 2000 lr5e-4 ==="; $PY train.py --model bounded_surprise --task mqar --steps 2000 --lr 0.0005
  echo "=== bounded_surprise copy 1500 lr5e-4 ==="; $PY train.py --model bounded_surprise --task copy --steps 1500 --lr 0.0005
  echo "=== bounded_surprise charlm 1500 lr5e-4 ==="; $PY train.py --model bounded_surprise --task charlm --steps 1500 --lr 0.0005
  echo "=== switch transformer 2000 ==="; $PY train.py --model transformer --task switch --steps 2000
  echo "=== switch deltanet 2000 lr5e-4 ==="; $PY train.py --model deltanet --task switch --steps 2000 --lr 0.0005
  echo "=== switch ttt_fastweight 2000 ==="; $PY train.py --model ttt_fastweight --task switch --steps 2000
  echo "=== switch ttt_hybrid 2000 ==="; $PY train.py --model ttt_hybrid --task switch --steps 2000
  echo "=== switch hybrid31 2000 lr5e-4 ==="; $PY train.py --model hybrid31 --task switch --steps 2000 --lr 0.0005
  echo "=== switch bounded_surprise 2000 lr5e-4 ==="; $PY train.py --model bounded_surprise --task switch --steps 2000 --lr 0.0005
  echo "=== MATRIX5 DONE ==="
} 2>&1 | tee ../../logs/matrix5.log
