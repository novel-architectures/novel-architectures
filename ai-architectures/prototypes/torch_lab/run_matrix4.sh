#!/bin/bash
# Longer-training check: do recurrent models catch up with more steps?
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== deltanet mqar 6000 lr5e-4 ==="; $PY train.py --model deltanet --task mqar --steps 6000 --lr 0.0005
  echo "=== transformer mqar 6000 ==="; $PY train.py --model transformer --task mqar --steps 6000
  echo "=== MATRIX4 DONE ==="
} 2>&1 | tee ../../logs/matrix4.log
