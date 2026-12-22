#!/bin/bash
# Char-LM (Tiny Shakespeare) + fair hybrid MQAR rerun at safe LR.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== hybrid31 mqar lr5e-4 ==="; $PY train.py --model hybrid31 --task mqar --steps 2000 --lr 0.0005
  echo "=== transformer charlm ==="; $PY train.py --model transformer --task charlm --steps 1500
  echo "=== deltanet charlm lr5e-4 ==="; $PY train.py --model deltanet --task charlm --steps 1500 --lr 0.0005
  echo "=== hybrid31 charlm lr5e-4 ==="; $PY train.py --model hybrid31 --task charlm --steps 1500 --lr 0.0005
  echo "=== skip_lm charlm ==="; $PY train.py --model skip_lm --task charlm --steps 1500
  echo "=== ttt_fastweight charlm ==="; $PY train.py --model ttt_fastweight --task charlm --steps 1500
  echo "=== MATRIX3 DONE ==="
} 2>&1 | tee ../../logs/matrix3.log
