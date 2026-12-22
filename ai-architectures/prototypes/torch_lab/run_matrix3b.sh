#!/bin/bash
cd "$(dirname "$0")"
PY=../../venv/bin/python
exec >> ../../logs/matrix3b.log 2>&1
echo "=== hybrid31 charlm lr5e-4 ==="; $PY train.py --model hybrid31 --task charlm --steps 1500 --lr 0.0005
echo "=== skip_lm charlm ==="; $PY train.py --model skip_lm --task charlm --steps 1500
echo "=== ttt_fastweight charlm ==="; $PY train.py --model ttt_fastweight --task charlm --steps 1500
echo "=== MATRIX3B DONE ==="
