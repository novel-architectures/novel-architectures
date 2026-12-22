#!/bin/bash
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== deltanet parity lr5e-4 ==="; $PY train.py --model deltanet --task parity --steps 1000 --lr 0.0005
  echo "=== ttt_fastweight parity ==="; $PY train.py --model ttt_fastweight --task parity --steps 1000
  echo "=== scm parity ==="; $PY train.py --model scm --task parity --steps 1000
  echo "=== scm parity-gen ==="; $PY eval_parity_gen.py --model scm --train-len 16 --steps 1500
  echo "=== transformer parity-gen ==="; $PY eval_parity_gen.py --model transformer --train-len 16 --steps 1500
  echo "=== MATRIX2B DONE ==="
} 2>&1 | tee ../../logs/matrix2b.log
