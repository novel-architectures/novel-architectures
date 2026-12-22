#!/bin/bash
# Reruns: fixed delta init (small write gate, slow decay), fixed TTT
# einsum, fixed copy target window. Delta models at lr 5e-4.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== deltanet mqar lr5e-4 ==="; $PY train.py --model deltanet --task mqar --steps 2000 --lr 0.0005
  echo "=== surprise_delta mqar lr5e-4 ==="; $PY train.py --model surprise_delta --task mqar --steps 2000 --lr 0.0005
  echo "=== ttt_fastweight mqar ==="; $PY train.py --model ttt_fastweight --task mqar --steps 2000
  echo "=== skm mqar ==="; $PY train.py --model skm --task mqar --steps 2000
  echo "=== transformer copy ==="; $PY train.py --model transformer --task copy --steps 1500
  echo "=== deltanet copy lr5e-4 ==="; $PY train.py --model deltanet --task copy --steps 1500 --lr 0.0005
  echo "=== surprise_delta copy lr5e-4 ==="; $PY train.py --model surprise_delta --task copy --steps 1500 --lr 0.0005
  echo "=== deltanet parity lr5e-4 ==="; $PY train.py --model deltanet --task parity --steps 1000 --lr 0.0005
  echo "=== surprise_delta parity lr5e-4 ==="; $PY train.py --model surprise_delta --task parity --steps 1000 --lr 0.0005
  echo "=== ttt_fastweight parity ==="; $PY train.py --model ttt_fastweight --task parity --steps 1000
  echo "=== scm parity ==="; $PY train.py --model scm --task parity --steps 1000
  echo "=== MATRIX2 DONE ==="
} 2>&1 | tee ../../logs/matrix2.log
