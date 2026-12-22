#!/bin/bash
# Phase 3 matrix 7: RLT (candidate 12) and TRM (candidate 13).
# The parity falsifier is the point: train parity at fixed length 32
# AND length-generalisation (train 16, test to 64) for both.
# TRM recursion dial: same training (r=3), eval at r=1 and r=6.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== rlt parity 1000 ==="; $PY train.py --model rlt --task parity --steps 1000
  echo "=== trm parity 1000 ==="; $PY train.py --model trm --task parity --steps 1000
  echo "=== rlt parity-gen train16 ==="; $PY eval_parity_gen.py --model rlt --train-len 16 --steps 1500
  echo "=== trm parity-gen train16 ==="; $PY eval_parity_gen.py --model trm --train-len 16 --steps 1500
  echo "=== trm parity 1000 eval_r6 ==="; $PY train.py --model trm --task parity --steps 1000 --eval_r 6
  echo "=== trm parity 1000 eval_r1 ==="; $PY train.py --model trm --task parity --steps 1000 --eval_r 1
  echo "=== rlt mqar 2000 ==="; $PY train.py --model rlt --task mqar --steps 2000
  echo "=== trm mqar 2000 ==="; $PY train.py --model trm --task mqar --steps 2000
  echo "=== rlt copy 1500 ==="; $PY train.py --model rlt --task copy --steps 1500
  echo "=== trm copy 1500 ==="; $PY train.py --model trm --task copy --steps 1500
  echo "=== rlt switch 2000 ==="; $PY train.py --model rlt --task switch --steps 2000
  echo "=== trm switch 2000 ==="; $PY train.py --model trm --task switch --steps 2000
  echo "=== trm switch 2000 eval_r6 ==="; $PY train.py --model trm --task switch --steps 2000 --eval_r 6
  echo "=== rlt charlm 1500 ==="; $PY train.py --model rlt --task charlm --steps 1500
  echo "=== trm charlm 1500 ==="; $PY train.py --model trm --task charlm --steps 1500
  echo "=== MATRIX7 DONE ==="
} 2>&1 | tee ../../logs/matrix7.log
