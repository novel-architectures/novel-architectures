#!/bin/bash
# Full toy-task matrix. Logs to ../../logs/matrix1.log
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  for m in transformer deltanet hybrid31 surprise_delta ttt_fastweight; do
    echo "=== $m mqar ==="; $PY train.py --model $m --task mqar --steps 2000
  done
  for m in transformer deltanet surprise_delta; do
    echo "=== $m copy ==="; $PY train.py --model $m --task copy --steps 1500
  done
  for m in transformer deltanet surprise_delta ttt_fastweight; do
    echo "=== $m parity ==="; $PY train.py --model $m --task parity --steps 1000
  done
  echo "=== ALL DONE ==="
} 2>&1 | tee ../../logs/matrix1.log
