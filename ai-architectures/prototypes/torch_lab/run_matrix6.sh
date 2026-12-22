#!/bin/bash
# Phase 2 matrix 6: scale-up + ablations. Launch AFTER matrix5 finishes.
# - d=128 (4x params) for the main models: does the recall gap close at scale?
# - 6000-step MQAR for the TTT hybrids: does longer training close the gap?
# - TTT chunk-size ablation (8 vs 16 vs 32) on char-LM and MQAR.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== transformer mqar 2000 d128 ==="; $PY train.py --model transformer --task mqar --steps 2000 --d 128
  echo "=== transformer charlm 1500 d128 ==="; $PY train.py --model transformer --task charlm --steps 1500 --d 128
  echo "=== ttt_hybrid mqar 2000 d128 ==="; $PY train.py --model ttt_hybrid --task mqar --steps 2000 --d 128
  echo "=== ttt_hybrid charlm 1500 d128 ==="; $PY train.py --model ttt_hybrid --task charlm --steps 1500 --d 128
  echo "=== hybrid31 mqar 2000 d128 lr5e-4 ==="; $PY train.py --model hybrid31 --task mqar --steps 2000 --lr 0.0005 --d 128
  echo "=== hybrid31 charlm 1500 d128 lr5e-4 ==="; $PY train.py --model hybrid31 --task charlm --steps 1500 --lr 0.0005 --d 128
  echo "=== deltanet mqar 2000 d128 lr5e-4 ==="; $PY train.py --model deltanet --task mqar --steps 2000 --lr 0.0005 --d 128
  echo "=== ttt_hybrid mqar 6000 ==="; $PY train.py --model ttt_hybrid --task mqar --steps 6000
  echo "=== ttt_hybrid4 mqar 6000 ==="; $PY train.py --model ttt_hybrid4 --task mqar --steps 6000
  echo "=== bounded_surprise mqar 6000 lr5e-4 ==="; $PY train.py --model bounded_surprise --task mqar --steps 6000 --lr 0.0005
  echo "=== ttt chunk8 charlm 1500 ==="; $PY train.py --model ttt_fastweight --task charlm --steps 1500 --chunk 8
  echo "=== ttt chunk32 charlm 1500 ==="; $PY train.py --model ttt_fastweight --task charlm --steps 1500 --chunk 32
  echo "=== ttt chunk8 mqar 2000 ==="; $PY train.py --model ttt_fastweight --task mqar --steps 2000 --chunk 8
  echo "=== ttt chunk32 mqar 2000 ==="; $PY train.py --model ttt_fastweight --task mqar --steps 2000 --chunk 32
  echo "=== MATRIX6 DONE ==="
} 2>&1 | tee ../../logs/matrix6.log
