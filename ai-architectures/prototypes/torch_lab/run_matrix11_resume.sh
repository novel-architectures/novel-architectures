#!/bin/bash
# Phase 6 matrix 11 RESUME: matrix11 was killed by a runtime restart
# during ttt_trm_attn copy. ttt_trm_attn mqar (84.2%) already finished
# and its result file exists, so it is NOT re-run. Only the 11 missing
# runs below.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== ttt_trm_attn copy 1500 ==="; $PY train.py --model ttt_trm_attn --task copy --steps 1500
  echo "=== ttt_trm_attn charlm 1500 ==="; $PY train.py --model ttt_trm_attn --task charlm --steps 1500
  echo "=== ttt_trm_attn switch 2000 ==="; $PY train.py --model ttt_trm_attn --task switch --steps 2000
  echo "=== nsa mqar 2000 ==="; $PY train.py --model nsa --task mqar --steps 2000
  echo "=== nsa copy 1500 ==="; $PY train.py --model nsa --task copy --steps 1500
  echo "=== nsa charlm 1500 ==="; $PY train.py --model nsa --task charlm --steps 1500
  echo "=== nsa switch 2000 ==="; $PY train.py --model nsa --task switch --steps 2000
  echo "=== trm_attn mqar 2000 seed1 ==="; $PY train.py --model trm_attn --task mqar --steps 2000 --seed 1
  echo "=== trm_attn copy 1500 seed1 ==="; $PY train.py --model trm_attn --task copy --steps 1500 --seed 1
  echo "=== trm_attn switch 2000 seed1 ==="; $PY train.py --model trm_attn --task switch --steps 2000 --seed 1
  echo "=== trm_ttt mqar 2000 seed1 ==="; $PY train.py --model trm_ttt --task mqar --steps 2000 --seed 1
  echo "=== MATRIX11 RESUME DONE ==="
} 2>&1 | tee -a ../../logs/matrix11.log
