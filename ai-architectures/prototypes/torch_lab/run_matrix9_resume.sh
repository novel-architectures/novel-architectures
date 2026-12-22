#!/bin/bash
# Resume of matrix9 after runtime restart killed it during trm mqar 6000.
# seed1 MQAR (56.2%) and copy (88.2%) already done — not re-run.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== trm mqar 6000 ==="; $PY train.py --model trm --task mqar --steps 6000
  echo "=== trm mqar 2000 d128 ==="; $PY train.py --model trm --task mqar --steps 2000 --d 128
  echo "=== trm copy 1500 d128 ==="; $PY train.py --model trm --task copy --steps 1500 --d 128
  echo "=== trm switch 2000 seed1 ==="; $PY train.py --model trm --task switch --steps 2000 --seed 1
  echo "=== trm_ttt mqar 2000 ==="; $PY train.py --model trm_ttt --task mqar --steps 2000
  echo "=== trm_ttt copy 1500 ==="; $PY train.py --model trm_ttt --task copy --steps 1500
  echo "=== trm_ttt charlm 1500 ==="; $PY train.py --model trm_ttt --task charlm --steps 1500
  echo "=== trm_ttt switch 2000 ==="; $PY train.py --model trm_ttt --task switch --steps 2000
  echo "=== trm_attn mqar 2000 ==="; $PY train.py --model trm_attn --task mqar --steps 2000
  echo "=== trm_attn copy 1500 ==="; $PY train.py --model trm_attn --task copy --steps 1500
  echo "=== trm_attn charlm 1500 ==="; $PY train.py --model trm_attn --task charlm --steps 1500
  echo "=== trm_attn switch 2000 ==="; $PY train.py --model trm_attn --task switch --steps 2000
  echo "=== MATRIX9 RESUME DONE ==="
} 2>&1 | tee -a ../../logs/matrix9.log
