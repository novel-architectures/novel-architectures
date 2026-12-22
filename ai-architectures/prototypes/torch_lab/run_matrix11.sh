#!/bin/bash
# Phase 6 matrix 11: the three-pole stack + NSA (fixed) + confirmations.
# - ttt_trm_attn (candidate 21): TTT + TRM + attention, one layer
#   per pole. The headline test of the run.
# - NSA (candidate 17): the matrix8 runs never happened (two bugs
#   found and fixed in phase 6: broadcasting in block-index math,
#   and softmax over all -inf for early queries). Real smoke test
#   passed this time (30 steps, finite loss, gates ~uniform).
# - trm_attn seed 1 (MQAR/copy/switch) and trm_ttt seed 1 (MQAR):
#   the phase-4 wins are single-seed and need confirmation.
# Runs AFTER matrix10 finishes — never two trainings at once.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== ttt_trm_attn mqar 2000 ==="; $PY train.py --model ttt_trm_attn --task mqar --steps 2000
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
  echo "=== MATRIX11 DONE ==="
} 2>&1 | tee ../../logs/matrix11.log
