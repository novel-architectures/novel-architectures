#!/bin/bash
# Phase 7 matrix 12: ARMT (22), MemReasoner (23), HRM (24) + new-probe
# baselines. Runs AFTER matrix 11 finishes — never two trainings
# at once. Run in the FOREGROUND (background launches with setsid/&
# have died repeatedly when the parent turn ended).
#
# New probes first (no baselines existed): transformer + trm_attn on
# mqar16 / multihop / modadd, d=64, 2000 steps, seed 0 — the numbers
# the falsifiers are judged against. Plus trm_attn switch seed 2:
# phase 6 found switch bimodal (82.4% seed 1 vs 42.1% seed 0, same
# data, init only), so the transformer's switch pole (48.6%, one
# seed) is no longer secure; a third seed settles whether trm_attn
# owns switch.
#
# Falsifiers:
#  22 ARMT — MQAR-16: beat transformer head-to-head AND clear 40%.
#  23 MemReasoner — 2-hop MQAR: beat transformer AND clear 40%,
#     plus the order-shuffle ablation (reported as
#     heldout_accuracy_shuffled in the result JSON).
#  24 HRM — parity N=32 >70% (first parity win in the run) or
#     switch > transformer 48.6%.
#
# NOT run, with reason: armt charlm and hrm charlm. Smoke tests
# (30 steps) measured 1.59 s/step for armt and 3.75 s/step for hrm
# on charlm (T=128), i.e. ~40 min and ~94 min for 1500 steps, for
# numbers neither falsifier needs (both files expect mediocre
# char-LM). MemReasoner charlm is kept (0.32 s/step, ~8 min).
# A later phase can add armt/hrm charlm if the three-pole question
# needs it.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== transformer mqar16 2000 ==="; $PY train.py --model transformer --task mqar16 --steps 2000
  echo "=== transformer multihop 2000 ==="; $PY train.py --model transformer --task multihop --steps 2000
  echo "=== transformer modadd 2000 ==="; $PY train.py --model transformer --task modadd --steps 2000
  echo "=== trm_attn mqar16 2000 ==="; $PY train.py --model trm_attn --task mqar16 --steps 2000
  echo "=== trm_attn multihop 2000 ==="; $PY train.py --model trm_attn --task multihop --steps 2000
  echo "=== trm_attn modadd 2000 ==="; $PY train.py --model trm_attn --task modadd --steps 2000
  echo "=== trm_attn switch 2000 seed2 ==="; $PY train.py --model trm_attn --task switch --steps 2000 --seed 2
  echo "=== armt mqar16 2000 ==="; $PY train.py --model armt --task mqar16 --steps 2000
  echo "=== armt mqar 2000 ==="; $PY train.py --model armt --task mqar --steps 2000
  echo "=== armt multihop 2000 ==="; $PY train.py --model armt --task multihop --steps 2000
  echo "=== memreasoner multihop 2000 ==="; $PY train.py --model memreasoner --task multihop --steps 2000
  echo "=== memreasoner mqar 2000 ==="; $PY train.py --model memreasoner --task mqar --steps 2000
  echo "=== memreasoner switch 2000 ==="; $PY train.py --model memreasoner --task switch --steps 2000
  echo "=== memreasoner charlm 1500 ==="; $PY train.py --model memreasoner --task charlm --steps 1500
  echo "=== hrm parity 1000 ==="; $PY train.py --model hrm --task parity --steps 1000
  echo "=== hrm switch 2000 ==="; $PY train.py --model hrm --task switch --steps 2000
  echo "=== hrm modadd 2000 ==="; $PY train.py --model hrm --task modadd --steps 2000
  echo "=== hrm mqar 2000 ==="; $PY train.py --model hrm --task mqar --steps 2000
  echo "=== hrm parity-gen 1500 ==="; $PY eval_parity_gen.py --model hrm --train-len 16 --steps 1500
  echo "=== MATRIX12 DONE ==="
} 2>&1 | tee ../../logs/matrix12.log
