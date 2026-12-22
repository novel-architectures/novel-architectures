#!/bin/bash
# Matrix 17 — Phase B SMOKES only (56, 54, 55).
# Local CPU box, FOREGROUND only, never two trainings at once.
# Guarded: re-running skips finished runs (result file exists).
# Headlines are NOT in this script — they launch after the smokes
# are read and the go/no-go call is made per spec.
cd "$(dirname "$0")"
PY=../../venv/bin/python
R=../../results
{
  echo "=== 56a smoke: key_dim=32, train at 64 pairs, 200 steps ==="
  [ -f $R/torch-load56-mqar-s200-lam0.0-tp64-kd32.json ] || $PY train_load56.py --prefix load56 --task mqar --steps 200 --train-pairs 64 --lam 0.0 --key-dim 32 --val-dim 32
  echo "=== 56b smoke: mixed-load {8,64}, key_dim=16, 200 steps ==="
  [ -f $R/torch-load56-mqar-s200-lam0.0-mix8-64.json ] || $PY train_load56.py --prefix load56 --task mqar --steps 200 --train-pairs-list 8 64 --lam 0.0
  echo "=== 54 lam-orth smoke sweep: 0.01 / 0.1 / 1.0 + control, 200 steps ==="
  [ -f $R/torch-load54-mqar-s200-lam0.0-lo0.01.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 200 --lam 0.0 --lam-orth 0.01
  [ -f $R/torch-load54-mqar-s200-lam0.0-lo0.1.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 200 --lam 0.0 --lam-orth 0.1
  [ -f $R/torch-load54-mqar-s200-lam0.0-lo1.0.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 200 --lam 0.0 --lam-orth 1.0
  [ -f $R/torch-load54-mqar-s200-lam0.0.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 200 --lam 0.0 --lam-orth 0.0
  echo "=== 55 tau smoke sweep: switch + mqar 200 steps, tau 0.01 / 0.05 ==="
  [ -f $R/torch-act_trm_attn-switch-s200-tau0.01.json ] || $PY train.py --model act_trm_attn --task switch --steps 200 --ponder-tau 0.01
  [ -f $R/torch-act_trm_attn-switch-s200-tau0.05.json ] || $PY train.py --model act_trm_attn --task switch --steps 200 --ponder-tau 0.05
  [ -f $R/torch-act_trm_attn-mqar-s200-tau0.01.json ] || $PY train.py --model act_trm_attn --task mqar --steps 200 --ponder-tau 0.01
  [ -f $R/torch-act_trm_attn-mqar-s200-tau0.05.json ] || $PY train.py --model act_trm_attn --task mqar --steps 200 --ponder-tau 0.05
  echo "=== MATRIX17B SMOKE DONE ==="
} 2>&1 | tee -a ../../logs/matrix17.log
