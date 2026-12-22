#!/bin/bash
# Matrix 17 — Phase A (scale-ups) + Step 0 port verification.
# Local CPU box, FOREGROUND only, never two trainings at once.
# Guarded: re-running skips finished runs (result file exists).
# Run AFTER the matrix-16 followup finishes (check pgrep [t]rain.py).
#
# Order: Step 0 (52a smoke reproduction — verifies the --train-pairs
# port + sweep-to-128 before anything else), A2 (40 d=128, cheap),
# A4 (trm_attn 6000), A3 (ARMT 2-hop d=128, seeds 0+1), A5-MQAR
# (trm_ttt 6000 d=128), A1-smoke (52 d=128, 30 steps — cost estimate
# for the 2000-step decision; headline itself is NOT run here: at
# T=193/d=128 it is a Kaggle job, offered to Cosmortis in tasks.md
# if the smoke projects >~2h, or a 1000-step local run reported as such).
cd "$(dirname "$0")"
PY=../../venv/bin/python
R=../../results
{
  echo "=== STEP 0: 52a smoke reproduction (port verification) ==="
  echo "expect: MQAR ~80% (52a smoke 80.2%), hit8 >=90%, margin64 > 48 smoke"
  [ -f $R/torch-load52-mqar-s200-lam0.0-tp64.json ] || $PY train_load56.py --prefix load52 --task mqar --steps 200 --train-pairs 64 --lam 0.0
  echo "=== A2: candidate 40 (binary counter) parity d=128 ==="
  [ -f $R/torch-bincount-parity-d128.json ] || $PY train_bincount.py --task parity --steps 1000 --d 128
  echo "=== A4: trm_attn MQAR 6000 steps d=64 ==="
  [ -f $R/torch-trm_attn-mqar-s6000.json ] || $PY train.py --model trm_attn --task mqar --steps 6000
  echo "=== A3: ARMT 2-hop d=128 seed 0 ==="
  [ -f $R/torch-armt-multihop-d128.json ] || $PY train.py --model armt --task multihop --steps 2000 --d 128
  echo "=== A3: ARMT 2-hop d=128 seed 1 ==="
  [ -f $R/torch-armt-multihop-d128-seed1.json ] || $PY train.py --model armt --task multihop --steps 2000 --d 128 --seed 1
  echo "=== A5-MQAR: trm_ttt MQAR 6000 steps d=128 ==="
  [ -f $R/torch-trm_ttt-mqar-d128-s6000.json ] || $PY train.py --model trm_ttt --task mqar --steps 6000 --d 128
  echo "=== A1-SMOKE: 52 at d=128, 30 steps (cost estimate only) ==="
  [ -f $R/torch-load52-mqar-d128-s30-lam0.0-tp64.json ] || $PY train_load56.py --prefix load52 --task mqar --steps 30 --train-pairs 64 --lam 0.0 --d 128
  echo "=== MATRIX17A DONE ==="
} 2>&1 | tee -a ../../logs/matrix17.log
