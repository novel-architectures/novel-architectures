#!/bin/bash
# Phase 5 matrix 10: CRAM energy descent on parity (candidate 20).
# Plain pairwise CRAM is provably unable to solve parity (its field
# is a linear threshold function of the inputs) — expect ~50%.
# The latent version (hidden cells, hard-EM training) is the real
# test: threshold circuits CAN compute XOR. If latent CRAM learns
# parity, it is the first model in the whole run to do so.
# Runs AFTER matrix8 finishes — never two trainings at once.
cd "$(dirname "$0")"
PY=../../venv/bin/python
{
  echo "=== cram plain n16 seed0 ==="; $PY parity_cram.py --n 16 --hidden 0 --steps 500 --seed 0
  echo "=== cram plain n16 seed1 ==="; $PY parity_cram.py --n 16 --hidden 0 --steps 500 --seed 1
  echo "=== cram latent H16 n16 seed0 ==="; $PY parity_cram.py --n 16 --hidden 16 --steps 500 --seed 0
  echo "=== cram latent H16 n16 seed1 ==="; $PY parity_cram.py --n 16 --hidden 16 --steps 500 --seed 1
  echo "=== cram latent H32 n16 seed0 ==="; $PY parity_cram.py --n 16 --hidden 32 --steps 500 --seed 0
  echo "=== MATRIX10 DONE ==="
} 2>&1 | tee ../../logs/matrix10.log
