#!/bin/bash
# Matrix 17 — Phase B HEADLINES (56, 54, 55).
# Local CPU box, FOREGROUND only, never two trainings at once.
# Guarded: re-running skips finished runs (result file exists).
# Smoke calls (all read before writing this script):
#  56a: margin64 +1.04 (2.6x 52a smoke) — capacity mechanism alive
#       despite hit8 82% at smoke; headline decides.
#  56b: smoke_pass TRUE (MQAR 89.9% at 200 steps, hit8 95.9%).
#  54: lam-orth 1.0 is the arm where the penalty bites (orth_fro
#      2.72 -> 0.20, margin64 flips +0.39); 0.1 barely moves it
#      (2.72 -> 2.60, margin64 -0.21 = control). Headline runs BOTH
#      1.0 and the spec-default 0.1, plus the mandatory lam=0 control.
#  55: ponder 2.1-2.3 (not collapsed), halt1 <50%, but the pre/post
#      split is flat at smoke (+0.002-0.004). Headline at spec
#      default tau=0.05; seed-1 confirmation runs separately, only
#      if the headline passes.
cd "$(dirname "$0")"
PY=../../venv/bin/python
R=../../results
{
  echo "=== 56a headline: key_dim=32, train at 64 pairs, 2000 steps ==="
  [ -f $R/torch-load56-mqar-lam0.0-kd32-tp64.json ] || $PY train_load56.py --prefix load56 --task mqar --steps 2000 --train-pairs 64 --lam 0.0 --key-dim 32 --val-dim 32
  echo "=== 56b headline: mixed-load {8,64}, key_dim=16, 2000 steps ==="
  [ -f $R/torch-load56-mqar-lam0.0-mix8-64.json ] || $PY train_load56.py --prefix load56 --task mqar --steps 2000 --train-pairs-list 8 64 --lam 0.0
  echo "=== 54a headline lam-orth=1.0 (mechanism arm), 2000 steps ==="
  [ -f $R/torch-load54-mqar-lam0.0-lo1.0.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 1.0
  echo "=== 54a headline lam-orth=0.1 (spec default), 2000 steps ==="
  [ -f $R/torch-load54-mqar-lam0.0-lo0.1.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 0.1
  echo "=== 54 lam=0 control (mandatory, same code path), 2000 steps ==="
  [ -f $R/torch-load54-mqar-lam0.0.json ] || $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 0.0
  echo "=== 55 headline switch 2000, tau=0.05 ==="
  [ -f $R/torch-act_trm_attn-switch-tau0.05.json ] || $PY train.py --model act_trm_attn --task switch --steps 2000 --ponder-tau 0.05
  echo "=== 55 headline mqar 2000, tau=0.05 ==="
  [ -f $R/torch-act_trm_attn-mqar-tau0.05.json ] || $PY train.py --model act_trm_attn --task mqar --steps 2000 --ponder-tau 0.05
  echo "=== MATRIX17B DONE ==="
} 2>&1 | tee -a ../../logs/matrix17.log
