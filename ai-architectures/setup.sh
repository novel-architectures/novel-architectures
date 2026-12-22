#!/bin/bash
# Setup for the novel AI architecture burn.
# Reinstalls CPU torch into ./venv if missing. Safe to re-run.
set -e
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
fi
./venv/bin/python -m pip install --quiet --upgrade pip
./venv/bin/python -m pip install --quiet numpy scipy
# CPU-only torch, no CUDA wheels.
./venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
./venv/bin/python -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "setup done"
