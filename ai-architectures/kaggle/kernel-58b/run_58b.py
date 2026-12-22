"""Kaggle kernel: matrix 18 candidate 58b (widened value path).

58a (two-hop) was KILLED locally; 58b is the value-capacity
attribution: 52's exact model, single hop, val_dim 16 -> 32.
Runs on Kaggle GPU (2x Tesla T4 on this account) with TF32 OFF,
per the coordinator's Kaggle note. 30-step GPU smoke first
(validates the bundle + device path), then the 2000-step
headline. Bar: MQAR >= 90.35% AND sweep >= 61.5% at 64 AND
>= 40.4% at 128 pairs. GPU numbers are NOT drop-in comparable
to the CPU table: a close call (within ~5 pts of a bar) gets
decided on CPU, re-run locally.

The dataset (charlesblob/arch-lab) is copied to /kaggle/working
so the trainer's ROOT-relative results path is writable; the
trainer prints the full result JSON, which is also written to
/kaggle/working/lab/results/.
"""
import glob
import json
import math
import os
import shutil
import sys

import torch

# TF32 OFF (coordinator rule): exact matmuls, CPU-comparable math.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "-", "tf32_matmul",
      torch.backends.cuda.matmul.allow_tf32, flush=True)
assert torch.cuda.is_available(), "GPU not granted to this kernel"

hits = glob.glob("/kaggle/input/**/train_load58.py", recursive=True)
assert hits, "dataset not mounted (train_load58.py not found)"
DS_ROOT = os.path.dirname(hits[0])  # .../prototypes/torch_lab
LAB = "/kaggle/working/lab"
if os.path.exists(LAB):
    shutil.rmtree(LAB)
# Dataset root is 2 levels above the torch_lab dir.
ROOT_SRC = os.path.dirname(os.path.dirname(DS_ROOT))
shutil.copytree(ROOT_SRC, LAB)
sys.path.insert(0, os.path.join(LAB, "prototypes", "torch_lab"))
print("lab copied to", LAB, flush=True)

from train_load58 import run  # noqa: E402

KW = dict(task="mqar", train_pairs=64, lam=0.0, hops=1, val_dim=32,
          prefix="load58", device="cuda")

print("=== 58b GPU smoke: 30 steps ===", flush=True)
r = run(steps=30, **KW)
assert math.isfinite(r["final_train_loss"]), "smoke diverged"
assert r["heldout_accuracy"] > 0.016, "smoke at/below chance"
print("SMOKE OK", json.dumps({"mqar": r["heldout_accuracy"],
                              "loss": r["final_train_loss"],
                              "device": r.get("device")}), flush=True)

print("=== 58b headline: 2000 steps, val_dim 32, hops 1 ===", flush=True)
r = run(steps=2000, **KW)
print("58B DONE", json.dumps({
    "mqar": r["heldout_accuracy"],
    "sweep": r["mqar_pair_sweep"],
    "hit8": r["hit_rate_8_pairs"],
    "hit64": r["hit_rate_64_pairs"],
    "hit128": r["hit_rate_128_pairs"],
    "margin64": r["margin_64_pairs"],
    "margin128": r["margin_128_pairs"],
    "ablation_read": r["ablation_read"],
    "seconds": r["seconds"],
    "device": r.get("device"),
    "params": r["params"],
}), flush=True)
