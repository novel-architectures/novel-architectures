"""Kaggle kernel: matrix 18 candidate 54b (orthogonal key + train at load).

54a was KILLED locally (the penalty works as a regulariser,
orth_fro 0.02 at lam=1.0, and changes nothing about retrieval);
54b is the spec-mandated completeness run: geometry on top of
52's load-matching, lam_orth=1.0 (the arm where the penalty
bites), trained at load (tp64). Runs on Kaggle GPU (Tesla T4
on this account) with TF32 OFF, per the coordinator's Kaggle
note. 30-step GPU smoke first (validates the bundle + device
path), then the 2000-step headline. Bar: MQAR >= 90.35% AND
sweep >= 66.5% at 64 pairs (52a + 5 pts). GPU numbers are NOT
drop-in comparable to the CPU table: a close call (within ~5
pts of a bar) gets decided on CPU, re-run locally.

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

hits = glob.glob("/kaggle/input/**/train_load56.py", recursive=True)
assert hits, "dataset not mounted (train_load56.py not found)"
DS_ROOT = os.path.dirname(hits[0])  # .../prototypes/torch_lab
LAB = "/kaggle/working/lab"
if os.path.exists(LAB):
    shutil.rmtree(LAB)
# Dataset root is 2 levels above the torch_lab dir.
ROOT_SRC = os.path.dirname(os.path.dirname(DS_ROOT))
shutil.copytree(ROOT_SRC, LAB)
sys.path.insert(0, os.path.join(LAB, "prototypes", "torch_lab"))
print("lab copied to", LAB, flush=True)

from train_load56 import run  # noqa: E402

KW = dict(task="mqar", train_pairs=64, lam=0.0, lam_orth=1.0,
          prefix="load56", device="cuda")

print("=== 54b GPU smoke: 30 steps ===", flush=True)
r = run(steps=30, **KW)
assert math.isfinite(r["final_train_loss"]), "smoke diverged"
assert r["heldout_accuracy"] > 0.016, "smoke at/below chance"
print("SMOKE OK", json.dumps({"mqar": r["heldout_accuracy"],
                              "loss": r["final_train_loss"],
                              "orth_fro_end": r["orth_fro_end"],
                              "device": r.get("device")}), flush=True)

print("=== 54b headline: 2000 steps, lam_orth 1.0, tp64 ===", flush=True)
r = run(steps=2000, **KW)
print("54B DONE", json.dumps({
    "mqar": r["heldout_accuracy"],
    "sweep": r["mqar_pair_sweep"],
    "hit8": r["hit_rate_8_pairs"],
    "hit64": r["hit_rate_64_pairs"],
    "hit128": r["hit_rate_128_pairs"],
    "margin64": r["margin_64_pairs"],
    "margin128": r["margin_128_pairs"],
    "orth_fro_start": r["orth_fro_start"],
    "orth_fro_end": r["orth_fro_end"],
    "ablation_read": r["ablation_read"],
    "seconds": r["seconds"],
    "device": r.get("device"),
    "params": r["params"],
}), flush=True)
