"""Kaggle kernel: 68-joint at d=128 (Kaggle GPU track, job 2).

Scale-up of the weakened-pass composition: the 68 joint model
(teacher-forced stack + 52-read + 40-counter, seed 1's passing init)
at d=128, 2000 joint steps, seed 1. Build: matrix-21
train_comp68_joint.py + comp68.py + scm.py teacher-forcing hooks,
mechanically ported to GPU by build_comp68_gpu.py
(train_comp68_joint_gpu.py) with --d 128. Teacher-forcing schedule
and entropy floor stay as in the d=64 run (p_tf 1.0 -> 0 over steps
0-600, w_act cosine 1.0 -> 0 over steps 0-1200, floor 0.5*max(0,
0.5-H) while tau > 0.5).

Falsifier: rcopy >= 90% AND MQAR > 46.7% AND parity len 32 > 80% in
one model (59's joint falsifier), PLUS the d=128 numbers must beat
the d=64 joint numbers (rcopy 99.3%, MQAR 89.2%, parity 100%, sweep
61.5% at 64) on at least the MQAR leg — if width helps recall, MQAR
should rise toward the d=128 trm_attn numbers (89.0%); if it
collapses like ttt_delta_hybrid did at d=128 (MQAR 1.8%, NaN),
record the cliff honestly.

Runs on Kaggle GPU (Tesla T4) with TF32 OFF. 200-step GPU smoke
first (validates the bundle + device path), then the 2000-step
headline. GPU numbers are NOT drop-in comparable to the CPU table
— a close call (within ~5 pts of a bar) gets decided on CPU.

The dataset (charlesblob/arch-lab) is copied to /kaggle/working so
the trainer's ROOT-relative results path is writable; the run prints
its full result JSON, also written to /kaggle/working/lab/results/.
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
      torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn",
      torch.backends.cudnn.allow_tf32, flush=True)
assert torch.cuda.is_available(), "GPU not granted to this kernel"

hits = glob.glob("/kaggle/input/**/train_comp68_joint_gpu.py", recursive=True)
assert hits, "dataset not mounted (train_comp68_joint_gpu.py not found)"
DS_ROOT = os.path.dirname(hits[0])  # .../prototypes/torch_lab
LAB = "/kaggle/working/lab"
if os.path.exists(LAB):
    shutil.rmtree(LAB)
# Dataset root is 2 levels above the torch_lab dir.
ROOT_SRC = os.path.dirname(os.path.dirname(DS_ROOT))
shutil.copytree(ROOT_SRC, LAB)
sys.path.insert(0, os.path.join(LAB, "prototypes", "torch_lab"))
print("lab copied to", LAB, flush=True)

from train_comp68_joint_gpu import run  # noqa: E402

print("=== 68-joint d=128 GPU smoke: 200 steps, seed 1 ===", flush=True)
r = run(steps=200, seed=1, d=128, device="cuda")
assert math.isfinite(r["final_train_loss"]), "smoke diverged"
assert r["device"] == "cuda", f"smoke not on cuda: {r['device']}"
assert r.get("smoke_pass") is True, f"smoke_pass false: {r.get('smoke_pass')}"
print("SMOKE OK", json.dumps({
    "rcopy": r["heldout_accuracy"]["rcopy"],
    "mqar": r["heldout_accuracy"]["mqar"],
    "parity16": r["parity_by_len"]["16"],
    "sweep64": r["mqar_pair_sweep"]["64"],
    "device": r["device"]}), flush=True)

print("=== 68-joint d=128 headline: 2000 steps, seed 1 ===", flush=True)
r = run(steps=2000, seed=1, d=128, device="cuda")
print("COMP68-JOINT-D128 DONE", json.dumps({
    "rcopy": r["heldout_accuracy"]["rcopy"],
    "mqar": r["heldout_accuracy"]["mqar"],
    "parity": r["parity_by_len"],
    "sweep": r["mqar_pair_sweep"],
    "family_bar": r["falsifier_family_bar"],
    "sweep_64": r["falsifier_sweep_64"],
    "parity_full": r["falsifier_parity_full"],
    "dissociation": {"read": r["dissociation_read"],
                     "stack": r["dissociation_stack"],
                     "register": r["dissociation_register"]},
    "gold_split": {"push": r["gold_input_push_rate"],
                   "noop": r["gold_mid_noop_rate"],
                   "pop": r["gold_output_pop_rate"]},
    "seconds": r["seconds"], "device": r["device"],
    "params": r["params"]}), flush=True)
