"""Kaggle kernel: candidate 92 seed-1 re-run — TRM+TTT WikiText-103 baseline.

Seed-1 re-run of candidate 92 (verification §5): the WT-103
numbers are single-seed until this runs. TRM+TTT, d=128, 1500 steps,
seed 1, AdamW lr 2e-3 — identical budget to seed 0. — the
exact budget of the WT2 baselines (trm_ttt val ppl 2.862 / test
2.935 vs transformer 8.847 / 8.946, Nov 17). Runs only after 91
lands — if 91 is killed as a pipeline, this does not run.

Bar: val ppl < transformer's WT-103 val ppl (from 91) AND test ppl
finite and < 2x val. No absolute ppl bar is set: the honest
comparison on a new corpus is relative to the baseline run on the
same corpus. Val >= transformer = KILLED as a harder-data edge.

Runs on Kaggle GPU (Tesla T4) with TF32 OFF. Union vocab 5,008
chars; train.py --lm-data wikitext103 path, via device-aware
train_gpu.py. 30-step GPU smoke first, then the 1500-step headline.
GPU numbers are NOT drop-in comparable to the CPU table — a close
call (within ~5 pts of a bar) gets decided on CPU.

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

hits = glob.glob("/kaggle/input/**/prototypes/torch_lab/train_gpu.py",
                 recursive=True)
assert hits, "dataset not mounted (train_gpu.py not found)"
assert len(hits) == 1, f"ambiguous train_gpu.py hits: {hits}"
DS_ROOT = os.path.dirname(hits[0])  # .../prototypes/torch_lab
assert DS_ROOT.endswith("prototypes/torch_lab"), DS_ROOT
LAB = "/kaggle/working/lab"
if os.path.exists(LAB):
    shutil.rmtree(LAB)
# Dataset root is 2 levels above the torch_lab dir.
ROOT_SRC = os.path.dirname(os.path.dirname(DS_ROOT))
shutil.copytree(ROOT_SRC, LAB)
sys.path.insert(0, os.path.join(LAB, "prototypes", "torch_lab"))
print("lab copied to", LAB, flush=True)

# WT-103 data must be in the bundle.
for f in ("train.txt", "valid.txt", "test.txt"):
    p = os.path.join(LAB, "data", "wikitext103-raw-v1", f)
    assert os.path.exists(p), f"missing WT-103 file in bundle: {p}"
print("WT-103 files present", flush=True)

from train_gpu import run_gpu  # noqa: E402

print("=== trm_ttt GPU smoke: 30 steps, d=128, seed 1, WT-103 ===", flush=True)
r = run_gpu("trm_ttt", steps=30, d=128, seed=1, lm_data="wikitext103", device="cuda")
assert math.isfinite(r["final_train_loss"]), "trm_ttt smoke diverged"
assert r["device"] == "cuda", f"trm_ttt smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 5008, f"trm_ttt vocab {r['lm_vocab']} != 5008"
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"]}), flush=True)

print("=== trm_ttt headline: 1500 steps, d=128, seed 1, WT-103 ===", flush=True)
r = run_gpu("trm_ttt", steps=1500, d=128, seed=1, lm_data="wikitext103", device="cuda")
print("TRM-TTT-WT103-D128-S1 DONE", json.dumps({
    "val_ppl": r["val_perplexity"],
    "test_ppl": r["test_perplexity"],
    "val_acc": r["heldout_accuracy"],
    "eval_loss": r["eval_loss"],
    "seconds": r["seconds"],
    "device": r["device"],
    "device_name": r["device_name"],
    "params": r["params"],
}), flush=True)
