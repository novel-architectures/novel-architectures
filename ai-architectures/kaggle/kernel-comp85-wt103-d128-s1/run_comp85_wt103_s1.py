"""Kaggle kernel: candidate 93 seed-1 re-run — 85 on WikiText-103 (Matrix 29 headline).

Comp85 (81 + TTT hybrid) as a character LM on WikiText-103, d=128,
1500 steps, seed 1, AdamW lr 2e-3 — the exact budget of the WT2
baselines, corpus swapped WT2 -> WT-103. Runs only after 91 AND 92
land: an 85 WT-103 number without baselines proves nothing.

Bars: val ppl < TRM+TTT's WT-103 val ppl (from 92) AND stack-ablated
val ppl >= 2x intact. (WT2 reference: 85 val 2.264 / test 2.337,
TRM+TTT 2.862 / 2.935, transformer 8.847 / 8.946 — all Nov 17, same
eval shape, different corpus.) The vs-baseline ratios are computed
in the results section once 91/92 land; this kernel prints the raw
numbers + the ablation ratio only.

Adaptation (train_comp85_charlm.py): the exact 85 model
(Comp85Model = Comp68Model + TTTFastWeightLayer chunk=16 in the
recall column, vocab 64 -> 5008) as a sequence model — recall +
stack columns in parallel, summed normalized states through the
model's own vocab head; counter/parity + rcopy_head unused; plain
LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine
1.0 -> 0.1, eval tau 0.1. GPU numbers are NOT drop-in comparable
to CPU for close calls; report ppl plainly with device + TF32-off.

Pattern from kernel-comp85-wt2-d128: TF32 off, assert cuda, copy
dataset root to /kaggle/working/lab, smoke then headline, print
DONE JSONs. Dataset charlesblob/arch-lab, re-synced before push by
push-kernel.sh.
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

hits = glob.glob("/kaggle/input/**/prototypes/torch_lab/train_comp85_charlm.py",
                 recursive=True)
assert hits, "dataset not mounted (train_comp85_charlm.py not found)"
assert len(hits) == 1, f"ambiguous train_comp85_charlm.py hits: {hits}"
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

from train_comp85_charlm import run_charlm85  # noqa: E402

print("=== comp85 GPU smoke: 30 steps, d=128, seed 1, WT-103 ===", flush=True)
r = run_charlm85(steps=30, d=128, seed=1, lm_data="wikitext103", device="cuda")
assert math.isfinite(r["final_train_loss"]), "comp85 smoke diverged"
assert r["device"] == "cuda", f"comp85 smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 5008, f"comp85 vocab {r['lm_vocab']} != 5008"
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"]}), flush=True)

print("=== comp85 headline: 1500 steps, d=128, seed 1, WT-103 ===", flush=True)
r = run_charlm85(steps=1500, d=128, seed=1, lm_data="wikitext103", device="cuda")
print("COMP85-WT103-D128-S1 DONE", json.dumps({
    "val_ppl": r["val_perplexity"],
    "test_ppl": r["test_perplexity"],
    "val_acc": r["heldout_accuracy"],
    "eval_loss": r["eval_loss"],
    "seconds": r["seconds"],
    "device": r["device"],
    "device_name": r["device_name"],
    "params": r["params"],
    "params_active": r["params_active"],
    "ablation_stack_val_ppl": r["ablation_stack_val_perplexity"],
    "ablation_ratio": (r["ablation_stack_val_perplexity"]
                       / r["val_perplexity"]),
    "stack_diag_val": r["stack_diag_val"],
}), flush=True)
