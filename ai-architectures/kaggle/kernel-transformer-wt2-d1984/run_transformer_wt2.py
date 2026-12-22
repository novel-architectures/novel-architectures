"""Kaggle kernel: Matrix 31 leg B1 — matched ~99M transformer baseline on WT2.

The missing control for the whole scale question. 97 (85 at d=1536,
98,595,626 params, 12,000 steps) scored val ppl 3.51 against the 1.810
bar — but 1.810 is a 2M-param number (88 at d=192) and no matched
~99M transformer baseline exists. This kernel runs the transformer at
the same parameter count so 3.51 can be judged fairly.

Transformer d=1984 = 99,101,953 params (verified by construction in
the venv), 100.5% of 85's 98,595,626 — inside the +/-1%
matched-params discipline (d=1920: 92,956,033, -5.7%; d=2000:
100,669,153, +2.1%; d=2048: 105,444,481, +6.9%). Same recipe as
94/97: 3000 steps, seed 0, AdamW lr 2e-3, WT2, Kaggle T4 TF32 off.
No ablation leg (a transformer has no stack to ablate).

Decision rule, stated BEFORE running: transformer-99M val < 3.51 =
85 loses at matched scale, scale-up dead as a win; val > 3.51 = 85
still wins at matched scale, candidate 96 re-opens.

Pattern from kernel-comp85-wt2-d1536: TF32 off, assert cuda, copy
dataset root to /kaggle/working/lab, smoke then headline, print DONE
JSONs. Dataset charlesblob/arch-lab — push with --no-dataset so no
new version is created (the candidate-91 failure mode cannot occur).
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

# WT2 data must be in the bundle.
for f in ("train.txt", "valid.txt", "test.txt"):
    p = os.path.join(LAB, "data", "wikitext2-raw-v1", f)
    assert os.path.exists(p), f"missing WT2 file in bundle: {p}"
print("WT2 files present", flush=True)

from train_gpu import run_gpu  # noqa: E402

print("=== transformer GPU smoke: 30 steps, d=1984, WT2 ===", flush=True)
torch.cuda.reset_peak_memory_stats()
r = run_gpu("transformer", steps=30, d=1984, lm_data="wikitext2",
            device="cuda")
assert math.isfinite(r["final_train_loss"]), "transformer smoke diverged"
assert r["device"] == "cuda", f"transformer smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 1153, f"transformer vocab {r['lm_vocab']} != 1153"
assert r["params"] == 99101953, f"transformer params {r['params']} != 99101953"
peak_gb = torch.cuda.max_memory_allocated() / 1e9
s_per_step = r["seconds"] / 30
projected_3000 = s_per_step * 3000
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"],
                              "params": r["params"],
                              "peak_mem_gb": round(peak_gb, 2),
                              "s_per_step": round(s_per_step, 3),
                              "projected_3000_s": round(projected_3000, 1)}),
      flush=True)
assert peak_gb < 12.0, f"smoke peak mem {peak_gb:.2f}GB >= 12GB — stop, no silent downgrade"
assert projected_3000 < 36000, f"smoke projects 3000 steps at {projected_3000:.0f}s >= 10h — stop, no silent downgrade"

print("=== transformer headline: 3000 steps, d=1984, WT2 ===", flush=True)
r = run_gpu("transformer", steps=3000, d=1984, lm_data="wikitext2",
            device="cuda")
print("TRANSFORMER-WT2-D1984 DONE", json.dumps({
    "val_ppl": r["val_perplexity"],
    "test_ppl": r["test_perplexity"],
    "val_acc": r["heldout_accuracy"],
    "eval_loss": r["eval_loss"],
    "seconds": r["seconds"],
    "device": r["device"],
    "device_name": r["device_name"],
    "params": r["params"],
    "vs_comp85_97_val": r["val_perplexity"] / 3.510398933242692,
    "vs_comp85_97_test": r["test_perplexity"] / 3.6592209110565226,
    "vs_comp85_94_val": r["val_perplexity"] / 3.93285245011082,
    "vs_comp85_d128_val": r["val_perplexity"] / 2.264,
    "decision": ("85-WINS-AT-MATCHED-SCALE"
                 if r["val_perplexity"] > 3.510398933242692
                 else "85-LOSES-AT-MATCHED-SCALE"),
}), flush=True)
