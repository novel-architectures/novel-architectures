"""Kaggle kernel: WikiText-2 d=128 LM probe (Kaggle GPU track, job 1).

Phase-14 filler, still open: trm_ttt vs transformer on WikiText-2 valid
perplexity at 1500 steps, d=128, seed 0, AdamW lr 2e-3. Falsifier (brief):
LM crown holds at width iff ppl ratio trm_ttt/transformer <= 0.39 (the
Tiny Shakespeare d=64 ratio; on WT2 d=64 it was 0.394, a weakened hold).
NOTE: the probe spec (survey/wikitext2-probe.md) sets the d=128 bar
stricter, <= 0.36 (TS d=128 ratio 2.77/7.77 = 0.357) — the section
reports the verdict against BOTH bars.

Runs on Kaggle GPU (Tesla T4) with TF32 OFF. Union vocab 1,153 chars
(valid has 105 chars not in train — stock CharLM KeyErrors without it);
train.py --lm-data wikitext2 path, via device-aware train_gpu.py.
30-step GPU smoke per model first, then the 1500-step headline.
GPU numbers are NOT drop-in comparable to the CPU table — a close call
(within ~5 pts of a bar) gets decided on CPU.

The dataset (charlesblob/arch-lab) is copied to /kaggle/working so the
trainer's ROOT-relative results path is writable; each run prints its
full result JSON, also written to /kaggle/working/lab/results/.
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

# WT2 data must be in the bundle (dataset v4).
for f in ("train.txt", "valid.txt", "test.txt"):
    p = os.path.join(LAB, "data", "wikitext2-raw-v1", f)
    assert os.path.exists(p), f"missing WT2 file in bundle: {p}"
print("WT2 files present", flush=True)

from train_gpu import run_gpu  # noqa: E402

MODELS = ("transformer", "trm_ttt")
results = {}
for m in MODELS:
    print(f"=== {m} GPU smoke: 30 steps, d=128, WT2 ===", flush=True)
    r = run_gpu(m, steps=30, d=128, lm_data="wikitext2", device="cuda")
    assert math.isfinite(r["final_train_loss"]), f"{m} smoke diverged"
    assert r["device"] == "cuda", f"{m} smoke not on cuda: {r['device']}"
    assert r["lm_vocab"] == 1153, f"{m} vocab {r['lm_vocab']} != 1153"
    print("SMOKE OK", json.dumps({"model": m, "loss": r["final_train_loss"],
                                  "val_ppl": r["val_perplexity"],
                                  "device": r["device"]}), flush=True)
    print(f"=== {m} headline: 1500 steps, d=128, WT2 ===", flush=True)
    r = run_gpu(m, steps=1500, d=128, lm_data="wikitext2", device="cuda")
    results[m] = r
    print(f"{m.upper()} DONE", json.dumps({
        "val_ppl": r["val_perplexity"], "test_ppl": r["test_perplexity"],
        "val_acc": r["heldout_accuracy"], "eval_loss": r["eval_loss"],
        "seconds": r["seconds"], "device": r["device"],
        "params": r["params"]}), flush=True)

ratio = results["trm_ttt"]["val_perplexity"] / results["transformer"]["val_perplexity"]
print("WT2-D128 DONE", json.dumps({
    "transformer_val_ppl": results["transformer"]["val_perplexity"],
    "transformer_test_ppl": results["transformer"]["test_perplexity"],
    "trm_ttt_val_ppl": results["trm_ttt"]["val_perplexity"],
    "trm_ttt_test_ppl": results["trm_ttt"]["test_perplexity"],
    "ratio_val": ratio,
    "ratio_test": (results["trm_ttt"]["test_perplexity"]
                   / results["transformer"]["test_perplexity"]),
    "bar_brief_0.39": "HOLD" if ratio <= 0.39 else "MISS",
    "bar_spec_0.36": "HOLD" if ratio <= 0.36 else "MISS",
}), flush=True)
