"""Kaggle kernel: candidate 94 WikiText-2 charlm probe (Kaggle GPU track) — 85 scaled to d=1536, the max.

Comp85 (81 + TTT hybrid) as a character LM on WikiText-2, d=1536,
3000 steps, seed 0, AdamW lr 2e-3 — the Matrix 30 headline (Thomas:
"train the best model as large as possible"). Bars: val ppl < 1.810
(88's d=192 number) AND stack-ablated val ppl >= 2x intact.
(Tesla T4, TF32 off; 88: val ppl 1.81 / test 1.86 at d=192, 3000
steps, Nov 19.)

Sizing (worked out Nov 20, verified by construction in the venv):
params fit P(d) = 40d² + 2737d + 19754 on WT2 vocab (1153);
d=1536 = 98,595,626 params. Per-step cost is Python-loop dominated
(SCM loops T=128 in Python, TwoHop grows its store per timestep,
TTT loops chunks; key/val dims 16/32): T4 measured d=128 1.23
s/step, d=192 1.32 s/step — projected ~2-3 s/step here, 3000 steps
≈ 1.7-2.5h. Estimated peak mem ~4-5GB of 16GB. The smoke below
asserts peak mem < 12GB and projected 3000-step time < 4h before
the headline runs; if either fails the kernel stops and the
fallback is d=1024 (44.8M) in a second push — no silent downgrade.

Adaptation (train_comp85_charlm.py): the exact 85 model
(Comp85Model = Comp68Model + TTTFastWeightLayer chunk=16 in the
recall column, vocab 64 -> 1153) as a sequence model — recall +
stack columns in parallel, summed normalized states through the
model's own vocab head; counter/parity + rcopy_head unused; plain
LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine
1.0 -> 0.1, eval tau 0.1. GPU numbers are NOT drop-in comparable
to CPU for close calls; report ppl plainly with device + TF32-off.

Pattern from kernel-comp85-wt2-d192: TF32 off, assert cuda, copy
dataset root to /kaggle/working/lab, smoke then headline, print
DONE JSONs. Dataset charlesblob/arch-lab, already at the Matrix 29
version (prototypes unchanged) — push with --no-dataset so no new
version is created (the candidate-91 failure mode cannot occur).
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

# WT2 data must be in the bundle.
for f in ("train.txt", "valid.txt", "test.txt"):
    p = os.path.join(LAB, "data", "wikitext2-raw-v1", f)
    assert os.path.exists(p), f"missing WT2 file in bundle: {p}"
print("WT2 files present", flush=True)

from train_comp85_charlm import run_charlm85  # noqa: E402

print("=== comp85 GPU smoke: 30 steps, d=1536, WT2 ===", flush=True)
torch.cuda.reset_peak_memory_stats()
r = run_charlm85(steps=30, d=1536, lm_data="wikitext2", device="cuda")
assert math.isfinite(r["final_train_loss"]), "comp85 smoke diverged"
assert r["device"] == "cuda", f"comp85 smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 1153, f"comp85 vocab {r['lm_vocab']} != 1153"
assert r["params"] == 98595626, f"comp85 params {r['params']} != 98595626"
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
assert peak_gb < 12.0, f"smoke peak mem {peak_gb:.2f}GB >= 12GB — stop, fall back to d=1024"
assert projected_3000 < 14400, f"smoke projects 3000 steps at {projected_3000:.0f}s >= 4h — stop, fall back to d=1024"

print("=== comp85 headline: 3000 steps, d=1536, WT2 ===", flush=True)
r = run_charlm85(steps=3000, d=1536, lm_data="wikitext2", device="cuda")
print("COMP85-WT2-D1536 DONE", json.dumps({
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
    "stack_diag_val": r["stack_diag_val"],
    "vs_88_val": r["val_perplexity"] / 1.810,
    "vs_88_test": r["test_perplexity"] / 1.864,
    "vs_transformer_val": r["val_perplexity"] / 8.847332364757532,
    "vs_transformer_test": r["test_perplexity"] / 8.946443633909327,
    "vs_trm_ttt_val": r["val_perplexity"] / 2.8615269296814287,
    "vs_trm_ttt_test": r["test_perplexity"] / 2.9348799392010743,
    "vs_comp85_d128_val": r["val_perplexity"] / 2.264,
    "vs_comp85_d128_test": r["test_perplexity"] / 2.337,
}), flush=True)
