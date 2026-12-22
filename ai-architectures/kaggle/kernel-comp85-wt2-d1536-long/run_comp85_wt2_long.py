"""Kaggle kernel: candidate 97 WikiText-2 charlm probe, LONG run (Kaggle GPU track) — 85 at d=1536, 12,000 steps.

Comp85 (81 + TTT hybrid) as a character LM on WikiText-2, d=1536,
12,000 steps, seed 0, AdamW lr 2e-3 — the follow-up to 94, which
failed its bar at 3000 steps (val ppl 3.933 vs 88's 1.810) with the
ablation intact (5.53x), i.e. undertrained, not broken. Thomas:
"do a longer run then". Same model, same recipe, only steps 4x —
one variable changed, so this run settles whether the 99M model
scales given enough training. Bars: val ppl < 1.810 (88's d=192
number) AND stack-ablated val ppl >= 2x intact.
(Tesla T4, TF32 off.)

Step math (measured, not projected): 94 ran 7378s / 3000 steps =
2.459 s/step. 12,000 steps ≈ 29,500s ≈ 8.2h — inside the 12h
kernel cap (3.8h margin; even at 3.0 s/step it is 10.0h). Estimated
peak mem ~4-5GB of 16GB (same model as 94). The smoke below
asserts peak mem < 12GB and projected 12,000-step time < 11h
before the headline runs; if either fails the kernel stops — no
silent downgrade, no fallback (d=1024 would answer a different
question).

Adaptation (train_comp85_charlm.py): the exact 85 model
(Comp85Model = Comp68Model + TTTFastWeightLayer chunk=16 in the
recall column, vocab 64 -> 1153) as a sequence model — recall +
stack columns in parallel, summed normalized states through the
model's own vocab head; counter/parity + rcopy_head unused; plain
LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine
1.0 -> 0.1, eval tau 0.1. GPU numbers are NOT drop-in comparable
to CPU for close calls; report ppl plainly with device + TF32-off.
NOTE: the charlm trainer has no checkpoint/resume support — 94 ran
the same way for 2h and completed. A mid-run kernel death loses
this run; the watcher re-pushes on failure.

Pattern from kernel-comp85-wt2-d192 / kernel-comp85-wt2-d1536:
TF32 off, assert cuda, copy dataset root to /kaggle/working/lab,
smoke then headline, print DONE JSONs. Dataset charlesblob/arch-lab,
already at the Matrix 29 version (prototypes unchanged) — push with
--no-dataset so no new version is created (the candidate-91 failure
mode cannot occur).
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
projected_12000 = s_per_step * 12000
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"],
                              "params": r["params"],
                              "peak_mem_gb": round(peak_gb, 2),
                              "s_per_step": round(s_per_step, 3),
                              "projected_12000_s": round(projected_12000, 1)}),
      flush=True)
assert peak_gb < 12.0, f"smoke peak mem {peak_gb:.2f}GB >= 12GB — stop, do not burn the headline"
assert projected_12000 < 39600, f"smoke projects 12000 steps at {projected_12000:.0f}s >= 11h — stop, do not burn the headline"

print("=== comp85 headline: 12000 steps, d=1536, WT2 ===", flush=True)
r = run_charlm85(steps=12000, d=1536, lm_data="wikitext2", device="cuda")
print("COMP85-WT2-D1536-LONG DONE", json.dumps({
    "steps": 12000,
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
    "vs_94_val": r["val_perplexity"] / 3.933,
    "vs_94_test": r["test_perplexity"] / 4.079,
    "vs_88_val": r["val_perplexity"] / 1.810,
    "vs_88_test": r["test_perplexity"] / 1.864,
    "vs_transformer_val": r["val_perplexity"] / 8.847332364757532,
    "vs_transformer_test": r["test_perplexity"] / 8.946443633909327,
    "vs_trm_ttt_val": r["val_perplexity"] / 2.8615269296814287,
    "vs_trm_ttt_test": r["test_perplexity"] / 2.9348799392010743,
    "vs_comp85_d128_val": r["val_perplexity"] / 2.264,
    "vs_comp85_d128_test": r["test_perplexity"] / 2.337,
}), flush=True)
