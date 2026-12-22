"""Kaggle kernel: Matrix 31 retune sweep, probe B — 85 at d=1536,
3000 steps, AdamW lr 5.8e-4 (width-scaled, muP-style: 2e-3 *
sqrt(128/1536)), batch 128, seed 0, WT2.

READY-TO-PUSH ONLY — do NOT push until Cosmortis declines it
(probe B was offered to him first; if he declines, we push it).
Probe B changes TWO things from candidate 94 (val ppl 3.933 at
3000 steps, AdamW lr 2e-3, batch 64): the learning rate, scaled
for width to 5.8e-4, and the batch, doubled to 128. Everything
else = 94 exactly — same model, same steps, same seed, same data.
Bars: val ppl < 3.93 (94) AND stack-ablated val ppl >= 2x AND
final train loss < 1.33 (94's 1.332). (Tesla T4, TF32 off.)

Step math (measured, not projected): 94 ran 7378s / 3000 steps =
2.459 s/step at batch 64, so 3000 steps ≈ 7400s ≈ 2.05h at batch
64; batch 128 costs more per step but the same order — well
inside the 12h kernel cap. Estimated peak mem ~4-5GB of 16GB
(same model as 94). The smoke below uses the shared total-time
guard (kernel_time_guard.py, 20-min margin, limit 42,000s) on
the 3000-step projection before the headline runs; if it fails
the kernel stops — no silent downgrade.

NOTE on the hosted dataset (checked Nov 21 before pushing probe
A): the Kaggle-hosted charlesblob/arch-lab predates the trainer's
result_name / eval_every kwargs, so this kernel does NOT pass them
(they would raise TypeError). The headline result is written by
the trainer under its default name
(torch-comp85-charlm-d1536-s3000-wt2.json) and this script copies
it to the probe-specific name
(torch-comp85-charlm-d1536-s3000-lr58e4-b128-wt2.json) so it
cannot be confused with 94's file. Per-eval logging is the
trainer's step loss print every 250 steps plus the final eval +
ablation below (no 1000-step intermediate evals in this dataset
version).

Pattern from kernel-comp85-wt2-d1536 (94) / -long (97): TF32 off,
assert cuda, copy dataset root to /kaggle/working/lab, smoke then
headline, print DONE JSONs. Dataset charlesblob/arch-lab — push
with --no-dataset so no new version is created.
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
from kernel_time_guard import assert_kernel_time  # noqa: E402

LR = 5.8e-4
BATCH = 128
STEPS = 3000
RESULT_NAME = "torch-comp85-charlm-d1536-s3000-lr58e4-b128-wt2.json"

print("=== comp85 probe B GPU smoke: 30 steps, d=1536, lr 5.8e-4, "
      "batch 128, WT2 ===", flush=True)
torch.cuda.reset_peak_memory_stats()
r = run_charlm85(steps=30, d=1536, seed=0, lr=LR, batch=BATCH,
                 lm_data="wikitext2", device="cuda")
assert math.isfinite(r["final_train_loss"]), "comp85 probe B smoke diverged"
assert r["device"] == "cuda", f"comp85 smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 1153, f"comp85 vocab {r['lm_vocab']} != 1153"
assert r["params"] == 98595626, f"comp85 params {r['params']} != 98595626"
assert r["lr"] == LR, f"smoke lr {r['lr']} != {LR}"
assert r["batch"] == BATCH, f"smoke batch {r['batch']} != {BATCH}"
peak_gb = torch.cuda.max_memory_allocated() / 1e9
s_per_step = r["seconds"] / 30
guard = assert_kernel_time(s_per_step, steps=STEPS, smoke_s=r["seconds"])
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"],
                              "params": r["params"],
                              "lr": r["lr"],
                              "batch": r["batch"],
                              "peak_mem_gb": round(peak_gb, 2),
                              "s_per_step": round(s_per_step, 3),
                              "projected_3000_s": round(s_per_step * STEPS, 1),
                              "guard_total_s": round(guard["total_s"], 1),
                              "guard_limit_s": guard["limit_s"],
                              "guard_margin_left_s": round(guard["margin_left_s"], 1)}),
      flush=True)
assert peak_gb < 12.0, f"smoke peak mem {peak_gb:.2f}GB >= 12GB — stop, do not burn the headline"

print("=== comp85 probe B headline: 3000 steps, d=1536, lr 5.8e-4, "
      "batch 128, WT2 ===", flush=True)
r = run_charlm85(steps=STEPS, d=1536, seed=0, lr=LR, batch=BATCH,
                 lm_data="wikitext2", device="cuda")
print("COMP85-WT2-D1536-LR58E4-B128 DONE", json.dumps({
    "lr": r["lr"],
    "batch": r["batch"],
    "val_ppl": r["val_perplexity"],
    "test_ppl": r["test_perplexity"],
    "val_acc": r["heldout_accuracy"],
    "eval_loss": r["eval_loss"],
    "final_train_loss": r["final_train_loss"],
    "seconds": r["seconds"],
    "device": r["device"],
    "device_name": r["device_name"],
    "params": r["params"],
    "params_active": r["params_active"],
    "ablation_stack_val_ppl": r["ablation_stack_val_perplexity"],
    "ablation_ratio": r["ablation_stack_val_perplexity"] / r["val_perplexity"],
    "stack_diag_val": r["stack_diag_val"],
    "vs_94_val": r["val_perplexity"] / 3.933,
    "vs_94_train_loss": r["final_train_loss"] / 1.3319,
    "vs_88_val": r["val_perplexity"] / 1.810,
    "vs_88_test": r["test_perplexity"] / 1.864,
    "vs_transformer_val": r["val_perplexity"] / 8.847332364757532,
    "vs_transformer_test": r["test_perplexity"] / 8.946443633909327,
    "vs_trm_ttt_val": r["val_perplexity"] / 2.8615269296814287,
    "vs_trm_ttt_test": r["test_perplexity"] / 2.9348799392010743,
    "vs_comp85_d128_val": r["val_perplexity"] / 2.264,
    "vs_comp85_d128_test": r["test_perplexity"] / 2.337,
}), flush=True)

# The hosted trainer writes the default name (same as 94's file);
# copy it to the probe-specific name so the watcher cannot confuse
# it with 94's result.
default_path = os.path.join(LAB, "results",
                            "torch-comp85-charlm-d1536-s3000-wt2.json")
probe_path = os.path.join(LAB, "results", RESULT_NAME)
assert os.path.exists(default_path), f"trainer result missing: {default_path}"
shutil.copyfile(default_path, probe_path)
print("PROBE B RESULT FILE", probe_path, flush=True)
