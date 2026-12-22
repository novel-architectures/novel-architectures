"""Kaggle kernel: candidate 100 WikiText-2 charlm PROBE (Kaggle GPU track)
— 85 UNCHANGED at d=1536, 3000 steps, Muon recipe.

Comp85 (81 + TTT hybrid) as a character LM on WikiText-2, d=1536,
3000 steps, seed 0, Muon on matrix params + AdamW elsewhere, Muon
lr 0.02 on BOTH Muon groups (trunk + mechanism) and AdamW group lr
2e-3, batch 128 — the standard Muon recipe. CORRECTION Nov 21
~13:15 EST: the spec's µP-scaled Muon lr (5.8e-4) was wrong — the
d=128 optimiser check proved it freezes the trunk (30-step val ppl
453.0 vs AdamW 12.57); Muon's lr is already width-independent by
construction, so it takes the standard 0.02, and the mechanism group
needs 0.02 too (2e-3 fails at val 52.2). With both groups at 0.02 the
check passes (val 13.91 vs AdamW 12.57, +18.1%, within the 20% bar).
The probe now tests standard Muon, NOT µP-scaled Muon.

PROBE, not the long run: 3000 steps, same steps as 94, so the bar is
94's number. Bars: val ppl < 3.93 (94) AND stack-ablated val ppl >=
2x intact AND final train loss < 1.33 (94's). The 12,000-step long
run does NOT launch from here — it waits for the probe results to
pick the winning setting (Thomas, hyper-drive redirect Nov 21).
(Tesla T4, TF32 off.)

Step math (estimate from 94/97, batch 64): 94 ran 2.459 s/step, 97
~3.47 s/step. Batch 128 roughly doubles per-step compute, so expect
~5-7 s/step; 3000 steps ≈ 4-6h — inside the 12h kernel cap with
wide margin. The smoke below asserts peak mem < 12GB, Muon step
time within 15% of AdamW's at the same batch/d, and the 20-min-margin
time guard (total <= 42,000s) for the 3000-step headline before the
headline runs; if any fails the kernel stops — no silent downgrade.

Adaptation (train_comp85_charlm.py): the exact 85 model
(Comp85Model = Comp68Model + TTTFastWeightLayer chunk=16 in the
recall column, vocab 64 -> 1153) as a sequence model — recall +
stack columns in parallel, summed normalized states through the
model's own vocab head; counter/parity + rcopy_head unused; plain
LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine
1.0 -> 0.1, eval tau 0.1. GPU numbers are NOT drop-in comparable
to CPU for close calls; report ppl plainly with device + TF32-off.

Pattern from kernel-comp85-wt2-d1536-long: TF32 off, assert cuda,
copy dataset root to /kaggle/working/lab, smoke then headline, print
DONE JSONs. Dataset charlesblob/arch-lab — push with a FRESH dataset
version (the Muon trainer edits ride in it).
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

# --- Smoke A: AdamW reference timing (same d, same batch) ---
print("=== comp100 GPU smoke A: AdamW 30 steps, d=1536, batch 128 ===",
      flush=True)
torch.cuda.reset_peak_memory_stats()
ra = run_charlm85(steps=30, d=1536, lm_data="wikitext2", device="cuda",
                  batch=128)
assert math.isfinite(ra["final_train_loss"]), "AdamW smoke diverged"
assert ra["device"] == "cuda", f"AdamW smoke not on cuda: {ra['device']}"
assert ra["params"] == 98595626, f"params {ra['params']} != 98595626"
s_adamw = ra["seconds"] / 30
print("SMOKE A OK", json.dumps({"loss": ra["final_train_loss"],
                                "val_ppl": ra["val_perplexity"],
                                "s_per_step": round(s_adamw, 3),
                                "seconds": ra["seconds"]}), flush=True)

# --- Smoke B: Muon (the recipe under test) ---
print("=== comp100 GPU smoke B: Muon 30 steps, d=1536, batch 128 ===",
      flush=True)
torch.cuda.reset_peak_memory_stats()
r = run_charlm85(steps=30, d=1536, lm_data="wikitext2", device="cuda",
                 batch=128, optim="muon", muon_lr=0.02, muon_mech_lr=0.02,
                 base_lr=2e-3,
                 model_name="comp100")
assert math.isfinite(r["final_train_loss"]), "Muon smoke diverged"
assert r["device"] == "cuda", f"Muon smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 1153, f"Muon vocab {r['lm_vocab']} != 1153"
assert r["params"] == 98595626, f"params {r['params']} != 98595626"
assert r["optim"] == "muon", f"optim {r['optim']} != muon"
assert r["muon_lr"] == 0.02 and r["muon_mech_lr"] == 0.02 \
    and r["base_lr"] == 2e-3, \
    f"Muon lrs {r['muon_lr']}/{r['muon_mech_lr']}/{r['base_lr']} != 0.02/0.02/2e-3"
assert r["stack_diag_val"]["layer0_push_rate"] > 0, \
    "layer-0 never pushes in Muon smoke"
peak_gb = torch.cuda.max_memory_allocated() / 1e9
s_muon = r["seconds"] / 30
print("SMOKE B OK", json.dumps({"loss": r["final_train_loss"],
                                "val_ppl": r["val_perplexity"],
                                "device": r["device"],
                                "params": r["params"],
                                "peak_mem_gb": round(peak_gb, 2),
                                "s_per_step": round(s_muon, 3),
                                "s_per_step_adamw": round(s_adamw, 3),
                                "muon_overhead_vs_adamw":
                                    round(s_muon / s_adamw, 3),
                                "layer0_push_rate":
                                    r["stack_diag_val"]["layer0_push_rate"],
                                }), flush=True)
assert peak_gb < 12.0, \
    f"smoke peak mem {peak_gb:.2f}GB >= 12GB — stop, do not burn headline"
assert s_muon <= 1.15 * s_adamw, \
    f"Muon step {s_muon:.3f}s > 15% over AdamW {s_adamw:.3f}s — stop"
guard = assert_kernel_time(s_muon, steps=3000, setup_s=23,
                           smoke_s=ra["seconds"] + r["seconds"])
print("GUARD OK", json.dumps({k: round(v, 1) if isinstance(v, float) else v
                              for k, v in guard.items()}), flush=True)

print("=== comp100 headline: 3000 steps, d=1536, WT2, Muon ===", flush=True)
r = run_charlm85(steps=3000, d=1536, lm_data="wikitext2", device="cuda",
                 batch=128, optim="muon", muon_lr=0.02, muon_mech_lr=0.02,
                 base_lr=2e-3, model_name="comp100",
                 result_name="torch-comp100-charlm-d1536-wt2-muon.json",
                 eval_every=1000)
abl = r["ablation_stack_val_perplexity"] / r["val_perplexity"]
print("COMP100-WT2-D1536-MUON-PROBE DONE", json.dumps({
    "steps": 3000,
    "optim": r["optim"],
    "muon_lr": r["muon_lr"],
    "muon_mech_lr": r["muon_mech_lr"],
    "base_lr": r["base_lr"],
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
    "ablation_ratio": round(abl, 3),
    "stack_diag_val": r["stack_diag_val"],
    "eval_history": r["eval_history"],
    "val_ppl_by_step": r["val_ppl_by_step"],
    "muon_trunk_params": r["muon_trunk_params"],
    "muon_mech_params": r["muon_mech_params"],
    "adamw_params": r["adamw_params"],
    "vs_94_val": r["val_perplexity"] / 3.933,
    "vs_94_test": r["test_perplexity"] / 4.079,
    "vs_94_train_loss": r["final_train_loss"] / 1.33,
    "vs_97_val": r["val_perplexity"] / 3.51,
    "vs_88_val": r["val_perplexity"] / 1.810,
    "bar_val_lt_3p93": r["val_perplexity"] < 3.93,
    "bar_ablation_gte_2x": abl >= 2.0,
    "bar_train_loss_lt_1p33": r["final_train_loss"] < 1.33,
}), flush=True)
