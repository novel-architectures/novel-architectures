"""Kaggle kernel: mixed-precision A/B rerun — comp85 leg only.

The first AMP kernel (arch-amp-fp16-wt2-d128) ERRORED: transformer +
TRM+TTT fp16 legs landed (same ppl, ~1.4-1.6x faster) but the comp85
fp16 leg crashed at smoke — scatter() dtype mismatch in load58.py:243
under autocast. Fixed with a dtype cast (load58.py, both scatter
sites; full-precision no-op). This kernel re-runs ONLY comp85:
fp32 paired baseline + fp16, same protocol (1500 steps, d=128, WT2,
seed 0). Transformer/TRM+TTT legs are NOT rerun — their numbers
are already filed.

Kaggle kernel: mixed-precision A/B on the WT2 d=128 charlm probes.

Job 2 of the pass-3 follow-ups (Thomas approved Nov 20, 2026):
is fp16/bf16 ever worth it, or full precision forever?

Design (re-baselined, paired):
  Models: transformer + trm_ttt (train_gpu.run_gpu) and comp85
      (train_comp85_charlm.run_charlm85).
  Config: 1500 steps, d=128, WT2, seed 0, batch 64, AdamW lr 2e-3,
      TF32 OFF (standing rule, unchanged). Same config as the
      recorded full-precision probes (transformer val 8.847 / test
      8.946; trm_ttt val 2.862 / test 2.935; comp85 val 2.264 / test
      2.337, all seed 0, Kaggle T4).
  Legs: full precision FIRST (paired baseline on this dataset
      version; also validates the untouched amp-off path), then
      fp16 (autocast training forward + GradScaler; eval stays full
      precision in both legs, so perplexity numbers are comparable).
  bf16: probed only. T4 is Turing — no native bf16 tensor cores —
      so torch.cuda.is_bf16_supported() is expected False and bf16
      is skipped with a note. That is a finding, not a failure.
  Smoke: 30 steps per model per leg first; headline runs only if
      the smoke is finite, on cuda, vocab 1153.

Guard: after every smoke, project remaining time at the slowest
s/step seen so far (elapsed + max_sps * remaining steps + 60s
write-out) against the 42,000s limit (12h cap minus Thomas's
20-min margin). Stop before burning a headline if it fails.

No trainer default changes: --amp defaults to None everywhere.
This kernel is an experiment only.
"""
import glob
import json
import math
import os
import shutil
import sys
import time

import torch

T_START = time.time()

# TF32 OFF (coordinator rule): exact matmuls, CPU-comparable math.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "-", "tf32_matmul",
      torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn",
      torch.backends.cudnn.allow_tf32,
      "bf16_supported", torch.cuda.is_bf16_supported(), flush=True)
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

from train_comp85_charlm import run_charlm85  # noqa: E402
from kernel_time_guard import KAGGLE_CAP_S, MARGIN_S  # noqa: E402

LIMIT_S = KAGGLE_CAP_S - MARGIN_S  # 42000

# Recorded full-precision baselines, same config, seed 0, Kaggle T4.
BASELINE = {  # only comp85 is re-run; transformer + trm_ttt fp16 legs already landed.
    "comp85": {"val": 2.264, "test": 2.337},
}

MODELS = ("comp85",)
LEGS = (None, "fp16")  # full precision first (paired baseline), then fp16
TOTAL_HEADLINES = len(MODELS) * len(LEGS)  # 2 x 1500 steps (comp85 only)

max_sps = 0.0
done_headlines = 0
results = {}


def guard_or_stop():
    """Project remaining time at the slowest s/step seen; stop if over."""
    remaining = (TOTAL_HEADLINES - done_headlines) * 1500
    projected = (time.time() - T_START) + max_sps * remaining + 60
    print(f"GUARD: elapsed {time.time() - T_START:.0f}s, max_sps "
          f"{max_sps:.3f}, remaining steps {remaining}, projected total "
          f"{projected:.0f}s vs limit {LIMIT_S}s", flush=True)
    assert projected <= LIMIT_S, (
        f"projected total {projected:.0f}s > limit {LIMIT_S}s — stop, "
        f"do not burn the next headline")


def run_one(model, amp):
    """30-step smoke (gated) + 1500-step headline for one model/leg."""
    global max_sps, done_headlines
    tag = f"{model}/amp={amp or 'none'}"
    def call(steps, amp):
        return run_charlm85(steps=steps, d=128, lm_data="wikitext2",
                            device="cuda", amp=amp)
    print(f"=== {tag} smoke: 30 steps ===", flush=True)
    r = call(30, amp)
    assert math.isfinite(r["final_train_loss"]), f"{tag} smoke diverged"
    assert r["device"] == "cuda", f"{tag} smoke not on cuda: {r['device']}"
    assert r["lm_vocab"] == 1153, f"{tag} vocab {r['lm_vocab']} != 1153"
    sps = r["seconds"] / 30
    max_sps = max(max_sps, sps)
    print("SMOKE OK", json.dumps({"model": model, "amp": amp or "none",
                                  "loss": r["final_train_loss"],
                                  "val_ppl": r["val_perplexity"],
                                  "s_per_step": round(sps, 3)}), flush=True)
    guard_or_stop()
    print(f"=== {tag} headline: 1500 steps ===", flush=True)
    r = call(1500, amp)
    done_headlines += 1
    results[(model, amp or "none")] = r
    print(f"{tag.upper()} DONE", json.dumps({
        "val_ppl": r["val_perplexity"], "test_ppl": r["test_perplexity"],
        "val_acc": r["heldout_accuracy"], "eval_loss": r["eval_loss"],
        "seconds": r["seconds"], "s_per_step": round(r["seconds"] / 1500, 3),
        "device": r["device"], "params": r["params"],
        "amp": r["amp"]}), flush=True)
    return r


for amp in LEGS:
    for model in MODELS:
        run_one(model, amp)

print("AMP-AB-COMP85 DONE", json.dumps({
    m: {
        "fp32_val": results[(m, "none")]["val_perplexity"],
        "fp32_test": results[(m, "none")]["test_perplexity"],
        "fp32_sps": round(results[(m, "none")]["seconds"] / 1500, 3),
        "fp16_val": results[(m, "fp16")]["val_perplexity"],
        "fp16_test": results[(m, "fp16")]["test_perplexity"],
        "fp16_sps": round(results[(m, "fp16")]["seconds"] / 1500, 3),
        "speedup": round(results[(m, "none")]["seconds"]
                         / results[(m, "fp16")]["seconds"], 2),
        "val_drift_pct": round(100 * (results[(m, "fp16")]["val_perplexity"]
                                      / results[(m, "none")]["val_perplexity"]
                                      - 1), 2),
        "recorded_fp32_val": BASELINE[m]["val"],
        "recorded_fp32_test": BASELINE[m]["test"],
    } for m in MODELS}), flush=True)
