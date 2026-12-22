"""Kaggle kernel: candidate 86 WikiText-2 charlm probe (Kaggle GPU track).

Comp86 (81 shrunk to the transformer's param count) as a character
LM on WikiText-2, d=110 (692,953 params, 99.98% of the transformer's
693,121 — the matrix spec's d=112 estimate would land 712,361,
+2.8%, outside the +/-1% bar), 1500 steps, seed 0, AdamW lr 2e-3 —
the exact budget of the known bars:
  transformer val ppl 8.847 / test 8.946
  trm_ttt     val ppl 2.862 / test 2.935
  comp81      val ppl 4.690 / test 4.886 (at 876,841 params, d=128)
Bars: val ppl < 8.847 AND stack-ablated val ppl >= 2x intact.
(Tesla T4, TF32 off, results/torch-transformer-charlm-d128-wt2.json
and torch-trm_ttt-charlm-d128-wt2.json, Nov 17.)

Adaptation (train_comp86_charlm.py): the exact 81 model
(Comp68Model, k=6, key/val 16, max_depth 32, push_dim 16, vocab
64 -> 1153, d shrunk 128 -> 110) as a sequence model — recall +
stack columns in parallel, summed normalized states through the
model's own vocab head; counter/parity + rcopy_head unused; plain
LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine
1.0 -> 0.1, eval tau 0.1. GPU numbers are NOT drop-in comparable
to CPU for close calls; report ppl plainly with device + TF32-off.

Pattern from matrix-18 run_58b.py / kernel-wt2-d128: TF32 off,
assert cuda, copy dataset root to /kaggle/working/lab, smoke then
headline, print DONE JSONs. Dataset charlesblob/arch-lab, re-synced
before push by push-kernel.sh.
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

hits = glob.glob("/kaggle/input/**/prototypes/torch_lab/train_comp86_charlm.py",
                 recursive=True)
assert hits, "dataset not mounted (train_comp86_charlm.py not found)"
assert len(hits) == 1, f"ambiguous train_comp86_charlm.py hits: {hits}"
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

from train_comp86_charlm import run_charlm86  # noqa: E402

print("=== comp86 GPU smoke: 30 steps, d=110, WT2 ===", flush=True)
r = run_charlm86(steps=30, d=110, lm_data="wikitext2", device="cuda")
assert math.isfinite(r["final_train_loss"]), "comp86 smoke diverged"
assert r["device"] == "cuda", f"comp86 smoke not on cuda: {r['device']}"
assert r["lm_vocab"] == 1153, f"comp86 vocab {r['lm_vocab']} != 1153"
print("SMOKE OK", json.dumps({"loss": r["final_train_loss"],
                              "val_ppl": r["val_perplexity"],
                              "device": r["device"]}), flush=True)

print("=== comp86 headline: 1500 steps, d=110, WT2 ===", flush=True)
r = run_charlm86(steps=1500, d=110, lm_data="wikitext2", device="cuda")
print("COMP86-WT2-D110 DONE", json.dumps({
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
    "vs_transformer_val": r["val_perplexity"] / 8.847332364757532,
    "vs_transformer_test": r["test_perplexity"] / 8.946443633909327,
    "vs_trm_ttt_val": r["val_perplexity"] / 2.8615269296814287,
    "vs_trm_ttt_test": r["test_perplexity"] / 2.9348799392010743,
    "vs_comp81_val": r["val_perplexity"] / 4.690,
    "vs_comp81_test": r["test_perplexity"] / 4.886,
}), flush=True)
