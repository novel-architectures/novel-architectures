"""Train + evaluate candidate 35 (Sorted-Key Memory).

Usage:
  python3 train_skm.py --task copy --steps 200          (smoke test)
  python3 train_skm.py --task mqar --steps 2000         (headline)
  python3 train_skm.py --task parity --steps 1000        (headline)
  python3 train_skm.py --task mqar --flat               (ablation twin:
      flat softmax over the buffer, same slots, no ordering — if this
      matches SKM, the sorting added nothing)
  python3 train_skm.py --task mqar --evict oldest       (eviction variant)

Same LR / optimizer / steps as the flat transformer runs in train.py,
so the comparison is clean. Two SKM layers in Block form (+ MLP),
~106k params vs the flat transformer's ~102k. Tau (search softness)
anneals 1.0 -> 0.1 over training; eval uses tau=0.1.

Writes ai-architectures/results/torch-skm-<task>[-flat][-evict-oldest]
[-sN].json with the same core fields as train.py plus SKM diagnostics
(key spread, buffer fill, MQAR pair sweep) and the falsifier verdicts
from candidate 35's spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from models import Block, SequenceModel
from skm import SKMLayer
from tasks import VOCAB, CharLM, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "parity": 1000, "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md)
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_skm(vocab, d=64, n_slots=64, evict="farthest", flat=False):
    layers = [Block(d, SKMLayer(d, n_slots=n_slots, evict=evict, flat=flat)),
              Block(d, SKMLayer(d, n_slots=n_slots, evict=evict, flat=flat))]
    tag = "skm_flat" if flat else "skm"
    return SequenceModel(vocab, d, layers, tag)


def skm_layers(model):
    return [layer.mixer for layer in model.layers]


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3, n_slots=64,
        evict="farthest", flat=False, pair_sweep=True):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_skm(vocab, d=d, n_slots=n_slots, evict=evict, flat=flat)
    layers = skm_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    key_stds = []
    for step in range(steps):
        # Tau anneal 1.0 -> 0.1 (cosine): soft search early, sharp late.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in layers:
            l.set_tau(tau)
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            key_stds.append(sum(l.last_key_std for l in layers) / len(layers))
    # Held-out evaluation, 10 fresh batches, tau pinned sharp.
    for l in layers:
        l.set_tau(0.1)
    model.eval()
    accs, eval_losses = [], []
    with torch.no_grad():
        for i in range(10):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    result = {
        "model": "skm_flat" if flat else "skm",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "n_slots": n_slots,
        "evict": evict,
        "flat_ablation": flat,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "seconds": round(time.time() - t0, 1),
        "key_std": float(sum(key_stds) / len(key_stds)) if key_stds else 0.0,
        "early_key_std": float(key_stds[0]) if key_stds else 0.0,
        "late_key_std": float(key_stds[-1]) if key_stds else 0.0,
        "key_std_traj": [round(v, 3) for v in key_stds],
        "mean_buffer_fill": float(sum(l.last_mean_buffer for l in layers) / len(layers)),
    }
    if task == "charlm":
        result["val_perplexity"] = float(math.exp(result["eval_loss"]))
    # MQAR pair-count sweep (mandatory per spec): the claim is SKM
    # degrades slower than the baselines as pairs grow, because slots
    # do not crosstalk. Report the pair count where it breaks.
    if task == "mqar" and pair_sweep:
        sweep = {}
        with torch.no_grad():
            for n_pairs in (4, 8, 16, 32, 64):
                saccs = []
                for i in range(5):
                    x, y, mask = get_batch(task, batch, seed=90000 + i,
                                           n_pairs=n_pairs, n_queries=n_pairs)
                    logits = model(x)
                    saccs.append(masked_acc(logits, y, mask))
                sweep[str(n_pairs)] = float(sum(saccs) / len(saccs))
        result["pair_sweep"] = sweep
    # Falsifier verdicts from the candidate 35 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    keys_collapsed = result["late_key_std"] < 0.05
    if diverged:
        result["falsifier_stability"] = "KILL-DIVERGED"
    elif keys_collapsed:
        result["falsifier_stability"] = "KILL-KEYS-COLLAPSED"
    else:
        result["falsifier_stability"] = "OK"
    if task == "mqar":
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if result["heldout_accuracy"] * 100 >= base["trm_attn"] else
            "KILL" if result["heldout_accuracy"] * 100 < base["transformer"] else
            "BELOW-BAR")
        if flat:
            # Judge against the non-flat SKM MQAR number once both exist:
            # flat matching SKM means the sorting added nothing (kill).
            result["falsifier_ablation"] = "COMPARE-WITH-SKM-MQAR"
    if task == "parity":
        result["falsifier_parity"] = (
            "BREAKTHROUGH" if result["heldout_accuracy"] >= 0.90 else
            "EXPECTED-CHANCE" if result["heldout_accuracy"] < 0.60 else "PARTIAL")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if flat:
        suffix += "-flat"
    if evict != "farthest":
        suffix += f"-evict-{evict}"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-skm-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="copy")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-slots", type=int, default=64)
    ap.add_argument("--evict", default="farthest")
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pair-sweep", action="store_true")
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        n_slots=args.n_slots, evict=args.evict, flat=args.flat,
        seed=args.seed, pair_sweep=not args.no_pair_sweep)
