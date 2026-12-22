"""Train + evaluate candidate 34 (Self-Referential Weight Matrix).

Usage:
  python3 train_srwm.py --task copy --steps 200        (smoke test)
  python3 train_srwm.py --task mqar --steps 2000       (headline)
  python3 train_srwm.py --task parity --steps 1000     (headline)
  python3 train_srwm.py --task mqar --beta0            (ablation twin:
      beta fixed at 0, W frozen — if this matches SRWM, the
      self-modification never switched on)

Same LR / optimizer / steps as the flat transformer runs in train.py,
so the comparison is clean. Two SRWM layers in Block form (+ MLP),
~107k params vs the flat transformer's ~102k.

Writes ai-architectures/results/torch-srwm-<task>[-beta0].json with
the same core fields as train.py plus SRWM diagnostics (mean beta,
mean/max ||dW||, loss stability) and the falsifier verdicts from
candidate 34's spec. On mqar it also runs the capacity sweep:
accuracy vs number of key-value pairs (4/8/16/32).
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
from srwm import SRWMLayer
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


def build_srwm(vocab, d=64, beta0=False):
    layers = [Block(d, SRWMLayer(d, freeze_beta=beta0)),
              Block(d, SRWMLayer(d, freeze_beta=beta0))]
    return SequenceModel(vocab, d, layers, "srwm_beta0" if beta0 else "srwm")


def srwm_layers(model):
    return [layer.mixer for layer in model.layers]


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3, beta0=False,
        capacity_sweep=True):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_srwm(vocab, d=d, beta0=beta0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    betas, dW_means, dW_maxs, w_norms = [], [], [], []
    for step in range(steps):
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
            betas.append(sum(l.last_mean_beta for l in srwm_layers(model)) / 2)
            dW_means.append(sum(l.last_mean_dW for l in srwm_layers(model)) / 2)
            dW_maxs.append(max(l.last_max_dW for l in srwm_layers(model)))
            w_norms.append(sum(l.W.detach().norm().item()
                               for l in srwm_layers(model)) / 2)
    # held-out evaluation, 10 fresh batches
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
        "model": "srwm_beta0" if beta0 else "srwm",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "beta0_ablation": beta0,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "seconds": round(time.time() - t0, 1),
        "mean_beta": float(sum(betas) / len(betas)) if betas else 0.0,
        "mean_dW_norm": float(sum(dW_means) / len(dW_means)) if dW_means else 0.0,
        "max_dW_norm": float(max(dW_maxs)) if dW_maxs else 0.0,
        "early_dW_norm": float(dW_means[0]) if dW_means else 0.0,
        "late_dW_norm": float(dW_means[-1]) if dW_means else 0.0,
        # Sampled every 50 steps: the trajectory is the stability
        # evidence — a single late/early ratio cannot tell learning
        # (writes growing as the model learns what to store) apart
        # from divergence (writes growing while the loss worsens).
        "dW_traj": [round(v, 3) for v in dW_means],
        "beta_traj": [round(v, 4) for v in betas],
        "W_norm_traj": [round(v, 2) for v in w_norms],
    }
    if task == "charlm":
        result["val_perplexity"] = float(math.exp(result["eval_loss"]))
    # Capacity sweep (mqar only): same trained model, more pairs.
    if task == "mqar" and capacity_sweep:
        sweep = {}
        with torch.no_grad():
            for n_pairs in (4, 8, 16, 32):
                saccs = []
                for i in range(5):
                    x, y, mask = get_batch(task, batch, seed=90000 + i,
                                           n_pairs=n_pairs, n_queries=n_pairs)
                    logits = model(x)
                    saccs.append(masked_acc(logits, y, mask))
                sweep[str(n_pairs)] = float(sum(saccs) / len(saccs))
        result["capacity_sweep_pairs"] = sweep
    # Falsifier verdicts from the candidate 34 spec. Stability kills
    # only on hard evidence: a diverged/non-finite loss, a beta that
    # collapsed to ~0 (self-modification never switched on), or dW
    # still growing at the end of the run while the loss is getting
    # worse. dW growth alone is a WARN flag, not a kill — writes are
    # SUPPOSED to grow as the model learns what to store; what
    # matters is whether the growth plateaus and the loss falls.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    beta_collapsed = (not beta0) and result["mean_beta"] < 0.01
    loss_rising = (len(losses) >= 100 and
                   sum(losses[-50:]) / 50 > sum(losses[-100:-50]) / 50)
    dW_growing_late = (len(dW_means) >= 4 and
                       dW_means[-1] > 1.5 * dW_means[-2] and
                       dW_means[-2] > 1.5 * dW_means[-3])
    if diverged:
        result["falsifier_stability"] = "KILL-DIVERGED"
    elif beta_collapsed:
        result["falsifier_stability"] = "KILL-BETA-COLLAPSED"
    elif dW_growing_late and loss_rising:
        result["falsifier_stability"] = "KILL-dW-GROWING-LOSS-RISING"
    elif dW_means and dW_means[-1] > 3.0 * max(dW_means[0], 1e-9):
        result["falsifier_stability"] = "WARN-dW-GREW"
    else:
        result["falsifier_stability"] = "OK"
    if task == "parity":
        result["falsifier_parity"] = (
            "BREAKTHROUGH" if result["heldout_accuracy"] >= 0.90 else
            "FAIL-self-modification-story-wrong-at-toy-scale"
            if result["heldout_accuracy"] < 0.60 else "PARTIAL")
    if task == "mqar":
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if result["heldout_accuracy"] * 100 >= base["trm_attn"] else
            "KILL" if result["heldout_accuracy"] * 100 < base["transformer"] else
            "BELOW-BAR")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "-beta0" if beta0 else ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-srwm-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="parity")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta0", action="store_true")
    ap.add_argument("--no-capacity-sweep", action="store_true")
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        seed=args.seed, beta0=args.beta0,
        capacity_sweep=not args.no_capacity_sweep)
