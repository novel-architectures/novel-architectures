"""Train + evaluate candidate 36 (Stack + Counter Machine).

Usage:
  python3 train_scm.py --task parity --steps 200 --train-len 8 --eval-lens 8
      (smoke test)
  python3 train_scm.py --task parity --steps 1000        (headline:
      train len 16, eval len 16/32/64)
  python3 train_scm.py --task copy --steps 1500
  python3 train_scm.py --task rcopy --steps 1500         (reversed copy)
  python3 train_scm.py --task mqar --steps 2000          (secondary)
  python3 train_scm.py --task switch --steps 2000
  python3 train_scm.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py,
so the comparison is clean. Two SCM layers in Block form (+ MLP).
Tau (action temperature) anneals 1.0 -> 0.1 over training; eval uses
tau=0.1. Parity trains on length 16 only and is evaluated at 16/32/64
— the headline falsifier is length generalisation, not training-length
accuracy.

Ablations are eval-time on the SAME trained weights (the honest test
of whether the model uses the machinery): stack read -> zeros, and
counters frozen at 0. Both are reported in the parity result JSON.

Writes ai-architectures/results/torch-scm-<task>[-sN][-seedN].json
with the same core fields as train.py plus SCM diagnostics (action
entropy / push-pop rates / stack depth / counter trajectory) and the
falsifier verdicts from candidate 36's spec.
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
from scm import SCMLayer
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
# rcopy transformer baseline is measured by the chain script itself
# (flat transformer, same steps) and filled in afterwards.
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"trm_attn": None, "transformer": None},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_scm(vocab, d=64, max_depth=32, push_dim=16):
    layers = [Block(d, SCMLayer(d, max_depth=max_depth, push_dim=push_dim)),
              Block(d, SCMLayer(d, max_depth=max_depth, push_dim=push_dim))]
    return SequenceModel(vocab, d, layers, "scm")


def scm_layers(model):
    return [layer.mixer for layer in model.layers]


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation ('stack' or 'counters') on the same weights."""
    for l in layers:
        l.set_tau(0.1)
        if ablate == "stack":
            l.set_ablate(stack=True)
        elif ablate == "counters":
            l.set_ablate(counters=True)
        else:
            l.set_ablate()
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    for l in layers:
        l.set_ablate()
    return float(sum(accs) / len(accs))


def _eval_generic(model, layers, task, batch, lm, n_batches=10):
    for l in layers:
        l.set_tau(0.1)
        l.set_ablate()
    model.eval()
    accs, eval_losses = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)))


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        max_depth=32, push_dim=16, train_len=16, eval_lens=(16, 32, 64),
        aux_counter=0.0):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_scm(vocab, d=d, max_depth=max_depth, push_dim=push_dim)
    layers = scm_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    aux_losses = []
    ent_traj, push_traj, depth_traj = [], [], []
    for step in range(steps):
        # Tau anneal 1.0 -> 0.1 (cosine): soft actions early, sharp late.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in layers:
            l.set_tau(tau)
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if task == "parity" and aux_counter > 0.0:
            # Spec-sanctioned fallback (prototype plan step 2): teach
            # layer-0's counter to track the running count of 1s.
            # Target at step t = #1s in x[:, :t+1]. This weakens the
            # clean "task loss only" claim — reported in the JSON.
            target = (x == 1).float().cumsum(dim=1)
            aux = F.mse_loss(layers[0].last_c1, target)
            loss = loss + aux_counter * aux
            aux_losses.append(float(aux.detach()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            ent_traj.append(sum(l.last_action_entropy for l in layers) / len(layers))
            push_traj.append(sum(l.last_push_rate for l in layers) / len(layers))
            depth_traj.append(sum(l.last_mean_depth for l in layers) / len(layers))
    result = {
        "model": "scm",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "max_depth": max_depth,
        "push_dim": push_dim,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "aux_counter_weight": aux_counter,
        "final_aux_loss": (float(sum(aux_losses[-50:]) / len(aux_losses[-50:]))
                           if aux_losses else None),
        "seconds": round(time.time() - t0, 1),
        "action_entropy": float(sum(ent_traj) / len(ent_traj)) if ent_traj else 0.0,
        "early_action_entropy": float(ent_traj[0]) if ent_traj else 0.0,
        "late_action_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "action_entropy_traj": [round(v, 3) for v in ent_traj],
        "mean_push_rate": float(sum(push_traj) / len(push_traj)) if push_traj else 0.0,
        "late_push_rate": float(push_traj[-1]) if push_traj else 0.0,
        "mean_stack_depth": float(sum(depth_traj) / len(depth_traj)) if depth_traj else 0.0,
        "late_stack_depth": float(depth_traj[-1]) if depth_traj else 0.0,
    }
    if task == "parity":
        # Headline: length generalisation at 16/32/64.
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, layers, batch, L)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        # Eval-time ablations on the same trained weights.
        abl_stack, abl_count = {}, {}
        for L in eval_lens:
            abl_stack[str(L)] = _eval_parity(model, layers, batch, L, ablate="stack")
            abl_count[str(L)] = _eval_parity(model, layers, batch, L, ablate="counters")
        result["ablation_stack"] = abl_stack
        result["ablation_counters"] = abl_count
        # Counter trajectory on one held-out parity sequence (len 32):
        # does c1 actually flip by ~1 at each 1-token?
        with torch.no_grad():
            x, y, mask = batch_parity(8, length=32, seed=99999)
            for l in layers:
                l.set_tau(0.1)
                l.set_ablate()
            model.eval()
            _ = model(x)
            result["counter_traj_c1"] = [round(v, 2) for v in layers[0].last_c1_traj]
            n_ones = [int(v) for v in x[0, :32].tolist()]
            result["counter_traj_inputs"] = n_ones
            result["final_c1_abs"] = layers[0].last_final_c1
    else:
        acc, ev_loss = _eval_generic(model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
    # Falsifier verdicts from the candidate 36 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    if diverged:
        result["falsifier_stability"] = "KILL-DIVERGED"
    else:
        result["falsifier_stability"] = "OK"
    if task == "parity":
        len32 = result["parity_by_len"].get("32", 0.0)
        result["falsifier_parity"] = (
            "BREAKTHROUGH" if len32 >= 0.90 else
            "ALIVE-ABOVE-CHANCE" if len32 > 0.55 else
            "KILL" if len32 <= 0.50 else "CHANCE-ADJACENT")
        # Stack ablation: if zeroing the stack read barely moves
        # len-32 parity, the stack is decoration.
        abl32 = result["ablation_stack"].get("32", 0.0)
        result["falsifier_stack_ablation"] = (
            "KILL-DECORATION" if abl32 >= len32 - 0.05 else "OK-STACK-USED")
        # Counter ablation: if freezing counters keeps parity solved,
        # the counter was not doing the counting.
        cabl32 = result["ablation_counters"].get("32", 0.0)
        result["falsifier_counter_ablation"] = (
            "KILL-COUNTER-NOT-USED" if cabl32 >= len32 - 0.05 and len32 > 0.55
            else "OK-COUNTER-USED")
        # Controller commitment: entropy near ln(3)=1.099 means it
        # never committed to discrete ops.
        result["falsifier_controller"] = (
            "KILL-NEVER-COMMITTED" if result["late_action_entropy"] > 0.95
            else "OK-COMMITTED")
    if task == "mqar":
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if result["heldout_accuracy"] * 100 >= base["trm_attn"] else
            "BELOW-TRANSFORMER" if result["heldout_accuracy"] * 100 < base["transformer"] else
            "BELOW-BAR-SECONDARY")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    if aux_counter > 0:
        suffix += f"-auxc{aux_counter:g}"
    path = RESULTS / f"torch-scm-{task}{suffix}.json"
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
    ap.add_argument("--max-depth", type=int, default=32)
    ap.add_argument("--push-dim", type=int, default=16)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--aux-counter", type=float, default=0.0,
                    help="weight of the counter-supervision aux loss on parity "
                         "(spec fallback step 2; weakens the clean claim)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        max_depth=args.max_depth, push_dim=args.push_dim,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        aux_counter=args.aux_counter, seed=args.seed)
