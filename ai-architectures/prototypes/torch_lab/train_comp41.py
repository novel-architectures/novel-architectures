"""Train + evaluate candidate 41 (Stack + Register Composition).

Usage:
  python3 train_comp41.py --tasks parity,rcopy --steps 400 --train-len 8
      (smoke test: 200 steps each, joint, parity len 8 + rcopy)
  python3 train_comp41.py --steps 2000
      (headline: parity len <=16 / rcopy / MQAR 8-pair alternating,
      2000 steps total)
  python3 train_comp41.py --tasks parity --steps 1000
      (single-task control, same interface)

Joint training: one optimizer step per batch, tasks alternate in
rotation (parity / rcopy / mqar by default). Same LR / optimizer
as the flat transformer baseline (AdamW lr 2e-3, wd 0.01, cosine
to 0.1x) so the comparison is clean. CAS tau anneals 1.0 -> 0.1
over training (train_casm.py); the register gate tau stays 1.0
(train_bincount.py v1, the passing variant). Eval uses CAS tau
0.1, register tau 1.0.

Writes ai-architectures/results/torch-comp41-joint[-sN][-seedN].json
with the same core fields as train_casm.py / train_bincount.py
(model/task/steps/heldout_accuracy/seconds) plus per-task
accuracies and both devices' diagnostics (flip rates, key spread,
pop rate, stack depth). Eval + ablations are a later step; this
script reports the joint accuracies and whether both devices are
visibly active.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp41 import Comp41Model
from tasks import VOCAB, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

DEFAULT_TASKS = ["parity", "rcopy", "mqar"]

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
}


def _train_batch(task, batch, step, train_len):
    if task == "parity":
        return batch_parity(batch, length=train_len, seed=1000 + step)
    if task == "mqar":
        return get_batch(task, batch, seed=1000 + step,
                         n_pairs=8, n_queries=8)
    return get_batch(task, batch, seed=1000 + step)


def _eval_batch(task, batch, i, train_len):
    if task == "parity":
        return batch_parity(batch, length=train_len, seed=90000 + i)
    if task == "mqar":
        return get_batch(task, batch, seed=90000 + i,
                         n_pairs=8, n_queries=8)
    return get_batch(task, batch, seed=90000 + i)


def _eval_task(model, task, batch, length=None, n_batches=10):
    """Held-out accuracy for one task at one length (parity only
    takes a length). Returns (acc, eval_loss)."""
    model.eval()
    accs, losses = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if task == "parity":
                x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            elif task == "mqar":
                x, y, mask = get_batch(task, batch, seed=90000 + i,
                                       n_pairs=8, n_queries=8)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x, task)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses))


def run(tasks=None, steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,
        max_depth=32, key_dim=16, push_dim=16, train_len=16,
        eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    tasks = list(tasks) if tasks else list(DEFAULT_TASKS)
    for t in tasks:
        if t not in ("parity", "rcopy", "mqar"):
            raise ValueError(f"comp41 joint training supports parity/rcopy/mqar, got {t}")
    model = Comp41Model(d=d, k=k, max_depth=max_depth, key_dim=key_dim,
                        push_dim=push_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = {t: [] for t in tasks}
    cas = model.cas
    counter = model.counter
    for step in range(steps):
        task = tasks[step % len(tasks)]
        # CAS tau anneal 1.0 -> 0.1 (cosine); register tau fixed 1.0.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        cas.set_tau(tau)
        counter.set_tau(1.0)
        x, y, mask = _train_batch(task, batch, step, train_len)
        logits = model(x, task)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses[task].append(loss.item())
    # --- eval (CAS tau 0.1, register tau 1.0) ---
    cas.set_tau(0.1)
    counter.set_tau(1.0)
    result = {
        "model": "comp41",
        "task": "joint:" + ",".join(tasks),
        "steps": steps,
        "steps_per_task": {t: len(losses[t]) for t in tasks},
        "batch": batch,
        "seed": seed,
        "d": d,
        "k_bits": k,
        "max_depth": max_depth,
        "key_dim": key_dim,
        "push_dim": push_dim,
        "train_len": train_len,
        "params": model.n_params(),
        "seconds": round(time.time() - t0, 1),
    }
    for t in tasks:
        lt = losses[t]
        result[f"final_train_loss_{t}"] = (
            float(sum(lt[-50:]) / len(lt[-50:])) if lt else None)
    all_losses = [v for lt in losses.values() for v in lt]
    result["final_train_loss"] = float(sum(all_losses[-50:]) / len(all_losses[-50:]))
    # Held-out accuracy per task.
    heldout = {}
    if "parity" in tasks:
        eval_set = sorted(set([train_len]) | set(eval_lens))
        parity_acc = {}
        for L in eval_set:
            acc, _ = _eval_task(model, "parity", batch, length=L)
            parity_acc[str(L)] = acc
        result["parity_by_len"] = parity_acc
        heldout["parity"] = parity_acc[str(train_len)]
    for t in ("rcopy", "mqar"):
        if t in tasks:
            acc, ev_loss = _eval_task(model, t, batch)
            heldout[t] = acc
            result[f"heldout_accuracy_{t}"] = acc
            result[f"eval_loss_{t}"] = ev_loss
    result["heldout_accuracy"] = heldout
    # --- diagnostics ---
    if "parity" in tasks:
        # Per-bit flip rates on a len-32 pass (or the longest eval
        # length if 32 was not evaluated), same probe as
        # train_bincount.py: a real counter halves the flip rate
        # per bit; a single-bit toggle leaves bits 1+ at ~0.
        diag_len = 32 if 32 in sorted(set([train_len]) | set(eval_lens)) else max(eval_lens)
        with torch.no_grad():
            x, y, mask = batch_parity(8, length=diag_len, seed=99999)
            model.eval()
            _ = model(x, "parity")
            result["flip_rates_len%d" % diag_len] = [
                round(v, 3) for v in counter.last_flip_rates]
            result["carry_survival_len%d" % diag_len] = round(
                counter.last_carry_survival, 4)
            result["gate_on_ones"] = round(counter.last_gate_on_ones, 3)
            result["gate_on_zeros"] = round(counter.last_gate_on_zeros, 3)
            result["b0_traj"] = [round(v, 2)
                                 for v in counter.last_b0[0].tolist()]
            result["b0_traj_inputs"] = [int(v)
                                        for v in x[0, :diag_len].tolist()]
    stack_task = "rcopy" if "rcopy" in tasks else ("mqar" if "mqar" in tasks else None)
    if stack_task is not None:
        # Stack diagnostics from the retrieval eval passes.
        with torch.no_grad():
            spreads, pops, depths, read_ents = [], [], [], []
            for i in range(10):
                x, y, mask = _eval_batch(stack_task, batch, i, train_len)
                model.eval()
                _ = model(x, stack_task)
                spreads.append(cas.last_key_spread)
                pops.append(cas.last_pop_rate)
                depths.append(cas.last_mean_depth)
                read_ents.append(cas.last_read_entropy)
        result["key_spread"] = float(sum(spreads) / len(spreads))
        result["pop_rate"] = float(sum(pops) / len(pops))
        result["mean_stack_depth"] = float(sum(depths) / len(depths))
        result["read_entropy"] = float(sum(read_ents) / len(read_ents))
    # --- smoke / stability verdicts (headline falsifier fields come
    # with the eval + ablations step) ---
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if "key_spread" in result:
        result["falsifier_key_spread"] = (
            "KILL-KEYS-COLLAPSED" if result["key_spread"] > 0.9 else "OK")
    if "parity" in tasks:
        p = heldout["parity"]
        result["falsifier_parity_smoke"] = (
            "SMOKE-PASS" if p > 0.80 else
            "SMOKE-ABOVE-CHANCE" if p > 0.60 else "SMOKE-FAIL")
    if "rcopy" in tasks:
        r = heldout["rcopy"]
        result["falsifier_rcopy_smoke"] = (
            "SMOKE-PASS" if r >= 0.90 else
            "SMOKE-ABOVE-CHANCE" if r > 0.10 else "SMOKE-FAIL")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if train_len != 16:
        suffix += f"-len{train_len}"
    if tasks != DEFAULT_TASKS:
        suffix += "-" + "+".join(tasks)
    path = RESULTS / f"torch-comp41-joint{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="parity,rcopy,mqar",
                    help="comma list, rotation order; subset of parity,rcopy,mqar")
    ap.add_argument("--steps", type=int, default=2000,
                    help="total optimizer steps across all tasks")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=32)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--push-dim", type=int, default=16)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(tasks=[t.strip() for t in args.tasks.split(",") if t.strip()],
        steps=args.steps, batch=args.batch, lr=args.lr, d=args.d, k=args.k,
        max_depth=args.max_depth, key_dim=args.key_dim,
        push_dim=args.push_dim, train_len=args.train_len,
        eval_lens=tuple(args.eval_lens), seed=args.seed)
