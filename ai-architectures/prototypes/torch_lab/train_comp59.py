"""Train + evaluate candidate 59 (Progressive Columns, matrix 18).

Joint training, one batch per task per step (MQAR + rcopy +
parity), following train_comp49.py's paired-batch loop extended
to three tasks: ONE backward on the summed loss (the three forwards
stay separate; each touches only emb + its own column, so the
summed backward gives the same assembled gradient — shared emb
gets the SUM, each column only its own task's grad). No
gradient surgery — there is no shared trunk left to project on.
Loss is the unweighted sum of the three task losses (no per-task
weight tuning). AdamW lr 2e-3, 2000 steps, seed 0.

MQAR trains at load (train-pairs 64, as 52a); parity trains on
len <= 16 and evals at 16/32/64 (as 40); rcopy uses the
harness's reversed-copy batches (as 36). SCM tau anneals
1.0 -> 0.1 over training (as 36); counter tau stays 1.0 (as 49).

Usage:
  python3 train_comp59.py --steps 200    (smoke test)
  python3 train_comp59.py --steps 2000   (headline)
  python3 train_comp59.py --steps 2000 --seed 1  (seed-1 parity clause,
      only if the seed-0 headline passes parity)

Writes ../../results/torch-comp59-joint[-sN][-seedN].json with the
per-task accuracies, the MQAR sweep to 128, the double-dissociation
ablations (read-zero / stack-zero / register-frozen), the
embedding-gradient cosines across all three task pairs, and the
per-device diagnostics.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp59 import Comp59Model
from tasks import VOCAB, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

SHARED_PREFIXES = ("emb.",)  # 59: embedding only is shared
# Parameter routing: name prefix -> owning task.
TASK_PREFIXES = {
    "mqar": ("recall_layers.", "ln_recall.", "mqar_head."),
    "rcopy": ("stack_layers.", "ln_stack.", "rcopy_head."),
    "parity": ("counter.", "parity_head."),
}


def _is_shared(name):
    return name.startswith(SHARED_PREFIXES)


def _owner(name):
    for task, prefixes in TASK_PREFIXES.items():
        if name.startswith(prefixes):
            return task
    return None


def _train_batch(task, batch, step, train_len):
    if task == "parity":
        return batch_parity(batch, length=train_len, seed=1000 + step)
    if task == "mqar":
        return get_batch(task, batch, seed=1000 + step,
                         n_pairs=64, n_queries=64)
    return get_batch(task, batch, seed=1000 + step)


def _eval_task(model, task, batch, length=None, n_batches=10, **kw):
    """Held-out accuracy for one task (parity takes a length,
    mqar takes n_pairs/n_queries)."""
    model.eval()
    accs, losses = [], []
    with torch.inference_mode():
        for i in range(n_batches):
            if task == "parity":
                x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            elif task == "mqar":
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x, task)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses))


def run(steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,
        max_depth=32, key_dim=16, val_dim=16, push_dim=16, train_len=16,
        eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    model = Comp59Model(d=d, k=k, key_dim=key_dim, val_dim=val_dim,
                        max_depth=max_depth, push_dim=push_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=torch.cuda.is_available())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = {"mqar": [], "rcopy": [], "parity": []}
    stack_layers = model.stack_mixers()
    counter = model.counter
    cosines = {"mqar_rcopy": [], "mqar_parity": [], "rcopy_parity": []}
    named = dict(model.named_parameters())

    def _collect_grads():
        out = {}
        for n, p in named.items():
            out[n] = (p.grad.detach().clone() if p.grad is not None
                      else torch.zeros_like(p))
        return out

    def _cos(g1, g2, shared):
        f1 = torch.cat([g1[n].reshape(-1) for n in shared])
        f2 = torch.cat([g2[n].reshape(-1) for n in shared])
        n1, n2 = f1.norm(), f2.norm()
        return float((f1 @ f2) / (n1 * n2).clamp(min=1e-12))

    for step in range(steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in stack_layers:
            l.set_tau(tau)
        counter.set_tau(1.0)
        task_losses = {}
        for task in ("mqar", "rcopy", "parity"):
            x, y, mask = _train_batch(task, batch, step, train_len)
            logits = model(x, task)
            loss = masked_ce(logits, y, mask)
            task_losses[task] = loss
            losses[task].append(loss.item())
        # --- embedding diagnostics, every 100 steps only ---
        # Per-task grads from this step's own graphs (retain_graph):
        # no extra forwards, so the RNG stream (SCM teacher forcing
        # draws in forward) is untouched and the trajectory is
        # unperturbed. Cosines are sampled, not per-step.
        if step % 100 == 0:
            grads = {}
            for task, l in task_losses.items():
                opt.zero_grad()
                l.backward(retain_graph=True)
                grads[task] = _collect_grads()
            shared = [n for n in named if _is_shared(n)]
            cosines["mqar_rcopy"].append(_cos(grads["mqar"], grads["rcopy"], shared))
            cosines["mqar_parity"].append(_cos(grads["mqar"], grads["parity"], shared))
            cosines["rcopy_parity"].append(_cos(grads["rcopy"], grads["parity"], shared))
        # --- single summed backward + step ---
        # The 3 forwards stay separate (each touches only emb + its
        # own column + head); ONE backward on the summed loss gives
        # the identical assembled gradient — shared emb gets the sum
        # automatically, each column only its own task's grad (the
        # other tasks' graphs never touch it). Replaces 3 backwards
        # + 3 full-gradient clones per step. Not bit-identical
        # (~1e-7 summation order) — expected. Never switch schemes
        # mid-run.
        opt.zero_grad()
        (task_losses["mqar"] + task_losses["rcopy"]
         + task_losses["parity"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss_mqar {losses['mqar'][-1]:.3f} "
                  f"loss_rcopy {losses['rcopy'][-1]:.3f} "
                  f"loss_parity {losses['parity'][-1]:.3f} "
                  f"cos_mr {cosines['mqar_rcopy'][-1]:.3f} "
                  f"cos_mp {cosines['mqar_parity'][-1]:.3f} "
                  f"cos_rp {cosines['rcopy_parity'][-1]:.3f}",
                  flush=True)
    # --- eval (SCM tau 0.1, counter tau 1.0) ---
    for l in stack_layers:
        l.set_tau(0.1)
    counter.set_tau(1.0)
    result = {
        "model": "comp59",
        "task": "joint:mqar,rcopy,parity",
        "steps": steps,
        "gradient_surgery": False,
        "batch": batch,
        "seed": seed,
        "d": d,
        "k_bits": k,
        "max_depth": max_depth,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "push_dim": push_dim,
        "train_pairs": 64,
        "train_len": train_len,
        "params": model.n_params(),
        "seconds": round(time.time() - t0, 1),
        "mean_cosine_embedding_mqar_rcopy": float(
            sum(cosines["mqar_rcopy"]) / len(cosines["mqar_rcopy"])),
        "mean_cosine_embedding_mqar_parity": float(
            sum(cosines["mqar_parity"]) / len(cosines["mqar_parity"])),
        "mean_cosine_embedding_rcopy_parity": float(
            sum(cosines["rcopy_parity"]) / len(cosines["rcopy_parity"])),
        "final_train_loss_mqar": float(sum(losses["mqar"][-50:]) / len(losses["mqar"][-50:])),
        "final_train_loss_rcopy": float(sum(losses["rcopy"][-50:]) / len(losses["rcopy"][-50:])),
        "final_train_loss_parity": float(sum(losses["parity"][-50:]) / len(losses["parity"][-50:])),
    }
    result["final_train_loss"] = (
        result["final_train_loss_mqar"] + result["final_train_loss_rcopy"]
        + result["final_train_loss_parity"]) / 3
    # Held-out accuracy per task.
    parity_acc = {}
    for L in sorted(set([train_len]) | set(eval_lens)):
        acc, _ = _eval_task(model, "parity", batch, length=L)
        parity_acc[str(L)] = acc
    result["parity_by_len"] = parity_acc
    heldout = {"parity": parity_acc[str(train_len)]}
    for t in ("rcopy", "mqar"):
        acc, ev_loss = _eval_task(model, t, batch)
        heldout[t] = acc
        result[f"heldout_accuracy_{t}"] = acc
        result[f"eval_loss_{t}"] = ev_loss
    result["heldout_accuracy"] = heldout
    # MQAR pair sweep (n_queries = n_pairs), to 128.
    sweep = {}
    for n in (4, 8, 16, 32, 64, 128):
        acc, _ = _eval_task(model, "mqar", batch, n_pairs=n, n_queries=n)
        sweep[str(n)] = acc
    result["mqar_pair_sweep"] = sweep
    # --- double-dissociation ablations (same weights, eval-time) ---
    # 1. Read-zero: recall column's read ablated.
    for l in model.recall_mixers():
        l.set_ablate(read=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_read_mqar"] = a_m
    result["ablate_read_rcopy"] = a_r
    result["ablate_read_parity_len32"] = a_p
    for l in model.recall_mixers():
        l.set_ablate(read=False)
    # 2. Stack-zero: stack read replaced by zeros.
    for l in stack_layers:
        l.set_ablate(stack=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_stack_mqar"] = a_m
    result["ablate_stack_rcopy"] = a_r
    result["ablate_stack_parity_len32"] = a_p
    for l in stack_layers:
        l.set_ablate(stack=False)
    # 3. Register-frozen: counter register frozen at zero.
    counter.set_ablate(register=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_register_mqar"] = a_m
    result["ablate_register_rcopy"] = a_r
    result["ablate_register_parity_len32"] = a_p
    counter.set_ablate(register=False)
    # --- device diagnostics ---
    with torch.inference_mode():
        x, y, mask = batch_parity(8, length=32, seed=99999)
        model.eval()
        _ = model(x, "parity")
        result["flip_rates_len32"] = [round(v, 3) for v in counter.last_flip_rates]
        result["carry_survival_len32"] = round(counter.last_carry_survival, 4)
        result["gate_on_ones"] = round(counter.last_gate_on_ones, 3)
        result["gate_on_zeros"] = round(counter.last_gate_on_zeros, 3)
    with torch.inference_mode():
        depths, act_ents, push, pop = [], [], [], []
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            model.eval()
            _ = model(x, "rcopy")
            depths.append(stack_layers[0].last_mean_depth)
            act_ents.append(stack_layers[0].last_action_entropy)
            push.append(stack_layers[0].last_push_rate)
            pop.append(stack_layers[0].last_pop_rate)
    result["mean_stack_depth"] = float(sum(depths) / len(depths))
    result["stack_action_entropy"] = float(sum(act_ents) / len(act_ents))
    result["stack_push_rate"] = float(sum(push) / len(push))
    result["stack_pop_rate"] = float(sum(pop) / len(pop))
    with torch.inference_mode():
        ents, spreads = [], []
        for i in range(10):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=8, n_queries=8)
            model.eval()
            _ = model(x, "mqar")
            ents.append(sum(l.last_read_entropy
                            for l in model.recall_mixers()) / 2)
            spreads.append(sum(l.last_key_spread
                               for l in model.recall_mixers()) / 2)
    result["recall_read_entropy"] = float(sum(ents) / len(ents))
    result["recall_key_spread"] = float(sum(spreads) / len(spreads))
    # Falsifier verdicts (59 spec, family bar + sweep + parity bars).
    p32 = parity_acc["32"] * 100
    mqar_pct = heldout["mqar"] * 100
    rcopy_pct = heldout["rcopy"] * 100
    sweep64 = sweep["64"] * 100
    result["falsifier_family_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and mqar_pct > 46.7 and p32 > 80.0)
        else "KILL")
    result["falsifier_sweep_64"] = (
        "PASS-HOLDS-40-AT-64" if sweep64 >= 40.0 else "KILL-COLLAPSES-AT-64")
    result["falsifier_parity_full"] = (
        "PASS-100-AT-16-32-64" if (parity_acc["16"] >= 0.999
                                   and parity_acc["32"] >= 0.999
                                   and parity_acc["64"] >= 0.999)
        else "BELOW-40-NUMBERS")
    # Double dissociation: each ablation must move ONLY its own task
    # by more than 5 pts (others within 5 pts).
    def _clean(own_before, own_after, others_before, others_after):
        own_moves = (own_before - own_after) * 100 >= 5.0
        others_hold = all(abs(b - a) * 100 <= 5.0
                          for b, a in zip(others_before, others_after))
        return bool(own_moves and others_hold)
    result["dissociation_read"] = _clean(
        heldout["mqar"], result["ablate_read_mqar"],
        [heldout["rcopy"], parity_acc["32"]],
        [result["ablate_read_rcopy"], result["ablate_read_parity_len32"]])
    result["dissociation_stack"] = _clean(
        heldout["rcopy"], result["ablate_stack_rcopy"],
        [heldout["mqar"], parity_acc["32"]],
        [result["ablate_stack_mqar"], result["ablate_stack_parity_len32"]])
    result["dissociation_register"] = _clean(
        parity_acc["32"], result["ablate_register_parity_len32"],
        [heldout["mqar"], heldout["rcopy"]],
        [result["ablate_register_mqar"], result["ablate_register_rcopy"]])
    if steps == 200:
        # Smoke criteria from the 59 spec: finite loss on all three
        # tasks, each above chance at its training length, all three
        # device diagnostics alive (read entropy not collapsed,
        # stack depth > 0, register bit 0 flipping on ~half the
        # parity steps).
        ok = (all(math.isfinite(result[f"final_train_loss_{t}"])
                  for t in ("mqar", "rcopy", "parity"))
              and heldout["mqar"] > 0.016
              and heldout["rcopy"] > 0.02  # above ~chance on rcopy
              and parity_acc["16"] > 0.50
              and result["mean_stack_depth"] > 0
              and 0.2 < result["flip_rates_len32"][0] < 0.8)
        result["smoke_pass"] = bool(ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-comp59-joint{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed)
