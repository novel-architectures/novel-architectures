"""Train + evaluate candidate 68 JOINT headline on GPU (Kaggle track).

Mechanically generated from train_comp68_joint.py by
build_comp68_gpu.py — same trainer, same teacher-forcing schedule
(p_tf 1.0 -> 0 over steps 0-600), aux action CE (w_act cosine 1.0
-> 0 over steps 0-1200), entropy floor 0.5*max(0, 0.5-H) while tau
> 0.5, same three-backward gradient assembly — plus device moves
(model + every batch + gold actions to DEVICE) and device/TF32
fields in the result JSON. Result file gains a -d128 suffix when
d != 64 so it never collides with the d=64 JSON.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from comp68 import Comp68Model
from train_comp68 import _gold_actions, _ctrl_entropy
from tasks import VOCAB, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

_DEV = torch.device("cpu")  # set by run(); _eval_task moves batches here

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


def _stack_diag_gpu(model, batch=64, dev=None):
    """GPU copy of _stack_diag (train_comp68.py): same diagnostics,
    batches moved to dev. Stack diagnostics on held-out rcopy batches (eval, tau 0.1):
    per-layer push/pop/depth/entropy + phase-split push/pop on
    layer 0 (input first 16 / filler-cue middle / output last 16)."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    per_layer = []
    phase_push = {"input": [], "filler_cue": [], "output": []}
    phase_pop = {"input": [], "filler_cue": [], "output": []}
    with torch.no_grad():
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            model.eval()
            _ = model(x, "rcopy")
            mixers = model.stack_mixers()
            layer_rows = []
            for l in mixers:
                layer_rows.append({
                    "push_rate": round(l.last_push_rate, 4),
                    "pop_rate": round(l.last_pop_rate, 4),
                    "noop_rate": round(l.last_noop_rate, 4),
                    "mean_depth": round(l.last_mean_depth, 3),
                    "action_entropy": round(l.last_action_entropy, 4),
                })
            per_layer.append(layer_rows)
            # Phase split from layer 0's per-step actions.
            acts = mixers[0].last_actions  # (T,3) [push, pop, noop]
            T = len(acts)
            for name, sl in (("input", slice(0, 16)),
                             ("filler_cue", slice(16, T - 16)),
                             ("output", slice(T - 16, T))):
                seg = acts[sl]
                phase_push[name].append(
                    sum(a[0] for a in seg) / max(1, len(seg)))
                phase_pop[name].append(
                    sum(a[1] for a in seg) / max(1, len(seg)))
    n = len(per_layer)
    out = {}
    for li in range(2):
        for k in ("push_rate", "pop_rate", "noop_rate", "mean_depth",
                  "action_entropy"):
            out[f"layer{li}_{k}"] = round(
                sum(row[li][k] for row in per_layer) / n, 4)
    for name in ("input", "filler_cue", "output"):
        out[f"phase_{name}_push_rate"] = round(
            sum(phase_push[name]) / len(phase_push[name]), 4)
        out[f"phase_{name}_pop_rate"] = round(
            sum(phase_pop[name]) / len(phase_pop[name]), 4)
    # Layer-0 aggregates under the 63 names, for direct comparison.
    out["mean_stack_depth"] = out["layer0_mean_depth"]
    out["stack_action_entropy"] = out["layer0_action_entropy"]
    out["stack_push_rate"] = out["layer0_push_rate"]
    out["stack_pop_rate"] = out["layer0_pop_rate"]
    # 68 gold-aligned split (layer 0, free-running controller):
    # push concentrated 0-15, noop 16-48, pop 49-63. Computed from
    # the same last_actions (T,3) batch-mean rows used above.
    gold_push, gold_noop, gold_pop = [], [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            model.eval()
            _ = model(x, "rcopy")
            acts = model.stack_mixers()[0].last_actions
            T = len(acts)
            gold_push.append(sum(a[0] for a in acts[:16]) / 16)
            gold_noop.append(sum(a[2] for a in acts[16:T - 15]) / (T - 31))
            gold_pop.append(sum(a[1] for a in acts[T - 15:]) / 15)
    out["gold_input_push_rate"] = round(sum(gold_push) / len(gold_push), 4)
    out["gold_mid_noop_rate"] = round(sum(gold_noop) / len(gold_noop), 4)
    out["gold_output_pop_rate"] = round(sum(gold_pop) / len(gold_pop), 4)
    return out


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
    with torch.no_grad():
        for i in range(n_batches):
            if task == "parity":
                x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            elif task == "mqar":
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            x, y, mask = x.to(_DEV), y.to(_DEV), mask.to(_DEV)
            logits = model(x, task)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses))


def run(steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,
        max_depth=32, key_dim=16, val_dim=16, push_dim=16, train_len=16,
        eval_lens=(16, 32, 64), device="cuda"):
    torch.manual_seed(seed)
    global _DEV
    dev = torch.device(device)
    _DEV = dev
    model = Comp68Model(d=d, k=k, key_dim=key_dim, val_dim=val_dim,
                        max_depth=max_depth, push_dim=push_dim)
    model.to(dev)
    pdev = next(model.parameters()).device
    print(f"MODEL DEVICE: {pdev} (requested {dev}) "
          f"params={model.n_params()} d={d}", flush=True)
    # NB: torch.device("cuda") != torch.device("cuda:0") —
    # compare type + index (None index = any index of that type).
    assert pdev.type == dev.type and (dev.index is None
                                      or pdev.index == dev.index), \
        f"model not on {dev} (got {pdev}) — abort"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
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

    # 68 mechanisms (rcopy steps only): teacher forcing, aux action
    # CE, entropy floor — same anneals as the gate.
    act_losses, ent_losses, entropy_traj = [], [], {}
    floor_active, floor_eligible, tf_rates = 0, 0, []
    gold = None
    for step in range(steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        p_tf = max(0.0, 1.0 - step / 600.0)
        w_act = (0.5 * (1 + math.cos(math.pi * step / 1200.0))
                 if step < 1200 else 0.0)
        for l in stack_layers:
            l.set_tau(tau)
        counter.set_tau(1.0)
        grads = {}
        for task in ("mqar", "rcopy", "parity"):
            x, y, mask = _train_batch(task, batch, step, train_len)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            if task == "rcopy":
                if gold is None or gold.shape[1] != x.shape[1]:
                    gold = _gold_actions(batch, x.shape[1]).to(dev)
                for l in stack_layers:
                    l.teacher_gold = gold
                    l.teacher_p = p_tf
            logits = model(x, task)
            loss_task = masked_ce(logits, y, mask)
            loss = loss_task
            if task == "rcopy":
                l_act = torch.zeros((), dtype=logits.dtype,
                                  device=logits.device)
                h_mean = torch.zeros((), dtype=logits.dtype,
                                   device=logits.device)
                for l in stack_layers:
                    cl = l.last_ctrl_logits
                    l_act = l_act + F.cross_entropy(
                        (cl / tau).reshape(-1, 3), gold.reshape(-1))
                    h_mean = h_mean + _ctrl_entropy(cl, tau)
                l_act = l_act / len(stack_layers)
                h_mean = h_mean / len(stack_layers)
                if tau > 0.5:
                    floor_eligible += 1
                    l_ent = 0.5 * torch.clamp(0.5 - h_mean, min=0.0)
                    if float(h_mean.detach()) < 0.5:
                        floor_active += 1
                else:
                    l_ent = torch.zeros((), dtype=logits.dtype,
                                       device=logits.device)
                loss = loss_task + w_act * l_act + l_ent
                act_losses.append(float(l_act.detach()))
                ent_losses.append(float(l_ent.detach()))
                tf_rates.append(float(stack_layers[0].last_tf_rate))
                if step % 200 == 0:
                    entropy_traj[str(step)] = round(
                        stack_layers[0].last_action_entropy, 4)
            opt.zero_grad()
            loss.backward()
            grads[task] = _collect_grads()
            losses[task].append(loss_task.item())
        # --- embedding diagnostics (the only shared params) ---
        shared = [n for n in named if _is_shared(n)]
        cosines["mqar_rcopy"].append(_cos(grads["mqar"], grads["rcopy"], shared))
        cosines["mqar_parity"].append(_cos(grads["mqar"], grads["parity"], shared))
        cosines["rcopy_parity"].append(_cos(grads["rcopy"], grads["parity"], shared))
        # --- assemble the combined gradient and step ---
        # embedding: sum of all three; each column: its own task only.
        opt.zero_grad()
        for n, p in named.items():
            if _is_shared(n):
                p.grad = (grads["mqar"][n] + grads["rcopy"][n]
                          + grads["parity"][n])
            else:
                p.grad = grads[_owner(n)][n]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss_mqar {losses['mqar'][-1]:.3f} "
                  f"loss_rcopy {losses['rcopy'][-1]:.3f} "
                  f"loss_parity {losses['parity'][-1]:.3f} "
                  f"act {act_losses[-1]:.3f} ent_pen {ent_losses[-1]:.3f} "
                  f"p_tf {p_tf:.2f} w_act {w_act:.2f} "
                  f"cos_mr {cosines['mqar_rcopy'][-1]:.3f} "
                  f"cos_mp {cosines['mqar_parity'][-1]:.3f} "
                  f"cos_rp {cosines['rcopy_parity'][-1]:.3f}",
                  flush=True)
    entropy_traj[str(steps)] = round(stack_layers[0].last_action_entropy, 4)
    for l in stack_layers:  # eval runs free-running, no teacher forcing
        l.teacher_gold = None
        l.teacher_p = 0.0
    # --- eval (SCM tau 0.1, counter tau 1.0) ---
    for l in stack_layers:
        l.set_tau(0.1)
    counter.set_tau(1.0)
    result = {
        "model": "comp68",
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
        "device": str(dev),
        "device_name": (torch.cuda.get_device_name(0)
                        if dev.type == "cuda" else "cpu"),
        "cuda_available": torch.cuda.is_available(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "torch_version": torch.__version__,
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
    result["teacher_forcing"] = {"p_tf": "linear 1.0 -> 0 over steps 0-600",
                                 "w_act": "cosine 1.0 -> 0 over steps 0-1200",
                                 "entropy_floor": "0.5 * max(0, 0.5 - H) while tau > 0.5"}
    result["final_train_loss_rcopy_act"] = float(
        sum(act_losses[-50:]) / len(act_losses[-50:])) if act_losses else None
    result["final_train_loss_rcopy_ent_floor"] = float(
        sum(ent_losses[-50:]) / len(ent_losses[-50:])) if ent_losses else None
    result["floor_active_frac"] = (floor_active / floor_eligible
                                   if floor_eligible else 0.0)
    result["floor_eligible_steps"] = floor_eligible
    result["mean_tf_rate"] = (float(sum(tf_rates) / len(tf_rates))
                              if tf_rates else 0.0)
    result["action_entropy_trajectory_rcopy"] = entropy_traj
    result["entropy_at_step_600"] = entropy_traj.get("600")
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
    with torch.no_grad():
        x, y, mask = batch_parity(8, length=32, seed=99999)
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        model.eval()
        _ = model(x, "parity")
        result["flip_rates_len32"] = [round(v, 3) for v in counter.last_flip_rates]
        result["carry_survival_len32"] = round(counter.last_carry_survival, 4)
        result["gate_on_ones"] = round(counter.last_gate_on_ones, 3)
        result["gate_on_zeros"] = round(counter.last_gate_on_zeros, 3)
    with torch.no_grad():
        depths, act_ents, push, pop = [], [], [], []
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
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
    with torch.no_grad():
        ents, spreads = [], []
        for i in range(10):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=8, n_queries=8)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            model.eval()
            _ = model(x, "mqar")
            ents.append(sum(l.last_read_entropy
                            for l in model.recall_mixers()) / 2)
            spreads.append(sum(l.last_key_spread
                               for l in model.recall_mixers()) / 2)
    result["recall_read_entropy"] = float(sum(ents) / len(ents))
    result["recall_key_spread"] = float(sum(spreads) / len(spreads))
    # Gold-aligned rcopy phase split (free-running controller).
    result.update(_stack_diag_gpu(model, batch, dev))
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
    if d != 64:
        suffix += f"-d{d}"
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-comp68-joint{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed,
        d=args.d, device=args.device)
