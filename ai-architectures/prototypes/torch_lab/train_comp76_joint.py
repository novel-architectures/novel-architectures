"""Train + evaluate candidate 76, JOINT headline (matrix 24).

train_comp68_joint.py with Comp68Model + 68's mechanisms, PLUS
76's EMA accumulator (same protocol: from step 600, decay
0.999) and evaluation on the EMA weights. Runs ONLY if the EMA
gate passes on seed 0, from the EMA seed-0 gate weights
(--init-ckpt, default checkpoints/comp76-gate-ema.pt): the
rcopy column + shared embedding start trained, the mqar/parity
columns start at their seed-0 inits (identical draws — the gate
checkpoint is a full state dict from a seed-0 model).

Falsifier (59 verbatim, on the EMA weights): rcopy >= 90% AND
MQAR > flat transformer 46.7% AND parity len 32 > 80% in ONE
model, 2000 joint steps; MQAR sweep >= 40% at 64 pairs; parity
100% at 16/32/64; double-dissociation ablations clean.

Usage:
  python3 train_comp76_joint.py --steps 200 --seed 0 --ema-start 0    (smoke)
  python3 train_comp76_joint.py --steps 2000 --seed 0                  (headline)

Writes ../../results/torch-comp76-joint[-sN][-seedN].json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp68 import Comp68Model
from train_comp68 import _gold_actions, _ctrl_entropy, _stack_diag
from train_comp76 import (_snapshot_params, _load_params, _param_l2,
                          EMA_DECAY_DEFAULT, EMA_START_DEFAULT)
from tasks import VOCAB, batch_parity, get_batch
from train import masked_acc, masked_ce
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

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
    with torch.no_grad():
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
        eval_lens=(16, 32, 64),
        ema_start=EMA_START_DEFAULT, ema_decay=EMA_DECAY_DEFAULT,
        init_ckpt=None, resume=False, ckpt_interval=500):
    torch.manual_seed(seed)
    model = Comp68Model(d=d, k=k, key_dim=key_dim, val_dim=val_dim,
                        max_depth=max_depth, push_dim=push_dim)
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
    ema_state = None          # 76: shadow params, from ema_start
    theta_600 = None          # raw params at step 600 (distance ref)
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh. A
    # periodic checkpoint is authoritative over --init-ckpt (it
    # holds the full trained state at step S). tau / p_tf / w_act
    # are pure functions of step, so continuing the loop from
    # step+1 rebuilds them; the cosine schedule is rebuilt the same
    # way (last_epoch set to S+1; the loaded lr is already the
    # post-step-S value). The EMA shadow
    # rides in extra.
    prefix = f"comp76-joint{'-seed' + str(seed) if seed else ''}"
    if ema_start != EMA_START_DEFAULT:
        prefix += f"-ema{ema_start}"
    if init_ckpt is None:
        init_ckpt = CKPT / "comp76-gate-ema.pt"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            # Global RNG state rides in extra: any forward-pass
            # draw (e.g. SCM teacher forcing) must continue the
            # same stream, or the resumed trajectory diverges.
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            # Rebuild the cosine schedule from the restored step: at
            # the start of loop index S+1 the clean run has
            # last_epoch == S+1 and lr == the loaded lr (saved after
            # step S's sched.step()). Do NOT advance by calling
            # step() in a loop: CosineAnnealingLR chains each step
            # from the CURRENT lr, so replaying the early ratios
            # onto the already-annealed lr silently re-anneals it.
            if extra.get("total_steps") is not None and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps} — the tau/LR schedules will differ "
                      f"from the original run", flush=True)
            sched.last_epoch = resumed_from + 1
            sched._step_count = resumed_from + 2
            entropy_traj = dict(extra.get("entropy_traj", {}))
            floor_active = extra.get("floor_active", 0)
            floor_eligible = extra.get("floor_eligible", 0)
            ema_state = extra.get("ema_state")
            theta_600 = extra.get("theta_600")
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    if resumed_from is None:
        if Path(init_ckpt).exists():
            ckpt = torch.load(init_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["state_dict"])
            print(f"init from EMA gate checkpoint {init_ckpt} "
                  f"(seed {ckpt.get('seed')})", flush=True)
        else:
            print(f"init checkpoint {init_ckpt} not found — fresh init",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    for step in range(start_step, steps):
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
            if task == "rcopy":
                if gold is None or gold.shape[1] != x.shape[1]:
                    gold = _gold_actions(batch, x.shape[1])
                for l in stack_layers:
                    l.teacher_gold = gold
                    l.teacher_p = p_tf
            logits = model(x, task)
            loss_task = masked_ce(logits, y, mask)
            loss = loss_task
            if task == "rcopy":
                l_act = torch.zeros((), dtype=logits.dtype)
                h_mean = torch.zeros((), dtype=logits.dtype)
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
                    l_ent = torch.zeros((), dtype=logits.dtype)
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
        # --- EMA update (76, same protocol as the gate) ---
        if step >= ema_start:
            if ema_state is None:
                ema_state = _snapshot_params(model)
            else:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        ema_state[n].mul_(ema_decay).add_(
                            p.detach(), alpha=1.0 - ema_decay)
        if step == 600:
            theta_600 = _snapshot_params(model)
        # Periodic checkpoint AFTER the EMA update above, so the
        # saved shadow already includes this step.
        checkpoint.periodic_save(
            prefix, model, opt, step, ckpt_interval,
            extra={"ema_state": ema_state, "theta_600": theta_600,
                   "entropy_traj": entropy_traj,
                   "floor_active": floor_active,
                   "floor_eligible": floor_eligible,
                   "rng": torch.get_rng_state(),
                   "total_steps": steps})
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
    # --- eval on the EMA weights (primary); raw kept for comparison ---
    raw_final = _snapshot_params(model)
    ema_dist_to_raw_final = None
    ema_dist_to_theta_600 = None
    if ema_state is not None:
        ema_dist_to_raw_final = _param_l2(ema_state, raw_final)
        if theta_600 is not None:
            ema_dist_to_theta_600 = _param_l2(ema_state, theta_600)
        _load_params(model, ema_state)
    # --- eval (SCM tau 0.1, counter tau 1.0) ---
    for l in stack_layers:
        l.set_tau(0.1)
    counter.set_tau(1.0)
    result = {
        "model": "comp76",
        "candidate": 76,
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
        "resumed_from": resumed_from,
        "ema": {"decay": ema_decay, "start_step": ema_start,
                "init_ckpt": str(init_ckpt)},
        "ema_dist_to_raw_final": (
            round(ema_dist_to_raw_final, 4)
            if ema_dist_to_raw_final is not None else None),
        "ema_dist_to_theta_600": (
            round(ema_dist_to_theta_600, 4)
            if ema_dist_to_theta_600 is not None else None),
        "mean_cosine_embedding_mqar_rcopy": float(
            sum(cosines["mqar_rcopy"]) / len(cosines["mqar_rcopy"])),
        "mean_cosine_embedding_mqar_parity": float(
            sum(cosines["mqar_parity"]) / len(cosines["mqar_parity"])),
        "mean_cosine_embedding_rcopy_parity": float(
            sum(cosines["rcopy_parity"]) / len(cosines["rcopy_parity"])),
        "final_train_loss_mqar": checkpoint.mean_last(losses["mqar"]),
        "final_train_loss_rcopy": checkpoint.mean_last(losses["rcopy"]),
        "final_train_loss_parity": checkpoint.mean_last(losses["parity"]),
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
            model.eval()
            _ = model(x, "mqar")
            ents.append(sum(l.last_read_entropy
                            for l in model.recall_mixers()) / 2)
            spreads.append(sum(l.last_key_spread
                               for l in model.recall_mixers()) / 2)
    result["recall_read_entropy"] = float(sum(ents) / len(ents))
    result["recall_key_spread"] = float(sum(spreads) / len(spreads))
    # Gold-aligned rcopy phase split (free-running controller).
    result.update(_stack_diag(model, batch))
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
    # --- raw-weights headline (comparison only; the falsifier
    # above is on the EMA weights) ---
    if ema_state is not None:
        _load_params(model, raw_final)
        model.train()
        for l in stack_layers:
            l.set_tau(0.1)
        counter.set_tau(1.0)
        raw_parity = {}
        for L in sorted(set([train_len]) | set(eval_lens)):
            acc, _ = _eval_task(model, "parity", batch, length=L)
            raw_parity[str(L)] = acc
        raw_heldout = {"parity": raw_parity[str(train_len)]}
        for t in ("rcopy", "mqar"):
            acc, _ = _eval_task(model, t, batch)
            raw_heldout[t] = acc
        raw_sweep = {}
        for n in (4, 8, 16, 32, 64, 128):
            acc, _ = _eval_task(model, "mqar", batch, n_pairs=n, n_queries=n)
            raw_sweep[str(n)] = acc
        result["heldout_accuracy_raw"] = raw_heldout
        result["parity_by_len_raw"] = raw_parity
        result["mqar_pair_sweep_raw"] = raw_sweep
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
    path = RESULTS / f"torch-comp76-joint{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema-start", type=int, default=EMA_START_DEFAULT)
    ap.add_argument("--ema-decay", type=float, default=EMA_DECAY_DEFAULT)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run(steps=args.steps, batch=args.batch, lr=args.lr, seed=args.seed,
        ema_start=args.ema_start, ema_decay=args.ema_decay,
        init_ckpt=args.init_ckpt, resume=args.resume,
        ckpt_interval=args.ckpt_interval)
