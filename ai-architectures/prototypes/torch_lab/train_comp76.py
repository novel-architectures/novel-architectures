"""Train + evaluate candidate 76 (SWA / EMA Stack Gate, matrix 24).

train_comp68.py's gate verbatim + an EMA accumulator over the
parameters: theta_ema <- 0.999 * theta_ema + 0.001 * theta after
each optimiser step from step 600 onward (ablation variant: from
step 0), evaluated on theta_ema, not theta. Same teacher forcing
(p_tf 1.0 -> 0 over steps 0-600), aux action CE (w_act cosine
1.0 -> 0 over steps 0-1200), entropy floor 0.5 * max(0, 0.5 - H)
while tau > 0.5. The gate is evaluated on the EMA weights; the
raw weights are evaluated alongside at every checkpoint so the
drift trajectories can be compared directly (70's probe curve
0.164 -> 0.736 is the raw trajectory the EMA curve is tested
against).

Gate (this file): rcopy >= 90% AND pop >= 10% AND mean depth >=
2.0 AND probe act loss <= 0.30, on the EMA weights, seeds 0 AND
1. Gold split on the EMA weights must be closer to gold than the
raw split on seed 0 (output pop >= 40% bar). Verdict rule (spec):
both seeds pass all four legs + EMA split closer to gold = PASS
(joint runs from the EMA seed-0 weights under 59's falsifier);
seed 0 passes, seed 1 breaks = WEAKENED PASS; seed 0 passes the
numbers but the EMA split is no closer to gold = WEAKENED PASS
with the mechanism claim failed; both fail = KILLED.

EMA-start ablation (seed 0 only, runs either way): --ema-start 0
vs the headline 600.

Smoke: gate smoke, 200 steps, EMA on from step 0 (smoke length
forces the early start). Criteria: finite loss, rcopy > 6.25%
(chance floor), and ||theta_ema - theta|| > 0 at step 200 (the
accumulator is alive).

Usage:
  python3 train_comp76.py --steps 200 --ema-start 0   (smoke)
  python3 train_comp76.py --steps 2000                (gate headline, seed 0)
  python3 train_comp76.py --steps 2000 --seed 1       (seed-1 gate)
  python3 train_comp76.py --steps 2000 --ema-start 0  (EMA-start ablation, seed 0)

Writes ../results/torch-comp76-gate-rcopy[-sN][-seedN][-ema0].json.
Checkpoints (local only, NOT synced to the repo) live in
../checkpoints/comp76-gate[-seedN]-ema.pt, saved only on a gate
pass (EMA weights).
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
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce
from train_comp59 import _eval_task, _train_batch
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

# Parameter routing: name prefix -> owning task (same as 59/63).
TASK_PREFIXES = {
    "mqar": ("recall_layers.", "ln_recall.", "mqar_head."),
    "rcopy": ("stack_layers.", "ln_stack.", "rcopy_head."),
    "parity": ("counter.", "parity_head."),
}
SHARED_PREFIXES = ("emb.",)


def _owner(name):
    for task, prefixes in TASK_PREFIXES.items():
        if name.startswith(prefixes):
            return task
    return None


def _is_shared(name):
    return name.startswith(SHARED_PREFIXES)


def _set_trainable(model, stage_task):
    """Only the shared embedding + the stage's column train. Every
    other column is frozen (requires_grad=False)."""
    for n, p in model.named_parameters():
        if _is_shared(n) or _owner(n) == stage_task:
            p.requires_grad = True
        else:
            p.requires_grad = False


def _frozen_grad_max(model):
    """Max |grad| over frozen params after a backward pass. Must be
    0.0 (frozen params get no grad at all)."""
    mx = 0.0
    for n, p in model.named_parameters():
        if not p.requires_grad and p.grad is not None:
            mx = max(mx, float(p.grad.abs().max()))
    return mx


def _stack_diag(model, batch=64):
    """Stack diagnostics on held-out rcopy batches (eval, tau 0.1):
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


def _fresh_model(seed):
    torch.manual_seed(seed)
    return Comp68Model(d=64, k=6, key_dim=16, val_dim=16,
                       max_depth=32, push_dim=16)


def _gold_actions(batch, T):
    """Gold stack-action schedule for rcopy (T=64 x positions):
    PUSH (0) on input 0-15, NO-OP (2) on filler+cue 16-48,
    POP (1) on output 49-63. The pop starts at 49, not 48: the
    read at 48 (cue) needs the stack top intact to emit rev[0].
    Derived from T only (push first 16, pop last 15)."""
    gold = torch.full((batch, T), 2, dtype=torch.long)
    gold[:, :16] = 0
    gold[:, T - 15:] = 1
    return gold


def _ctrl_entropy(logits, tau):
    """Mean action entropy (nats) of the controller distribution
    softmax(logits / tau), over batch and positions."""
    p = F.softmax(logits / tau, dim=-1)
    h = -(p * p.clamp(min=1e-9).log()).sum(-1)
    return h.mean()


# --- EMA machinery (candidate 76) ---
EMA_DECAY_DEFAULT = 0.999
EMA_START_DEFAULT = 600
PROBE_BATCH = 64
PROBE_SEED = 777001  # fixed probe rows; never trained on


def _snapshot_params(model):
    return {n: p.detach().clone()
            for n, p in model.named_parameters()}


def _load_params(model, state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.data.copy_(state[n])


def _param_l2(a, b):
    total = 0.0
    for n in a:
        total += float(((a[n] - b[n]) ** 2).sum())
    return math.sqrt(total)


def _probe_act_loss(model, stack_layers, tau, gold, batch=PROBE_BATCH):
    """Gold-action CE of the controller on the fixed probe batch
    (same definition as 70's probe, 68's logged act loss)."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x, y, mask = get_batch("rcopy", batch, seed=PROBE_SEED)
        for l in stack_layers:
            l.set_tau(tau)
            l.teacher_gold = None
            l.teacher_p = 0.0
        _ = model(x, "rcopy")
        total = 0.0
        for l in stack_layers:
            cl = l.last_ctrl_logits  # (B,T,3)
            total += float(F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1)))
    if was_training:
        model.train()
    return total / len(stack_layers)


def _diag_snapshot(model, batch, tau):
    """Light held-out snapshot (5 batches): rcopy accuracy,
    per-layer push/pop/depth/entropy + gold split on layer 0,
    probe act loss at tau. Used for the raw-vs-EMA trajectory."""
    from train_comp59 import _eval_task as _eval59
    stack_layers = model.stack_mixers()
    for l in stack_layers:
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    acc, _ = _eval59(model, "rcopy", batch, n_batches=5)
    diag = _stack_diag(model, batch)
    # _stack_diag uses 10 batches internally; keep it (cheap at
    # T=64) so snapshot numbers match the final diag exactly.
    gold = _gold_actions(batch, 64)
    probe = _probe_act_loss(model, stack_layers, tau, gold)
    return {
        "rcopy": round(acc, 4),
        "pop_rate": diag["stack_pop_rate"],
        "mean_depth": diag["mean_stack_depth"],
        "action_entropy": diag["stack_action_entropy"],
        "gold_input_push": diag["gold_input_push_rate"],
        "gold_mid_noop": diag["gold_mid_noop_rate"],
        "gold_output_pop": diag["gold_output_pop_rate"],
        "probe_act_loss": round(probe, 4),
    }


def _train_gate(model, steps, batch, lr, seed,
                ema_start=EMA_START_DEFAULT, ema_decay=EMA_DECAY_DEFAULT,
                resume=False, ckpt_interval=500):
    """rcopy-only gate training (63 stage-1 protocol verbatim),
    plus 68's mechanisms: teacher forcing (p_tf 1.0 -> 0 over
    steps 0-600), aux action CE (w_act cosine 1.0 -> 0 over steps
    0-1200), entropy floor 0.5 * max(0, 0.5 - H) while tau > 0.5.
    Plus the entropy trajectory the spec mandates: layer-0 action
    entropy sampled every 200 steps. PLUS 76's EMA accumulator:
    from step ema_start onward, after each optimiser step,
    theta_ema <- ema_decay * theta_ema + (1 - ema_decay) * theta
    (initialised to theta at ema_start). Every 200 steps a
    raw-vs-EMA diagnostic snapshot is logged (rcopy, pop, depth,
    entropy, gold split, probe act loss for BOTH weight sets)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    stack_layers = model.stack_mixers()
    counter = model.counter
    losses = []
    task_losses = []
    act_losses = []
    ent_losses = []
    entropy_traj = {}
    frozen_max = 0.0
    floor_active = 0
    floor_eligible = 0
    tf_rates = []
    gold = None
    ema_state = None          # shadow params, from ema_start
    theta_600 = None          # raw params at step 600 (distance ref)
    ema_traj = {}             # step -> {"raw": snap, "ema": snap}
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh.
    # tau / p_tf / w_act are pure functions of step, so continuing
    # the loop from step+1 rebuilds them; the cosine schedule is
    # rebuilt the same way (last_epoch set to S+1; the loaded lr
    # is already the post-step-S value).
    # The EMA shadow rides in extra — without it a resumed run
    # would restart the accumulator from scratch.
    prefix = f"comp76-gate{'-seed' + str(seed) if seed else ''}"
    if ema_start != EMA_START_DEFAULT:
        prefix += f"-ema{ema_start}"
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
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    for step in range(start_step, steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        p_tf = max(0.0, 1.0 - step / 600.0)
        if step < 1200:
            w_act = 0.5 * (1 + math.cos(math.pi * step / 1200.0))
        else:
            w_act = 0.0
        for l in stack_layers:
            l.set_tau(tau)
        counter.set_tau(1.0)
        x, y, mask = _train_batch("rcopy", batch, step, 16)
        if gold is None or gold.shape[1] != x.shape[1]:
            gold = _gold_actions(batch, x.shape[1])
        for l in stack_layers:
            l.teacher_gold = gold
            l.teacher_p = p_tf
        logits = model(x, "rcopy")
        loss_task = masked_ce(logits, y, mask)
        # (b) aux action CE, both stack layers.
        l_act = torch.zeros((), dtype=logits.dtype)
        h_mean = torch.zeros((), dtype=logits.dtype)
        for l in stack_layers:
            cl = l.last_ctrl_logits  # (B,T,3), differentiable
            l_act = l_act + F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1))
            h_mean = h_mean + _ctrl_entropy(cl, tau)
        l_act = l_act / len(stack_layers)
        h_mean = h_mean / len(stack_layers)
        # (c) entropy floor, only while tau > 0.5.
        if tau > 0.5:
            floor_eligible += 1
            l_ent = 0.5 * torch.clamp(0.5 - h_mean, min=0.0)
            if float(h_mean.detach()) < 0.5:
                floor_active += 1
        else:
            l_ent = torch.zeros((), dtype=logits.dtype)
        loss = loss_task + w_act * l_act + l_ent
        opt.zero_grad()
        loss.backward()
        frozen_max = max(frozen_max, _frozen_grad_max(model))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        # --- EMA update (76) ---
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
        losses.append(loss.item())
        task_losses.append(loss_task.item())
        act_losses.append(float(l_act.detach()))
        ent_losses.append(float(l_ent.detach()))
        tf_rates.append(float(stack_layers[0].last_tf_rate))
        if step % 200 == 0:
            entropy_traj[str(step)] = round(
                stack_layers[0].last_action_entropy, 4)
            print(f"step {step} loss {loss.item():.3f} "
                  f"task {loss_task.item():.3f} act {float(l_act):.3f} "
                  f"ent_pen {float(l_ent):.3f} H {float(h_mean):.3f} "
                  f"p_tf {p_tf:.2f} w_act {w_act:.2f} "
                  f"entropy {stack_layers[0].last_action_entropy:.4f}",
                  flush=True)
            # Raw-vs-EMA snapshot (76): eval both weight sets.
            if ema_state is not None:
                raw_state = _snapshot_params(model)
                snap_raw = _diag_snapshot(model, batch, tau)
                _load_params(model, ema_state)
                snap_ema = _diag_snapshot(model, batch, tau)
                _load_params(model, raw_state)
                model.train()
                ema_traj[str(step)] = {"raw": snap_raw, "ema": snap_ema}
                print(f"step {step} EMA-vs-RAW rcopy "
                      f"{snap_ema['rcopy']:.3f}/{snap_raw['rcopy']:.3f} "
                      f"pop {snap_ema['pop_rate']:.3f}/{snap_raw['pop_rate']:.3f} "
                      f"probe {snap_ema['probe_act_loss']:.3f}/"
                      f"{snap_raw['probe_act_loss']:.3f} "
                      f"goldpop {snap_ema['gold_output_pop']:.3f}/"
                      f"{snap_raw['gold_output_pop']:.3f}", flush=True)
    entropy_traj[str(steps)] = round(stack_layers[0].last_action_entropy, 4)
    for l in stack_layers:  # eval runs free-running, no teacher forcing
        l.teacher_gold = None
        l.teacher_p = 0.0
    stats = {
        "final_train_loss_total": checkpoint.mean_last(losses),
        "final_train_loss_act": float(sum(act_losses[-50:]) / len(act_losses[-50:])),
        "final_train_loss_ent_floor": float(sum(ent_losses[-50:]) / len(ent_losses[-50:])),
        "floor_active_frac": (floor_active / floor_eligible
                              if floor_eligible else 0.0),
        "floor_eligible_steps": floor_eligible,
        "mean_tf_rate": float(sum(tf_rates) / len(tf_rates)) if tf_rates else 0.0,
    }
    # Final raw-vs-EMA snapshot at step `steps` (tau 0.1).
    if ema_state is not None:
        raw_state = _snapshot_params(model)
        snap_raw = _diag_snapshot(model, batch, 0.1)
        _load_params(model, ema_state)
        snap_ema = _diag_snapshot(model, batch, 0.1)
        _load_params(model, raw_state)
        model.train()
        ema_traj[str(steps)] = {"raw": snap_raw, "ema": snap_ema}
    stats = {
        "final_train_loss_total": checkpoint.mean_last(losses),
        "final_train_loss_act": float(sum(act_losses[-50:]) / len(act_losses[-50:])),
        "final_train_loss_ent_floor": float(sum(ent_losses[-50:]) / len(ent_losses[-50:])),
        "floor_active_frac": (floor_active / floor_eligible
                              if floor_eligible else 0.0),
        "floor_eligible_steps": floor_eligible,
        "mean_tf_rate": float(sum(tf_rates) / len(tf_rates)) if tf_rates else 0.0,
    }
    ema_info = {"state": ema_state, "theta_600": theta_600,
                "traj": ema_traj}
    return (task_losses, frozen_max, time.time() - t0, entropy_traj,
            stats, ema_info, resumed_from)


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def _save_ckpt_ema(ema_state, seed):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"comp76-gate{'-seed' + str(seed) if seed else ''}-ema.pt"
    torch.save({"state_dict": ema_state, "seed": seed}, path)
    return path


def run_gate(steps, batch, lr, seed,
             ema_start=EMA_START_DEFAULT, ema_decay=EMA_DECAY_DEFAULT,
             resume=False, ckpt_interval=500):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    (losses, frozen_max, secs, entropy_traj, stats,
     ema_info, resumed_from) = _train_gate(
        model, steps, batch, lr, seed, ema_start=ema_start,
        ema_decay=ema_decay, resume=resume, ckpt_interval=ckpt_interval)
    ema_state = ema_info["state"]
    result = {
        "model": "comp76", "candidate": 76, "stage": "gate",
        "stage_task": "rcopy",
        "steps": steps, "batch": batch, "seed": seed, "d": 64, "k_bits": 6,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "resumed_from": resumed_from,
        "final_train_loss_rcopy": checkpoint.mean_last(losses),
        "frozen_grad_max_abs": frozen_max,
        "action_entropy_trajectory": entropy_traj,
        "entropy_at_step_600": entropy_traj.get("600"),
        "teacher_forcing": {"p_tf": "linear 1.0 -> 0 over steps 0-600",
                            "w_act": "cosine 1.0 -> 0 over steps 0-1200",
                            "entropy_floor": "0.5 * max(0, 0.5 - H) while tau > 0.5"},
        "ema": {"decay": ema_decay, "start_step": ema_start},
        "ema_vs_raw_trajectory": ema_info["traj"],
    }
    result.update(stats)
    # EMA-vs-raw weight distances (spec diagnostic: if theta_ema
    # ~= theta_final the decay was too fast and the run is a build
    # check, not a test).
    raw_final = _snapshot_params(model)
    if ema_state is not None:
        result["ema_dist_to_raw_final"] = round(
            _param_l2(ema_state, raw_final), 4)
        if ema_info["theta_600"] is not None:
            result["ema_dist_to_theta_600"] = round(
                _param_l2(ema_state, ema_info["theta_600"]), 4)
            result["raw_final_dist_to_theta_600"] = round(
                _param_l2(raw_final, ema_info["theta_600"]), 4)
    else:
        result["ema_dist_to_raw_final"] = 0.0
    # Final eval on the EMA weights (primary), then on the raw
    # weights (comparison). _stack_diag / _eval_task leave the
    # model in eval mode; restore train mode between swaps.
    stack_layers = model.stack_mixers()
    gold = _gold_actions(batch, 64)
    if ema_state is not None:
        _load_params(model, ema_state)
    acc, ev_loss = _eval_task(model, "rcopy", batch)
    result["heldout_accuracy_rcopy"] = acc
    result["eval_loss_rcopy"] = ev_loss
    result.update(_stack_diag(model, batch))
    result["probe_act_loss_at_2000"] = round(
        _probe_act_loss(model, stack_layers, 0.1, gold), 4)
    if ema_state is not None:
        _load_params(model, raw_final)
        model.train()
        acc_r, ev_loss_r = _eval_task(model, "rcopy", batch)
        result["heldout_accuracy_rcopy_raw"] = acc_r
        result["eval_loss_rcopy_raw"] = ev_loss_r
        diag_r = _stack_diag(model, batch)
        for k, v in diag_r.items():
            result[k + "_raw"] = v
        result["probe_act_loss_at_2000_raw"] = round(
            _probe_act_loss(model, stack_layers, 0.1, gold), 4)
    rcopy_pct = acc * 100
    probe2000 = result["probe_act_loss_at_2000"]
    result["gate_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and result["stack_pop_rate"] * 100 >= 10.0
                   and result["mean_stack_depth"] >= 2.0
                   and probe2000 is not None and probe2000 <= 0.30)
        else "FAIL")
    # Mechanism check (spec): the EMA gold split must be closer to
    # the gold schedule than the raw split on this seed — output
    # pop >= 40% on EMA and above the raw output pop.
    if ema_state is not None and "gold_output_pop_rate_raw" in result:
        result["ema_split_closer_to_gold"] = bool(
            result["gold_output_pop_rate"] >= 0.40
            and result["gold_output_pop_rate"]
            > result["gold_output_pop_rate_raw"])
    # No-op-trap / drift diagnostics on the EMA weights (2000-step
    # gate only), same bars as 68/70.
    if steps == 2000:
        ent600 = entropy_traj.get("600")
        result["trap_diagnostic_pass"] = bool(
            ent600 is not None and ent600 >= 0.5
            and result["gold_input_push_rate"] >= 0.5
            and result["gold_output_pop_rate"] >= 0.5)
        result["drift_diagnostic_pass"] = bool(
            ent600 is not None and ent600 >= 0.5
            and result["gold_input_push_rate"] >= 0.5
            and result["gold_mid_noop_rate"] >= 0.8
            and result["gold_output_pop_rate"] >= 0.4
            and probe2000 is not None and probe2000 <= 0.30)
    if steps == 200:
        # 76 smoke criteria (spec): finite loss, rcopy > 6.25%
        # (chance floor), and ||theta_ema - theta|| > 0.
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.0625
              and result["ema_dist_to_raw_final"] > 0.0)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_6.25pct"] = bool(acc > 0.0625)
        result["smoke_ema_alive"] = bool(
            result["ema_dist_to_raw_final"] > 0.0)
    if steps == 2000 and result["gate_bar"] == "PASS" and ema_state is not None:
        _save_ckpt_ema(ema_state, seed)
        result["checkpoint"] = (
            f"checkpoints/comp76-gate{'-seed' + str(seed) if seed else ''}-ema.pt"
            " (local only, EMA weights)")
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if ema_start != EMA_START_DEFAULT:
        suffix += f"-ema{ema_start}"
    return _write(RESULTS / f"torch-comp76-gate-rcopy{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema-start", type=int, default=EMA_START_DEFAULT)
    ap.add_argument("--ema-decay", type=float, default=EMA_DECAY_DEFAULT)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run_gate(args.steps, args.batch, args.lr, args.seed,
             ema_start=args.ema_start, ema_decay=args.ema_decay,
             resume=args.resume, ckpt_interval=args.ckpt_interval)
