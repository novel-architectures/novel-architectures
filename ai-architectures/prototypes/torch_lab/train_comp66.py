"""Train + evaluate candidate 66 (36's Stack, Ported Faithfully,
matrix 20).

comp66.Comp66Model = comp59.Comp59Model with ONE change: the rcopy
head is Linear(d, 16) instead of Linear(d, 64), the width 36
actually trained with. Construction order is identical, so the
stack column's seed-0 init is identical to 63's failing init.

Gate FIRST (this file): the stack column alone, 63's stage-1
protocol verbatim (rcopy-only, freeze others, frozen_grad_max
check), 2000 steps seed 0. Bars: rcopy >= 90% AND pop >= 10% AND
mean depth >= 2.0. Seed-0 fail -> seed-1 gate (same protocol);
both fail = KILLED as a port, do NOT proceed to joint.

The joint headline (59's falsifier verbatim) lives in a follow-up
once the gate passes — it reuses train_comp59's joint trainer with
Comp66Model swapped in.

Smoke: gate smoke, 200 steps. Criteria: finite loss, rcopy >
6.3% and pop > 0.6% at 200 steps, entropy still high (the
controller must NOT have committed to no-op by step 200 — if
entropy is already ~0.01 at 200 steps with loss stuck, stop: the
trap fired again, go straight to the seed-1 gate).

Mandatory diagnostics (spec): action-entropy trajectory over
training plus push/pop rates split by phase — input window (first
16 positions) vs filler/cue vs output window (last 16) — plus
per-layer push/pop rates and depths.

Usage:
  python3 train_comp66.py --steps 200     (gate smoke)
  python3 train_comp66.py --steps 2000    (gate headline, seed 0)
  python3 train_comp66.py --steps 2000 --seed 1   (seed-1 gate, only if seed 0 fails)

Writes ../results/torch-comp66-gate-rcopy[-sN][-seedN].json.
Checkpoints (local only, NOT synced to the repo) live in
../checkpoints/comp66-gate[-seedN].pt, saved only on a gate pass.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp66 import Comp66Model
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce
from train_comp59 import _eval_task, _train_batch

ROOT = Path(__file__).resolve().parent.parent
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
    return out


def _save_ckpt(model, seed):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"comp66-gate{'-seed' + str(seed) if seed else ''}.pt"
    torch.save({"state_dict": model.state_dict(), "seed": seed}, path)
    return path


def _fresh_model(seed):
    torch.manual_seed(seed)
    return Comp66Model(d=64, k=6, key_dim=16, val_dim=16,
                       max_depth=32, push_dim=16)


def _train_gate(model, steps, batch, lr, seed):
    """rcopy-only gate training (63 stage-1 protocol verbatim),
    plus the entropy trajectory the spec mandates: layer-0 action
    entropy sampled every 200 steps."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    stack_layers = model.stack_mixers()
    counter = model.counter
    losses = []
    entropy_traj = {}
    frozen_max = 0.0
    t0 = time.time()
    for step in range(steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in stack_layers:
            l.set_tau(tau)
        counter.set_tau(1.0)
        x, y, mask = _train_batch("rcopy", batch, step, 16)
        logits = model(x, "rcopy")
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        frozen_max = max(frozen_max, _frozen_grad_max(model))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 200 == 0:
            entropy_traj[str(step)] = round(
                stack_layers[0].last_action_entropy, 4)
            print(f"step {step} loss_rcopy {loss.item():.3f} "
                  f"entropy {stack_layers[0].last_action_entropy:.4f}",
                  flush=True)
    entropy_traj[str(steps)] = round(stack_layers[0].last_action_entropy, 4)
    return losses, frozen_max, time.time() - t0, entropy_traj


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_gate(steps, batch, lr, seed):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    losses, frozen_max, secs, entropy_traj = _train_gate(
        model, steps, batch, lr, seed)
    result = {
        "model": "comp66", "candidate": 66, "stage": "gate",
        "stage_task": "rcopy",
        "steps": steps, "batch": batch, "seed": seed, "d": 64, "k_bits": 6,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "final_train_loss_rcopy": float(sum(losses[-50:]) / len(losses[-50:])),
        "frozen_grad_max_abs": frozen_max,
        "action_entropy_trajectory": entropy_traj,
    }
    acc, ev_loss = _eval_task(model, "rcopy", batch)
    result["heldout_accuracy_rcopy"] = acc
    result["eval_loss_rcopy"] = ev_loss
    result.update(_stack_diag(model, batch))
    rcopy_pct = acc * 100
    result["gate_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and result["stack_pop_rate"] * 100 >= 10.0
                   and result["mean_stack_depth"] >= 2.0) else "FAIL")
    if steps == 200:
        ent = result["stack_action_entropy"]
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.063 and result["stack_pop_rate"] > 0.006
              and ent > 0.05)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_6.3pct"] = bool(acc > 0.063)
        result["smoke_pop_gt_0.6pct"] = bool(result["stack_pop_rate"] > 0.006)
        result["smoke_entropy_not_collapsed"] = bool(ent > 0.05)
    if steps == 2000 and result["gate_bar"] == "PASS":
        _save_ckpt(model, seed)
        result["checkpoint"] = (
            f"checkpoints/comp66-gate{'-seed' + str(seed) if seed else ''}.pt"
            " (local only)")
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    return _write(RESULTS / f"torch-comp66-gate-rcopy{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_gate(args.steps, args.batch, args.lr, args.seed)
