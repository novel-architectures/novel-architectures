"""Train + evaluate candidate 73 (TRM-RGT) on switch / MQAR.

Host is trm_attn exactly; the only new machinery is the rule gate at
the read-out (trm_rgt.py). Loss is masked NLL on the log-mixed
distribution = CE on the mixed answer distribution.

Switch headline (2000 steps, AdamW lr 2e-3, seeds 0 AND 1 — both,
trm_attn is 42.1/82.4/82.2 across seeds so a single-seed win proves
nothing): overall switch >= 80% on BOTH seeds, part-2 >= 75% AND
part-1 >= 80% on both seeds, gate-split clean on both (mean g at
pre-flip query positions 17-20 <= 0.2 AND mean g at post-flip
positions 22-25 >= 0.8, step between 20 and 22), gate-forced
ablations moving >= 30 pts on both seeds (g=0 drops part 2, g=1
drops part 1). MQAR guard: MQAR >= 80% at 2000 steps, seed 0, gate
mean on MQAR eval rows < 0.2.

Verdict rule (spec): all headline legs on both seeds + gate-split
clean on both + both ablations >= 30 pts = PASS. Headline passes
but gate-split or an ablation fails = KILLED as a mechanism. One
seed passes = WEAKENED PASS. MQAR guard failing = KILLED.

Smoke (200 steps, switch, seed 0): build check only — finite loss,
gate alive (mean g strictly between 0.01 and 0.99 on eval rows, not
saturated to a constant), and a unit check that g = 1 recovers v+1
on a synthetic distribution (the roll is correct by construction,
not by training). Switch accuracy at 200 steps is expected ~chance
and is NOT barred.

Usage:
  python3 train_trm_rgt.py --task switch --steps 5 --seed 0    (dry run)
  python3 train_trm_rgt.py --task switch --steps 200 --seed 0  (smoke)
  python3 train_trm_rgt.py --task switch --steps 2000 --seed 0 (headline s0)
  python3 train_trm_rgt.py --task switch --steps 2000 --seed 1 (headline s1)
  python3 train_trm_rgt.py --task mqar --steps 2000 --seed 0   (MQAR guard)

Writes ../results/torch-trm_rgt-<task>[-sN][-seedN].json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from tasks import get_batch
from trm_rgt import TRMRGTModel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

DEFAULT_STEPS = {"switch": 2000, "mqar": 2000}


def masked_nll(logp, y, mask):
    loss = F.nll_loss(logp.reshape(-1, logp.size(-1)), y.reshape(-1),
                      reduction="none").reshape(y.shape)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def masked_acc(logp, y, mask):
    pred = logp.argmax(-1)
    return float(((pred == y).float() * mask).sum()
                 / mask.sum().clamp(min=1))


def _eval_switch(model, batch, n_batches=10):
    """Held-out switch: overall + part-1/part-2 split + gate profile."""
    model.eval()
    model.gate_force = None
    accs, p1s, p2s, losses = [], [], [], []
    gate_by_pos = {p: [] for p in range(17, 26)}
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("switch", batch, seed=90000 + i)
            logp = model(x)
            losses.append(masked_nll(logp, y, mask).item())
            accs.append(masked_acc(logp, y, mask))
            m1 = mask.clone()
            m1[:, 22:] = 0  # pre-flip queries 17-20
            m2 = mask.clone()
            m2[:, :22] = 0  # post-flip queries 22-25
            p1s.append(masked_acc(logp, y, m1))
            p2s.append(masked_acc(logp, y, m2))
            g = model.last_gate.squeeze(-1)  # (B, T)
            for p in range(17, 26):
                gate_by_pos[p].append(float(g[:, p].mean()))
    return {
        "acc": float(sum(accs) / len(accs)),
        "part1_acc": float(sum(p1s) / len(p1s)),
        "part2_acc": float(sum(p2s) / len(p2s)),
        "eval_loss": float(sum(losses) / len(losses)),
        "gate_mean_by_pos": {str(p): float(sum(v) / len(v))
                             for p, v in gate_by_pos.items()},
        "gate_pre_mean": float(sum(sum(gate_by_pos[p]) / len(gate_by_pos[p])
                                   for p in range(17, 21)) / 4),
        "gate_post_mean": float(sum(sum(gate_by_pos[p]) / len(gate_by_pos[p])
                                    for p in range(22, 26)) / 4),
    }


def _eval_switch_ablations(model, batch, n_batches=10):
    """Gate-forced ablations on the same trained weights, eval only."""
    out = {}
    for force, label in ((0.0, "gate0"), (1.0, "gate1")):
        model.eval()
        model.gate_force = force
        p1s, p2s, accs = [], [], []
        with torch.inference_mode():
            for i in range(n_batches):
                x, y, mask = get_batch("switch", batch, seed=90000 + i)
                logp = model(x)
                accs.append(masked_acc(logp, y, mask))
                m1 = mask.clone()
                m1[:, 22:] = 0
                m2 = mask.clone()
                m2[:, :22] = 0
                p1s.append(masked_acc(logp, y, m1))
                p2s.append(masked_acc(logp, y, m2))
        out[f"{label}_acc"] = float(sum(accs) / len(accs))
        out[f"{label}_part1_acc"] = float(sum(p1s) / len(p1s))
        out[f"{label}_part2_acc"] = float(sum(p2s) / len(p2s))
    model.gate_force = None
    return out


def _eval_mqar(model, batch, n_batches=10):
    model.eval()
    model.gate_force = None
    accs, losses, gs = [], [], []
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i)
            logp = model(x)
            losses.append(masked_nll(logp, y, mask).item())
            accs.append(masked_acc(logp, y, mask))
            g = model.last_gate.squeeze(-1)
            gs.append(float((g * mask).sum() / mask.sum()))
    return {
        "acc": float(sum(accs) / len(accs)),
        "eval_loss": float(sum(losses) / len(losses)),
        "gate_mean_mqar": float(sum(gs) / len(gs)),
    }


def _roll_unit_check(model, batch):
    """g=1 must recover v+1: argmax under gate_force=1 equals
    (argmax under gate_force=0 + 1) mod 62 wherever the gate-0
    argmax is a real answer token (< 62). Construction check, not
    training — proves the roll, not the gate."""
    model.eval()
    x, y, mask = get_batch("switch", batch, seed=90000)
    with torch.inference_mode():
        model.gate_force = 0.0
        a0 = model(x).argmax(-1)
        model.gate_force = 1.0
        a1 = model(x).argmax(-1)
    model.gate_force = None
    m = mask.bool() & (a0 < 62)
    ok = ((a1[m] == (a0[m] + 1) % 62).float().mean().item()
          if int(m.sum()) else 0.0)
    return float(ok)


def run(task, steps, batch, lr, seed):
    torch.manual_seed(seed)
    model = TRMRGTModel(vocab=64, d=64)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=torch.cuda.is_available())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    losses = []
    t0 = time.time()
    for step in range(steps):
        x, y, mask = get_batch(task, batch, seed=1000 + step)
        logp = model(x)
        loss = masked_nll(logp, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss_{task} {loss.item():.3f}", flush=True)
    secs = time.time() - t0
    result = {
        "model": "trm_rgt", "candidate": 73, "task": task,
        "steps": steps, "batch": batch, "seed": seed, "d": 64,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
    }
    if task == "switch":
        ev = _eval_switch(model, batch)
        result["heldout_accuracy"] = ev["acc"]
        result["eval_loss"] = ev["eval_loss"]
        result["part1_acc"] = ev["part1_acc"]
        result["part2_acc"] = ev["part2_acc"]
        result["gate_mean_by_pos"] = ev["gate_mean_by_pos"]
        result["gate_pre_mean"] = ev["gate_pre_mean"]
        result["gate_post_mean"] = ev["gate_post_mean"]
        result["gate_mean_all"] = float(
            sum(ev["gate_mean_by_pos"].values()) / 9)
        abl = _eval_switch_ablations(model, batch)
        result.update(abl)
        result["ablation_gate0_part2_drop_pts"] = round(
            (ev["part2_acc"] - abl["gate0_part2_acc"]) * 100, 1)
        result["ablation_gate1_part1_drop_pts"] = round(
            (ev["part1_acc"] - abl["gate1_part1_acc"]) * 100, 1)
        if steps == 200:
            roll_ok = _roll_unit_check(model, batch)
            result["roll_unit_check"] = roll_ok
            alive = 0.01 < result["gate_mean_all"] < 0.99
            result["smoke_pass"] = bool(
                math.isfinite(result["final_train_loss"]) and alive
                and roll_ok > 0.99)
            result["smoke_gate_alive"] = bool(alive)
            result["smoke_roll_unit_check_gt_99"] = bool(roll_ok > 0.99)
        if steps == 2000:
            split_ok = (ev["gate_pre_mean"] <= 0.2
                        and ev["gate_post_mean"] >= 0.8)
            result["gate_split_clean"] = bool(split_ok)
            result["switch_ge_80"] = bool(ev["acc"] >= 0.80)
            result["part1_ge_80"] = bool(ev["part1_acc"] >= 0.80)
            result["part2_ge_75"] = bool(ev["part2_acc"] >= 0.75)
            result["ablation_gate0_moves_ge_30"] = bool(
                result["ablation_gate0_part2_drop_pts"] >= 30)
            result["ablation_gate1_moves_ge_30"] = bool(
                result["ablation_gate1_part1_drop_pts"] >= 30)
            result["headline_pass"] = bool(
                result["switch_ge_80"] and result["part1_ge_80"]
                and result["part2_ge_75"])
            result["mechanism_pass"] = bool(
                split_ok and result["ablation_gate0_moves_ge_30"]
                and result["ablation_gate1_moves_ge_30"])
    else:  # mqar guard
        ev = _eval_mqar(model, batch)
        result["heldout_accuracy"] = ev["acc"]
        result["eval_loss"] = ev["eval_loss"]
        result["gate_mean_mqar"] = ev["gate_mean_mqar"]
        if steps == 2000:
            result["mqar_guard_ge_80"] = bool(ev["acc"] >= 0.80)
            result["gate_stays_off_mqar"] = bool(ev["gate_mean_mqar"] < 0.2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if steps == DEFAULT_STEPS[task] else f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-trm_rgt-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["switch", "mqar"], default="switch")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, args.steps, args.batch, args.lr, args.seed)
