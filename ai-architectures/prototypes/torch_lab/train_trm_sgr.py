"""Train + evaluate candidate 69 (Surprise-Gated Latent Reset TRM,
matrix 21).

Host trm_attn exactly ([TRMLayer r=3, attn], ~108k) plus the SGR
layer and an aux head Linear(d, vocab) (4,160 params), ~112k total.
After 1 recursion iteration an aux head reads per-position
next-token surprise; the change point is the surprise argmax over
the query region; the latent resets to zero past it; 2 more
iterations rebuild it (total 3 = control's R, no compute confound).
Loss = task loss + 0.1 * aux next-token CE (mean over all
positions). AdamW lr 2e-3, 2000 steps, seed 0 AND seed 1.

Falsifier: switch overall >= 80% on BOTH seeds; part-2 >= 75%
AND part-1 >= 80% both seeds; change-point hit rate >= 80%
(detected c within +/-1 of the gold flip position) both seeds;
reset-disabled ablation (same weights, reset off, eval only)
within +/-5 pts of the same-seed trm_attn control (42.1% seed 0
/ 82.4% seed 1); MQAR guard >= 80% at 2000 steps, seed 0
(trm_attn: 86.5%).

Smoke: switch, 200 steps. Criteria: finite loss, detector hit
rate >= 30% (chance over the 9-position query region ~= 11%),
surprise margin > 0. If the hit rate is at chance, stop: the aux
head is not finding the flip — fix the aux weight, do not burn
the headline.

Usage:
  python3 train_trm_sgr.py --task switch --steps 200    (smoke)
  python3 train_trm_sgr.py --task switch --steps 2000   (headline seed 0)
  python3 train_trm_sgr.py --task switch --steps 2000 --seed 1
  python3 train_trm_sgr.py --task mqar --steps 2000     (MQAR guard, seed 0)

Writes ../results/torch-trm_sgr-<task>[-sN][-seedN].json.
Checkpoints (local only, NOT synced) live in
../checkpoints/trm_sgr-<task>[-seedN].pt.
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
from train import masked_acc, masked_ce
from trm_sgr import SGRModel

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

AUX_WEIGHT = 0.1
N_PAIRS = 8


def _eval(model, task, batch, n_batches=10, no_reset=False):
    """Held-out eval on fresh batches (seeds 90000+i, as train.py).
    Returns overall acc, eval loss, and (switch only) part-1 acc,
    part-2 acc, change-point hit rate, surprise margin, z_delta."""
    sgr = model.sgr
    sgr.no_reset = no_reset
    model.eval()
    accs, losses = [], []
    p1_accs, p2_accs, hits, margins, zds = [], [], [], [], []
    c_hist = {}
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            zds.append(sgr.last_z_delta)
            if task == "switch":
                flip_pos = (x == 62).nonzero(as_tuple=True)[1]
                flip = int(flip_pos[0])
                pos = torch.arange(x.shape[1]).unsqueeze(0)
                m1 = mask * (pos < flip).float()
                m2 = mask * (pos > flip).float()
                p1_accs.append(masked_acc(logits, y, m1))
                p2_accs.append(masked_acc(logits, y, m2))
                c = sgr.last_change_point
                if c is not None:
                    hits.append(float(
                        ((c - flip).abs() <= 1).float().mean()))
                    for v in c.tolist():
                        c_hist[str(v)] = c_hist.get(str(v), 0) + 1
                margins.append(sgr.last_surprise_margin)
    sgr.no_reset = False
    out = {
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "eval_loss": float(sum(losses) / len(losses)),
        "z_delta": float(sum(zds) / len(zds)),
    }
    if task == "switch":
        out["switch_part1_accuracy"] = float(sum(p1_accs) / len(p1_accs))
        out["switch_part2_accuracy"] = float(sum(p2_accs) / len(p2_accs))
        out["changepoint_hit_rate"] = float(sum(hits) / len(hits))
        out["surprise_margin"] = float(sum(margins) / len(margins))
        out["changepoint_histogram"] = c_hist
    return out


def run(task, steps, batch, lr, seed, aux_weight=AUX_WEIGHT):
    torch.manual_seed(seed)
    vocab = 64
    model = SGRModel(vocab, d=64)
    model.sgr.query_start = 2 * N_PAIRS + 1  # 17, both tasks
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses, aux_losses = [], []
    for step in range(steps):
        x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss_task = masked_ce(logits, y, mask)
        aux = model.sgr.last_aux_loss
        loss_aux = aux if aux is not None else torch.zeros((), dtype=logits.dtype)
        loss = loss_task + aux_weight * loss_aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss_task.item())
        aux_losses.append(float(loss_aux.detach()))
        if step % 200 == 0:
            print(f"step {step} loss_task {loss_task.item():.3f} "
                  f"aux {float(loss_aux.detach()):.3f} "
                  f"margin {model.sgr.last_surprise_margin:.3f}",
                  flush=True)
    secs = time.time() - t0
    result = {
        "model": "trm_sgr", "candidate": 69, "task": task,
        "steps": steps, "batch": batch, "seed": seed, "d": 64,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "aux_weight": aux_weight,
        "query_start": 2 * N_PAIRS + 1,
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "final_train_loss_aux": float(sum(aux_losses[-50:]) / len(aux_losses[-50:])),
    }
    result.update(_eval(model, task, batch))
    if task == "switch":
        # Reset-disabled ablation: same trained weights, reset off.
        abl = _eval(model, task, batch, no_reset=True)
        result["ablation_no_reset_accuracy"] = abl["heldout_accuracy"]
        result["ablation_no_reset_part1"] = abl["switch_part1_accuracy"]
        result["ablation_no_reset_part2"] = abl["switch_part2_accuracy"]
    if steps == 200 and task == "switch":
        hit = result["changepoint_hit_rate"]
        marg = result["surprise_margin"]
        ok = (math.isfinite(result["final_train_loss"])
              and hit >= 0.30 and marg > 0)
        result["smoke_pass"] = bool(ok)
        result["smoke_hit_rate_ge_30pct"] = bool(hit >= 0.30)
        result["smoke_margin_gt_0"] = bool(marg > 0)
    if steps == 2000:
        CKPT.mkdir(parents=True, exist_ok=True)
        path = CKPT / f"trm_sgr-{task}{'-seed' + str(seed) if seed else ''}.pt"
        torch.save({"state_dict": model.state_dict(), "seed": seed}, path)
        result["checkpoint"] = str(path) + " (local only)"
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if aux_weight != AUX_WEIGHT:
        suffix += f"-aux{aux_weight}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"torch-trm_sgr-{task}{suffix}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["switch", "mqar"], default="switch")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux-weight", type=float, default=AUX_WEIGHT)
    args = ap.parse_args()
    run(args.task, args.steps, args.batch, args.lr, args.seed,
        aux_weight=args.aux_weight)
