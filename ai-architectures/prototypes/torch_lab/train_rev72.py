"""Train + evaluate candidate 72's reversal column alone (the gate).

63's stage-1 protocol verbatim, minus everything stack-shaped:
rcopy-only, AdamW lr 2e-3, cosine schedule, batch 64, seeds 0 AND 1
(the falsifier needs both seeds measured — do not stop after seed 0).
No tau anneal: there is no controller, nothing to anneal.

Gate (2000 steps): rcopy >= 90% AND anti-diagonal mass >= 50% AND
argmax(B) within +/-1 of s = 63, on BOTH seeds. One seed passing =
WEAKENED PASS at best, joint from the passing seed; both failing =
KILLED as a reversal device, no joint.

Smoke (200 steps): finite loss, rcopy > 6.3% (above the 6.25%
chance floor — 66's smoke floor, kept), anti-diagonal mass > 6.25%
(above uniform-over-inputs chance — the bias is learning). If mass
is at chance at 200 steps, stop: the bias is not moving and the
gate should not burn.

Anti-diagonal mass: mean attention weight on the correct input
position i = 63 - j at each output position j in 48..63, averaged
over output positions, batch, and 10 held-out batches (seeds
90000+i). Chance reference: uniform attention over the 16 input
positions puts 1/16 = 6.25% on the correct one.

Usage:
  python3 train_rev72.py --steps 5 --seed 0      (dry run)
  python3 train_rev72.py --steps 200 --seed 0    (smoke)
  python3 train_rev72.py --steps 2000 --seed 0   (gate seed 0)
  python3 train_rev72.py --steps 2000 --seed 1   (gate seed 1)

Writes ../../../../results/torch-rev72-gate-rcopy[-sN][-seedN].json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from rev72 import Rev72Model
from tasks import get_batch
from train import masked_acc, masked_ce
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

OUT_LO, OUT_HI = 48, 64  # rcopy output positions j in 48..63


def _train_batch(batch, step):
    return get_batch("rcopy", batch, seed=1000 + step)


def _eval_rcopy(model, batch, n_batches=10):
    """Held-out rcopy accuracy (seeds 90000+i, same as 59/63)."""
    model.eval()
    accs, losses = [], []
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            logits = model(x)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses))


def _antidiag_diag(model, batch, n_batches=10):
    """Anti-diagonal mass + B profile on held-out rcopy batches."""
    model.eval()
    masses, other_masses = [], []
    with torch.inference_mode():
        for i in range(n_batches):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            _ = model(x)
            w = model.block.mixer.last_attn_weights  # (B, T, T)
            bsz = w.size(0)
            correct, other = [], []
            for j in range(OUT_LO, OUT_HI):
                correct.append(w[:, j, 63 - j])
                others = [w[:, j, k] for k in range(16) if k != 63 - j]
                other.append(torch.stack(others, dim=-1).mean(dim=-1))
            masses.append(torch.stack(correct, dim=-1).mean().item())
            other_masses.append(torch.stack(other, dim=-1).mean().item())
    b = model.bias_table()
    top = torch.topk(b, 5)
    return {
        "antidiag_mass": float(sum(masses) / len(masses)),
        "antidiag_mass_other_input_positions": float(
            sum(other_masses) / len(other_masses)),
        "bias_argmax_s": int(torch.argmax(b).item()),
        "bias_at_63": float(b[63].item()),
        "bias_mean_abs": float(b.abs().mean().item()),
        "bias_top5_s": [int(v) for v in top.indices.tolist()],
        "bias_top5_values": [round(float(v), 3) for v in top.values.tolist()],
    }


def run(steps, batch, lr, seed, resume=False, ckpt_interval=1000):
    torch.manual_seed(seed)
    model = Rev72Model(vocab=16, d=64)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=torch.cuda.is_available())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    losses = []
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh. The
    # cosine schedule is rebuilt from the restored step, not from 0:
    # by setting last_epoch to S+1 (the loaded lr is already the
    # post-step-S value).
    prefix = f"rev72-gate{'-seed' + str(seed) if seed else ''}"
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
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    for step in range(start_step, steps):
        x, y, mask = _train_batch(batch, step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(prefix, model, opt, step, ckpt_interval,
                                 extra={"rng": torch.get_rng_state(), "total_steps": steps})
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss_rcopy {loss.item():.3f}", flush=True)
    secs = time.time() - t0
    acc, ev_loss = _eval_rcopy(model, batch)
    result = {
        "model": "rev72", "candidate": 72, "stage": "gate",
        "stage_task": "rcopy", "steps": steps, "batch": batch,
        "seed": seed, "d": 64, "vocab": 16,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "resumed_from": resumed_from,
        "final_train_loss_rcopy": checkpoint.mean_last(losses),
        "heldout_accuracy_rcopy": acc,
        "eval_loss_rcopy": ev_loss,
    }
    result.update(_antidiag_diag(model, batch))
    rcopy_pct = acc * 100
    mass_pct = result["antidiag_mass"] * 100
    argmax_ok = abs(result["bias_argmax_s"] - 63) <= 1
    if steps == 200:
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.063 and result["antidiag_mass"] > 0.0625)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_chance"] = bool(acc > 0.063)
        result["smoke_mass_gt_chance"] = bool(
            result["antidiag_mass"] > 0.0625)
    if steps == 2000:
        result["gate_bar"] = (
            "PASS" if (rcopy_pct >= 90.0 and mass_pct >= 50.0 and argmax_ok)
            else "FAIL")
        result["gate_rcopy_ge_90"] = bool(rcopy_pct >= 90.0)
        result["gate_mass_ge_50"] = bool(mass_pct >= 50.0)
        result["gate_bias_argmax_within_1_of_63"] = bool(argmax_ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if steps == 2000 else f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-rev72-gate-rcopy{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=1000)
    args = ap.parse_args()
    run(args.steps, args.batch, args.lr, args.seed,
        resume=args.resume, ckpt_interval=args.ckpt_interval)
