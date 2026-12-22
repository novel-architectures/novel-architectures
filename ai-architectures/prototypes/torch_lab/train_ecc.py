"""Train + evaluate candidate 38 (Emergent Counter: curriculum + bottleneck).

Usage:
  python3 train_ecc.py --smoke
      (smoke test: parity len 4 only, 200 steps, bottleneck on, task
      loss only — runs BOTH head delays so the final-token trap in
      ecc.py's header is demonstrated, not just asserted)
  python3 train_ecc.py
      (headline: length curriculum 4 -> 8 -> 16 -> 32, advance at
      >95% held-out accuracy, max 1000 steps per length, 4000 total)
  python3 train_ecc.py --head-mode residual
      (bottleneck ablation: same curriculum, 36's residual readout)
  python3 train_ecc.py --no-curriculum
      (curriculum ablation: same bottleneck, fixed training len 16)

Same LR / optimizer / steps as the flat transformer runs in train.py
and candidate 36's train_scm.py, so the comparison is clean. Task
loss ONLY — no aux counter supervision anywhere (that is the point).

Writes ai-architectures/results/torch-ecc-parity[-smoke].json with the
same core fields as train_scm.py plus the curriculum trace (per-length
steps, the step each length cleared at, where it stalled) and the
falsifier verdicts from candidate 38's spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from ecc import ECCModel
from scm import SCMLayer
from tasks import VOCAB, batch_parity
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

CURRICULUM = [4, 8, 16, 32]
ADVANCE_ACC = 0.95
MAX_STEPS_PER_LEN = 1000
TOTAL_CAP = 4000
EVAL_EVERY = 100
EVAL_STRINGS = 200  # held-out strings per curriculum check


def build_ecc(vocab, d=64, max_depth=32, push_dim=16, head_delay=1,
              head_mode="bottleneck"):
    return ECCModel(vocab, d=d, max_depth=max_depth, push_dim=push_dim,
                    head_delay=head_delay, head_mode=head_mode)


def ecc_layers(model):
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


def _train_steps(model, layers, length, steps, batch, lr, step_offset,
                 total_steps, seed_base=1000):
    """Train `steps` steps at one curriculum length. Returns (losses,
    entropy trajectory) and the number of steps actually run."""
    opt = _train_steps.opt
    sched = _train_steps.sched
    losses = []
    ent_traj = []
    for step in range(steps):
        gstep = step_offset + step
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * gstep / total_steps))
        for l in layers:
            l.set_tau(tau)
        x, y, mask = batch_parity(batch, length=length, seed=seed_base + gstep)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            ent_traj.append(sum(l.last_action_entropy for l in layers) / len(layers))
    return losses, ent_traj


def run_smoke(batch=64, seed=0, d=64, lr=2e-3, steps=200, length=4):
    """Smoke test per the spec: parity, 200 steps, len 4 only,
    bottleneck on, task loss only. Runs both head delays so the
    final-token trap is demonstrated."""
    torch.manual_seed(seed)
    out = {}
    for delay in (1, 0):
        model = build_ecc(VOCAB["parity"], d=d, head_delay=delay)
        layers = ecc_layers(model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=steps, eta_min=lr * 0.1)
        _train_steps.opt = opt
        _train_steps.sched = sched
        t0 = time.time()
        losses, ent_traj = _train_steps(model, layers, length, steps, batch,
                                        lr, 0, steps)
        acc = _eval_parity(model, layers, batch, length)
        # Counter trajectory on one held-out string (len 8): does c1
        # flip by ~1 at each 1-token?
        with torch.no_grad():
            x, y, mask = batch_parity(8, length=8, seed=99999)
            for l in layers:
                l.set_tau(0.1)
                l.set_ablate()
            model.eval()
            _ = model(x)
            traj = [round(v, 2) for v in layers[-1].last_c1_traj]
            inputs = [int(v) for v in x[0, :8].tolist()]
        out[f"delay{delay}"] = {
            "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
            "eval_acc_len4": acc,
            "counter_traj_c1": traj,
            "counter_traj_inputs": inputs,
            "late_action_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"delay={delay} loss={out[f'delay{delay}']['final_train_loss']:.3f} "
              f"acc_len4={acc:.3f} traj={traj} inputs={inputs}")
    result = {
        "model": "ecc",
        "task": "parity",
        "mode": "smoke",
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "train_len": length,
        "params": build_ecc(VOCAB["parity"], d=d).n_params(),
        "head_delay_variants": out,
        "falsifier_smoke": (
            "PASS" if out["delay1"]["eval_acc_len4"] > 0.55
            and math.isfinite(out["delay1"]["final_train_loss"])
            else "FAIL-STARVED" if out["delay1"]["final_train_loss"] > 0.68
            else "FAIL-CHANCE"),
        "falsifier_delay_trap": (
            "CONFIRMED" if out["delay0"]["eval_acc_len4"] <= 0.55
            and out["delay1"]["eval_acc_len4"] > 0.55 else "NOT-SHOWN"),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-ecc-parity-smoke.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_curriculum(batch=64, seed=0, d=64, lr=2e-3, head_mode="bottleneck",
                   curriculum=True, train_len=16):
    """Headline: length curriculum, advance at >95% held-out accuracy.
    --no-curriculum fixes the training length instead (ablation)."""
    torch.manual_seed(seed)
    lengths = CURRICULUM if curriculum else [train_len]
    model = build_ecc(VOCAB["parity"], d=d, head_mode=head_mode)
    layers = ecc_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=TOTAL_CAP, eta_min=lr * 0.1)
    _train_steps.opt = opt
    _train_steps.sched = sched
    t0 = time.time()
    all_losses, ent_traj = [], []
    trace = {}
    gstep = 0
    stalled_at = None
    for L in lengths:
        steps_here = 0
        cleared_at = None
        while steps_here < MAX_STEPS_PER_LEN and gstep < TOTAL_CAP:
            chunk = min(EVAL_EVERY, MAX_STEPS_PER_LEN - steps_here,
                        TOTAL_CAP - gstep)
            losses, ents = _train_steps(model, layers, L, chunk, batch, lr,
                                        gstep, TOTAL_CAP)
            all_losses.extend(losses)
            ent_traj.extend(ents)
            steps_here += chunk
            gstep += chunk
            acc = _eval_parity(model, layers, EVAL_STRINGS, L, n_batches=4)
            print(f"len {L}: step {gstep} acc={acc:.3f}")
            if acc > ADVANCE_ACC:
                cleared_at = gstep
                break
        trace[str(L)] = {"steps": steps_here, "cleared_at_step": cleared_at,
                         "final_acc": acc}
        if cleared_at is None:
            stalled_at = L
            break
    # Final evals at every length, plus the counter ablation.
    parity_acc = {}
    for L in (4, 8, 16, 32, 64):
        parity_acc[str(L)] = _eval_parity(model, layers, batch, L)
    abl_count = {}
    for L in (4, 8, 16, 32, 64):
        abl_count[str(L)] = _eval_parity(model, layers, batch, L,
                                         ablate="counters")
    with torch.no_grad():
        x, y, mask = batch_parity(8, length=32, seed=99999)
        for l in layers:
            l.set_tau(0.1)
            l.set_ablate()
        model.eval()
        _ = model(x)
        traj = [round(v, 2) for v in layers[-1].last_c1_traj]
        inputs = [int(v) for v in x[0, :32].tolist()]
    result = {
        "model": "ecc",
        "task": "parity",
        "mode": "curriculum" if curriculum else "fixed-len",
        "head_mode": head_mode,
        "head_delay": 1 if head_mode == "bottleneck" else None,
        "steps": gstep,
        "batch": batch,
        "seed": seed,
        "d": d,
        "params": model.n_params(),
        "final_train_loss": float(sum(all_losses[-50:]) / len(all_losses[-50:])),
        "curriculum_trace": trace,
        "stalled_at_length": stalled_at,
        "parity_by_len": parity_acc,
        "heldout_accuracy": parity_acc.get("32", 0.0),
        "ablation_counters": abl_count,
        "counter_traj_c1": traj,
        "counter_traj_inputs": inputs,
        "final_c1_abs": layers[-1].last_final_c1,
        "late_action_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "seconds": round(time.time() - t0, 1),
    }
    len32 = parity_acc.get("32", 0.0)
    result["falsifier_parity"] = (
        "PASS" if len32 > 0.80 else
        "ALIVE-ABOVE-CHANCE" if len32 > 0.55 else
        "KILL" if len32 <= 0.50 else "CHANCE-ADJACENT")
    cabl32 = abl_count.get("32", 0.0)
    result["falsifier_counter_ablation"] = (
        "KILL-COUNTER-NOT-USED" if cabl32 >= len32 - 0.05 and len32 > 0.55
        else "OK-COUNTER-USED")
    result["falsifier_stability"] = (
        "KILL-DIVERGED" if (not math.isfinite(result["final_train_loss"])
                            or result["final_train_loss"] > 10.0) else "OK")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if head_mode == "bottleneck" and curriculum else (
        "-residual" if head_mode == "residual" else "-fixedlen")
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-ecc-parity{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head-mode", default="bottleneck",
                    choices=["bottleneck", "residual"])
    ap.add_argument("--no-curriculum", action="store_true",
                    help="fixed training len 16 (curriculum ablation)")
    ap.add_argument("--train-len", type=int, default=16)
    args = ap.parse_args()
    if args.smoke:
        run_smoke(batch=args.batch, seed=args.seed, d=args.d, lr=args.lr)
    else:
        run_curriculum(batch=args.batch, seed=args.seed, d=args.d, lr=args.lr,
                       head_mode=args.head_mode,
                       curriculum=not args.no_curriculum,
                       train_len=args.train_len)
