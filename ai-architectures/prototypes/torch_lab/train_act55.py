"""Train + evaluate candidate 55 (ACT in TRM).

The trm_attn stack exactly, only the TRM layer's recursion is
adaptive: ACTTRMLayer (models.py) halts per position with a learned
halt head, N_max=8, Graves remainder weighting. Loss = task CE +
tau * mean(N + R) — the ponder cost, read off layers[0].last_ponder
after the forward pass (same hook pattern as 51's lambda*L_div).

Usage:
  python3 train_act55.py --task switch --steps 200 --ponder-tau 0.05   (smoke)
  python3 train_act55.py --task switch --steps 2000 --ponder-tau 0.05  (headline)
  python3 train_act55.py --task mqar --steps 2000 --ponder-tau 0.05    (headline)
  python3 train_act55.py --task switch --steps 2000 --seed 1 --ponder-tau 0.05

Writes ai-architectures/results/torch-act55-<task>[-sN][-tauX][-seedN].json
with the ponder diagnostics (mean ponder, halt-at-step-1 fraction,
pre/post-switch ponder split, z_delta) and the falsifier verdicts
from candidate 55's spec:
  headline: switch 2000 >=70% AND MQAR 2000 >=80% in one model
  mechanism: post-switch ponder exceeds pre-switch by >=0.5 steps,
    halt-at-step-1 fraction <50%
  ablation (same weights): halting disabled, fixed R=3 — must score
    >=10 pts below the headline on switch
  seed-1: switch >=60% (report alongside; <50% while seed 0 passes
    = seed-fragile, 36 precedent)

Same LR / optimizer / steps as the trm_attn runs in train.py, so the
switch comparison is clean. Cost: N_max=8 vs 3 means up to ~2.7x
the TRM cost per step in the worst case; the smoke test measures
mean ponder and projects the headline.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from models import build_model
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000, "modadd": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "switch": {"trm_attn_s0": 42.1, "trm_attn_s1": 82.4, "trm_attn_s2": 82.2,
               "transformer": 48.6},
    "copy": {"trm_attn": 98.0},
    "parity": {"chance": 50.0},
    "charlm": {"trm_attn": 7.73, "transformer": 9.96},  # perplexity
    "modadd": {"trm_attn": 39.4, "transformer": 55.8},
}


def _eval_generic(model, layer, task, batch, lm, n_batches=10,
                  fixed_r=None, **kw):
    """Held-out eval + ponder diagnostics. fixed_r=3 runs the spec's
    halting-disabled ablation on the same weights."""
    layer.fixed_r = fixed_r
    model.eval()
    accs, eval_losses = [], []
    ponders, halt1s, zdeltas = [], [], []
    pre_ponders, post_ponders = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            elif task == "parity":
                x, y, mask = batch_parity(batch, length=kw.get("length", 16),
                                          seed=90000 + i)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            ponders.append(layer.last_mean_ponder)
            halt1s.append(layer.last_halt_frac_step1)
            zdeltas.append(layer.last_z_delta)
            if task == "switch" and layer.last_ponder_map is not None:
                # Scored positions: first half pre-switch, second half
                # post-switch (q1 then q2 in the mask).
                qpos = mask[0].nonzero(as_tuple=True)[0]
                half = len(qpos) // 2
                pmap = layer.last_ponder_map  # (B, T) detached
                pre_ponders.append(float(pmap[:, qpos[:half]].mean()))
                post_ponders.append(float(pmap[:, qpos[half:]].mean()))
    layer.fixed_r = None
    out = {
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "mean_ponder": float(sum(ponders) / len(ponders)),
        "halt_frac_step1": float(sum(halt1s) / len(halt1s)),
        "z_delta": float(sum(zdeltas) / len(zdeltas)),
    }
    if pre_ponders:
        out["ponder_pre_switch"] = float(sum(pre_ponders) / len(pre_ponders))
        out["ponder_post_switch"] = float(sum(post_ponders) / len(post_ponders))
        out["ponder_switch_gap"] = out["ponder_post_switch"] - out["ponder_pre_switch"]
    return out


def _eval_mqar_sweep(model, layer, batch, n_batches=10):
    sweep = {}
    for P in (4, 8, 16, 32, 64):
        r = _eval_generic(model, layer, "mqar", batch, None,
                          n_batches=n_batches, n_pairs=P, n_queries=P)
        sweep[str(P)] = r["heldout_accuracy"]
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        ponder_tau=0.05, n_max=8):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_model("act_trm_attn", vocab, d=d)
    layer = model.layers[0]
    layer.n_max = n_max
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses, ponder_losses = [], []
    ponder_traj, halt1_traj, zdelta_traj = [], [], []
    for step in range(steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=16, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        ponder = layer.last_ponder.mean()
        loss = loss + ponder_tau * ponder
        ponder_losses.append(float(ponder.detach()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            ponder_traj.append(round(layer.last_mean_ponder, 2))
            halt1_traj.append(round(layer.last_halt_frac_step1, 3))
            zdelta_traj.append(round(layer.last_z_delta, 4))
    ev = _eval_generic(model, layer, task, batch, lm)
    result = {
        "model": "act_trm_attn",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "n_max": n_max,
        "ponder_tau": ponder_tau,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "heldout_accuracy": ev["heldout_accuracy"],
        "eval_loss": ev["eval_loss"],
        "mean_ponder": ev["mean_ponder"],
        "halt_frac_step1": ev["halt_frac_step1"],
        "z_delta": ev["z_delta"],
        "mean_ponder_train": float(sum(ponder_losses) / len(ponder_losses)),
        "late_ponder_train": float(ponder_losses[-1]),
        "ponder_traj": ponder_traj,
        "halt1_traj": halt1_traj,
        "z_delta_traj": zdelta_traj,
    }
    if "ponder_pre_switch" in ev:
        result["ponder_pre_switch"] = ev["ponder_pre_switch"]
        result["ponder_post_switch"] = ev["ponder_post_switch"]
        result["ponder_switch_gap"] = ev["ponder_switch_gap"]
    if task == "charlm":
        result["val_perplexity"] = float(math.exp(ev["eval_loss"]))
    if task == "mqar":
        result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layer, batch)
    if task in ("switch", "mqar"):
        # Spec ablation: halting disabled, fixed R=3, same weights.
        abl = _eval_generic(model, layer, task, batch, lm, fixed_r=3)
        result["ablation_fixed_r3"] = abl["heldout_accuracy"]
        result["ablation_fixed_r3_ponder"] = abl["mean_ponder"]
    # Falsifier verdicts from the candidate 55 spec.
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if task == "switch":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_switch"] = (
            "PASS" if acc_pct >= 70.0 else
            "BEATS-TRM-ATTN-S0" if acc_pct > BASELINE["switch"]["trm_attn_s0"] else
            "KILL")
        gap = result.get("ponder_switch_gap")
        if gap is not None:
            result["falsifier_mechanism"] = (
                "PASS-ADAPTIVE" if gap >= 0.5 and result["halt_frac_step1"] < 0.5 else
                "FAIL-FLAT-PONDER" if gap < 0.5 else
                "FAIL-COLLAPSED-TO-1")
        if "ablation_fixed_r3" in result:
            abl_gap = (result["heldout_accuracy"]
                       - result["ablation_fixed_r3"]) * 100
            result["ablation_switch_gap_pts"] = round(abl_gap, 1)
            result["falsifier_ablation"] = (
                "PASS-ACT-DOES-WORK" if abl_gap >= 10.0 else
                "FAIL-ABLATION-MATCHES")
    if task == "mqar":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_mqar"] = (
            "PASS" if acc_pct >= 80.0 else
            "ABOVE-TRANSFORMER" if acc_pct > BASELINE["mqar"]["transformer"] else
            "KILL")
        if "ablation_fixed_r3" in result:
            result["ablation_mqar_gap_pts"] = round(
                (result["heldout_accuracy"] - result["ablation_fixed_r3"]) * 100, 1)
    if steps == 200:
        # Smoke criteria from the spec: finite loss, above chance,
        # mean ponder between 2 and 5 (not collapsed to 1, not
        # runaway to 8), halt-at-step-1 fraction <50%, and for
        # switch the post-switch ponder above pre-switch in direction.
        chance = 0.016 if task in ("switch", "mqar") else 0.0625
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > chance
              and 2.0 <= result["mean_ponder"] <= 5.0
              and result["halt_frac_step1"] < 0.5)
        if task == "switch" and "ponder_switch_gap" in result:
            ok = ok and result["ponder_switch_gap"] > 0
        result["smoke_pass"] = bool(ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if ponder_tau != 0.05:
        suffix += f"-tau{ponder_tau}"
    path = RESULTS / f"torch-act55-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="switch")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--ponder-tau", type=float, default=0.05)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        ponder_tau=args.ponder_tau, n_max=args.n_max, seed=args.seed)
