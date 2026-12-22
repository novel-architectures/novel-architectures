"""Evaluate candidate 82 (WiSE-FT checkpoint interpolation, matrix 25).

Loads theta_600 (checkpoints/comp82-theta600.pt, the step-600 periodic
checkpoint of the 68-gate re-run) and theta_final
(checkpoints/comp82-theta-final.pt, the step-1900 periodic checkpoint —
the LAST periodic save; the run's true final weights at step 2000 are
not saved by train_comp68.py on a failing gate, so theta_final is the
step-1900 point, 100 steps short of final — recorded, not hidden).
Forms theta(alpha) = (1-alpha)*theta_600 + alpha*theta_final for
alpha in {0, 0.25, 0.5, 0.75, 1.0} and evaluates each on the 68 gate
(rcopy, 2000-step eval protocol — free-running, no teacher forcing):
rcopy, pop, depth, probe act loss, gold split, eval loss.

Bars (all five legs at SOME alpha): rcopy >= 90% AND pop >= 10% AND
depth >= 2.0 AND probe act loss <= 0.30 AND gold output pop >= 40%.
alpha=1.0 is the known-failing endpoint (rcopy 100.0%, pop 6.2%,
probe 0.668 raw) — it must reproduce approximately, as a sanity check
that the eval path is correct.

Usage:
  python3 eval_interp82.py
Writes results/torch-comp82-interp.json. Eval only, no training.
"""
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)
import torch.nn.functional as F

from comp68 import Comp68Model
from tasks import get_batch
from train_comp59 import _eval_task
from train_comp68 import _fresh_model, _gold_actions, _stack_diag

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

THETA600 = CKPT / "comp82-theta600.pt"
THETA_FINAL = CKPT / "comp82-theta-final.pt"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _probe_act_loss(model, batch=64, n_batches=10):
    """Mean aux action CE on held-out rcopy batches (eval, tau 0.1),
    both stack layers — the same quantity as the training act loss,
    on a fixed probe set. This is the 'probe act loss' leg."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    model.eval()
    vals = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            _ = model(x, "rcopy")
            gold = _gold_actions(batch, x.shape[1])
            for l in model.stack_mixers():
                cl = l.last_ctrl_logits  # (B,T,3)
                vals.append(float(F.cross_entropy(
                    (cl / 0.1).reshape(-1, 3), gold.reshape(-1))))
    return float(sum(vals) / len(vals))


def _interp(sd_a, sd_b, alpha):
    return {k: (1.0 - alpha) * sd_a[k] + alpha * sd_b[k]
            for k in sd_a}


def main():
    t0 = time.time()
    sd600 = torch.load(THETA600, map_location="cpu",
                       weights_only=False)["state_dict"]
    sd_final = torch.load(THETA_FINAL, map_location="cpu",
                          weights_only=False)["state_dict"]
    step600 = torch.load(THETA600, map_location="cpu",
                         weights_only=False).get("step")
    step_final = torch.load(THETA_FINAL, map_location="cpu",
                            weights_only=False).get("step")
    table = {}
    for alpha in ALPHAS:
        model = _fresh_model(0)
        model.load_state_dict(_interp(sd600, sd_final, alpha))
        for l in model.stack_mixers():
            l.teacher_gold = None
            l.teacher_p = 0.0
            # _eval_task does NOT set tau — it inherits whatever the
            # model has. Training leaves tau ~0.1 (final anneal
            # value); a fresh model defaults to tau=1.0, which
            # silently runs the eval soft and collapses rcopy
            # (observed: alpha=1.0 rcopy 56% at tau 1.0 vs 100% at
            # tau 0.1, while pop/depth/probe — all measured at tau
            # 0.1 — reproduced). Eval uses tau=0.1 (scm.py docstring).
            l.set_tau(0.1)
        model.counter.set_tau(1.0)
        acc, ev_loss = _eval_task(model, "rcopy", 64)
        diag = _stack_diag(model, 64)
        probe = _probe_act_loss(model, 64)
        row = {
            "rcopy": round(acc * 100, 2),
            "pop_pct": round(diag["stack_pop_rate"] * 100, 2),
            "depth": diag["mean_stack_depth"],
            "probe_act_loss": round(probe, 4),
            "gold_output_pop_pct": round(
                diag["gold_output_pop_rate"] * 100, 2),
            "gold_input_push_pct": round(
                diag["gold_input_push_rate"] * 100, 2),
            "eval_loss": round(ev_loss, 4),
        }
        row["passes_all_five"] = bool(
            row["rcopy"] >= 90.0 and row["pop_pct"] >= 10.0
            and row["depth"] >= 2.0 and row["probe_act_loss"] <= 0.30
            and row["gold_output_pop_pct"] >= 40.0)
        table[str(alpha)] = row
        print(f"alpha {alpha}: {json.dumps(row)}", flush=True)
    passing = [a for a, r in table.items() if r["passes_all_five"]]
    a1 = table["1.0"]
    reproduces_endpoint = bool(
        abs(a1["rcopy"] - 100.0) <= 1.0
        and abs(a1["pop_pct"] - 6.2) <= 2.0)
    losses = [table[str(a)]["eval_loss"] for a in ALPHAS]
    barrier = bool(
        max(losses[1:4]) > losses[0] + 0.5
        and max(losses[1:4]) > losses[4] + 0.5)
    if passing and "0.0" not in passing and "1.0" not in passing:
        shape = "wise-ft (mid-alpha pass, both endpoints fail)"
    elif passing == ["0.0"]:
        shape = "stop-at-600 (alpha=0 passes only)"
    elif passing:
        shape = "pass (endpoints included)"
    else:
        shape = "no passing alpha"
    result = {
        "model": "comp82", "candidate": 82, "stage": "interp",
        "task": "rcopy", "seed": 0, "d": 64,
        "params": _fresh_model(0).n_params(),
        "theta_600": f"checkpoints/{THETA600.name} (step {step600})",
        "theta_final": (f"checkpoints/{THETA_FINAL.name} (step "
                        f"{step_final} — last periodic save, 100 steps "
                        f"short of the true final weights; train_comp68 "
                        f"saves final weights only on a gate pass)"),
        "alphas": list(ALPHAS),
        "per_alpha": table,
        "passing_alphas": passing,
        "shape": shape,
        "alpha1_reproduces_known_endpoint": reproduces_endpoint,
        "loss_barrier_mid_alpha": barrier,
        "seconds": round(time.time() - t0, 1),
        "verdict": ("PASS" if passing else "KILL"),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-comp82-interp.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
