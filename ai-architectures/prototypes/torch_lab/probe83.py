"""Candidate 83 — Step-0 linear probe (matrix 25).

Loads the FROZEN 68 gate seed-0 weights and asks whether a linear
probe can distinguish teacher-forced hidden states from free-running
hidden states. Two representations, each probed separately:
  * controller hidden state — the 32-dim Tanh activation inside the
    stack controller (the input to the action head), layer 0.
  * stack-top read vector — S[:, 0] (push_dim 16) after each step,
    layer 0.
The gap is REAL iff either probe scores >80% held-out accuracy.
Both ~50% (40-60%) = KILLED at the probe. 60-80% = weak.

Weights note: no comp68-gate.pt final save exists (seed 0 failed the
pop leg, so the gate never saved finals); the probe uses
comp68-gate-step1900.pt — 100 steps short of the true final weights,
same checkpoint 82 used as theta_final.

Usage:
  python3 probe83.py
Writes ../results/torch-comp83-probe.json.
"""
import json
import time
from pathlib import Path

import torch
torch.set_num_threads(2)
import torch.nn.functional as F

from comp68 import Comp68Model
from train_comp68 import _gold_actions
from tasks import get_batch
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

CKPT_PATH = CKPT / "comp68-gate-step1900.pt"
N_FIT, N_HELDOUT = 20, 10
BATCH = 64


def _collect(model, layer0, seeds, forced):
    """Run rcopy batches under one regime; return hidden (N,32) and
    top (N,16) samples, each row one (batch, step)."""
    hidden_hook = []

    def _hook(_mod, _inp, out):
        hidden_hook.append(out.detach().clone())

    handle = layer0.controller[1].register_forward_hook(_hook)
    hiddens, tops = [], []
    try:
        with torch.no_grad():
            for sd in seeds:
                x, y, mask = get_batch("rcopy", BATCH, seed=sd)
                gold = _gold_actions(BATCH, x.shape[1])
                if forced:
                    for l in model.stack_mixers():
                        l.teacher_gold = gold
                        l.teacher_p = 1.0
                else:
                    for l in model.stack_mixers():
                        l.teacher_gold = None
                        l.teacher_p = 0.0
                hidden_hook.clear()
                _ = model(x, "rcopy")
                # hook fired T times, one (B,32) per step
                h = torch.stack(hidden_hook, dim=1)  # (B,T,32)
                t = torch.stack(layer0.last_top_read_traj, dim=1)  # (B,T,16)
                hiddens.append(h.reshape(-1, h.shape[-1]))
                tops.append(t.reshape(-1, t.shape[-1]))
    finally:
        handle.remove()
    for l in model.stack_mixers():
        l.teacher_gold = None
        l.teacher_p = 0.0
    return torch.cat(hiddens), torch.cat(tops)


def _probe_acc(X_fit, y_fit, X_test, y_test, seed=0):
    """Logistic regression (torch Linear + BCE), standardized on the
    fit set. Returns held-out accuracy."""
    torch.manual_seed(seed)
    mu, sd = X_fit.mean(0), X_fit.std(0).clamp(min=1e-6)
    Xf, Xt = (X_fit - mu) / sd, (X_test - mu) / sd
    lin = torch.nn.Linear(X_fit.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            lin(Xf).squeeze(-1), y_fit)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.sigmoid(lin(Xt).squeeze(-1)) > 0.5).float()
    return float((pred == y_test).float().mean())


def main():
    t0 = time.time()
    model = Comp68Model(d=64, k=6, key_dim=16, val_dim=16,
                        max_depth=32, push_dim=16)
    step, _ = checkpoint.load(CKPT_PATH, model)
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    model.eval()
    layer0 = model.stack_mixers()[0]

    fit_seeds = [1000 + i for i in range(N_FIT)]
    held_seeds = [90000 + i for i in range(N_HELDOUT)]

    H_forced_fit, T_forced_fit = _collect(model, layer0, fit_seeds, True)
    H_free_fit, T_free_fit = _collect(model, layer0, fit_seeds, False)
    H_forced_h, T_forced_h = _collect(model, layer0, held_seeds, True)
    H_free_h, T_free_h = _collect(model, layer0, held_seeds, False)

    def _pack(a, b):
        X = torch.cat([a, b])
        y = torch.cat([torch.zeros(len(a)), torch.ones(len(b))])
        return X, y

    Xh_fit, yh_fit = _pack(H_forced_fit, H_free_fit)
    Xh_h, yh_h = _pack(H_forced_h, H_free_h)
    Xt_fit, yt_fit = _pack(T_forced_fit, T_free_fit)
    Xt_h, yt_h = _pack(T_forced_h, T_free_h)

    # Output-window split (steps 49-63, T=64): the forced/free gap
    # should concentrate where gold pops and the free controller does
    # not. Reported as a diagnostic alongside the all-steps number.
    T_STEPS = 64
    out_slice = slice(49 * BATCH, 64 * BATCH)
    # Rows are ordered (batch-major within each batch): each batch
    # contributes T consecutive rows per sequence, so the output
    # window is rows [b*T+49, b*T+64) for each batch b.
    def _window(X):
        rows = []
        for b in range(X.shape[0] // T_STEPS):
            rows.append(X[b * T_STEPS + 49:(b + 1) * T_STEPS])
        return torch.cat(rows)

    result = {
        "model": "comp68",
        "candidate": 83,
        "stage": "probe",
        "weights": str(CKPT_PATH) + f" (step {step}, seed-0 gate, "
        "no final save exists — 100 steps short of true final)",
        "seconds": round(time.time() - t0, 1),
        "n_fit_batches": N_FIT,
        "n_heldout_batches": N_HELDOUT,
        "probe_hidden_all_steps": _probe_acc(Xh_fit, yh_fit, Xh_h, yh_h),
        "probe_top_all_steps": _probe_acc(Xt_fit, yt_fit, Xt_h, yt_h),
        "probe_hidden_output_window": _probe_acc(
            _window(Xh_fit), _window(yh_fit), _window(Xh_h), _window(yh_h)),
        "probe_top_output_window": _probe_acc(
            _window(Xt_fit), _window(yt_fit), _window(Xt_h), _window(yt_h)),
        "hidden_dim": 32,
        "top_dim": 16,
    }
    h, tp = result["probe_hidden_all_steps"], result["probe_top_all_steps"]
    gap_real = max(h, tp) > 0.80
    both_chance = 0.40 <= h <= 0.60 and 0.40 <= tp <= 0.60
    result["gap_real"] = bool(gap_real)
    result["verdict"] = ("PROBE-PASS" if gap_real else
                         "KILLED-AT-PROBE" if both_chance else
                         "PROBE-WEAK")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-comp83-probe.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
