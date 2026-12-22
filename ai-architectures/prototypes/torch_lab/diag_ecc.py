"""Diagnostic for the 38 smoke result: which state variable actually
carries the parity, and does the stack matter?

Retrains the delay=1 len-4 smoke model, then dumps the c2 trajectory
on a held-out string and runs the stack / counter ablations at len 4.
"""
import json
import torch

from tasks import VOCAB, batch_parity
from train_ecc import build_ecc, ecc_layers, _eval_parity, _train_steps

torch.manual_seed(0)
model = build_ecc(VOCAB["parity"], d=64, head_delay=1)
layers = ecc_layers(model)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=2e-4)
_train_steps.opt = opt
_train_steps.sched = sched
losses, _ = _train_steps(model, layers, 4, 200, 64, 2e-3, 0, 200)

with torch.no_grad():
    x, y, mask = batch_parity(8, length=8, seed=99999)
    for l in layers:
        l.set_tau(0.1)
        l.set_ablate()
    model.eval()
    _ = model(x)
    c1_traj = [round(v, 2) for v in layers[-1].last_c1_traj]
    c2_traj = [round(v, 2) for v in layers[-1].last_c2[0].tolist()]
    inputs = [int(v) for v in x[0, :8].tolist()]
    # Expected lagged parity: c2 after step t should be parity(x[:t]).
    expected = []
    s = 0
    for t in range(9):
        expected.append(s)
        if t < 8:
            s ^= inputs[t]

acc_plain = _eval_parity(model, layers, 64, 4)
acc_stack = _eval_parity(model, layers, 64, 4, ablate="stack")
acc_count = _eval_parity(model, layers, 64, 4, ablate="counters")
out = {
    "inputs": inputs,
    "c1_traj": c1_traj,
    "c2_traj": c2_traj,
    "expected_lagged_parity": expected,
    "acc_len4": acc_plain,
    "acc_len4_stack_ablated": acc_stack,
    "acc_len4_counters_ablated": acc_count,
}
print(json.dumps(out, indent=2))
open("torch-ecc-parity-smoke-diag.json", "w").write(json.dumps(out, indent=2))
