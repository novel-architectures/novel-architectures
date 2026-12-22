"""Train + evaluate candidate 43 (Dense Associative Memory / Modern Hopfield).

Usage:
  python3 train_hopf.py --task copy --steps 200            (smoke test)
  python3 train_hopf.py --task copy --steps 200 --beta 0.5 (beta sweep)
  python3 train_hopf.py --task mqar --steps 2000           (headline)
  python3 train_hopf.py --task copy --steps 1500
  python3 train_hopf.py --task rcopy --steps 1500          (expected weak)
  python3 train_hopf.py --task parity --steps 1000
  python3 train_hopf.py --task switch --steps 2000
  python3 train_hopf.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py
and the candidate 42 runs in train_lsh.py, so the comparison is
clean. Two Hopfield layers in Block form (+ MLP). No tau anneal —
there is no controller; the update rule is fixed, beta is the only
temperature.

Writes ai-architectures/results/torch-hopf-<task>[-sN][-seedN].json
with the same core fields as train_lsh.py plus Hopfield diagnostics
(energy trajectory / delta trajectory / read entropy step 1 vs step
T / beta) and the falsifier verdicts from candidate 43's spec.

CORRECTION (same structural problem as 37 and 42): the write key
binds the PREVIOUS token's state, and the query shares the key
projection (tied) — see hopfield.py. Without that, the attractor
cannot start on top of the right pattern by construction.

Iteration ablation (the spec's mandatory mechanism test): eval-time
T=1 (one Hopfield step = flat attention over the stored keys) vs
T=4 on the same trained weights. If T=4 does not beat T=1 by >=10
pts on MQAR at 64 pairs, the iteration is decoration.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from models import Block, SequenceModel
from hopfield import HopfieldLayer
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance; no counter here
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_hopf(vocab, d=64, key_dim=16, val_dim=16, n_iters=4,
               beta_fixed=None):
    layers = [Block(d, HopfieldLayer(d, key_dim=key_dim, val_dim=val_dim,
                                     n_iters=n_iters, beta_fixed=beta_fixed)),
              Block(d, HopfieldLayer(d, key_dim=key_dim, val_dim=val_dim,
                                     n_iters=n_iters, beta_fixed=beta_fixed))]
    return SequenceModel(vocab, d, layers, "hopf")


def hopf_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None, n_iters=None):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        if n_iters is not None:
            l.set_n_iters(n_iters)


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None,
                 n_iters=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation ('read' = zero Hopfield read, n_iters=1 = flat
    attention) on the same weights. No counter in this candidate, so
    parity is expected at chance — reported, never a kill."""
    _set_eval(layers, ablate, n_iters)
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    _set_eval(layers)
    return float(sum(accs) / len(accs))


def _eval_generic(model, layers, task, batch, lm, n_batches=10,
                  ablate=None, n_iters=None, **kw):
    _set_eval(layers, ablate, n_iters)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    ent1s, entTs, betas = [], [], []
    energies, deltas = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            spreads.append(sum(l.last_key_spread for l in layers) / len(layers))
            ent1s.append(sum(l.last_read_entropy_step1 for l in layers) / len(layers))
            entTs.append(sum(l.last_read_entropy_stepT for l in layers) / len(layers))
            betas.append(sum(l.last_beta for l in layers) / len(layers))
            energies.append([sum(l.last_energy_traj[j] for l in layers) / len(layers)
                             for j in range(len(layers[0].last_energy_traj))])
            deltas.append([sum(l.last_delta_traj[j] for l in layers) / len(layers)
                           for j in range(len(layers[0].last_delta_traj))])
    _set_eval(layers)
    n_e = len(energies[0]) if energies else 0
    mean_energy = [float(sum(e[j] for e in energies) / len(energies))
                   for j in range(n_e)]
    n_d = len(deltas[0]) if deltas else 0
    mean_delta = [float(sum(dd[j] for dd in deltas) / len(deltas))
                  for j in range(n_d)]
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)),
            float(sum(spreads) / len(spreads)),
            float(sum(ent1s) / len(ent1s)),
            float(sum(entTs) / len(entTs)),
            float(sum(betas) / len(betas)),
            mean_energy, mean_delta)


def _eval_mqar_sweep(model, layers, batch, n_batches=10, n_iters=None):
    """MQAR accuracy at 4/8/16/32/64 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64):
        acc, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                                  n_batches=n_batches,
                                                  n_pairs=P, n_queries=P,
                                                  n_iters=n_iters)
        sweep[str(P)] = acc
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, n_iters=4, beta_fixed=None,
        train_len=16, eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_hopf(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
                       n_iters=n_iters, beta_fixed=beta_fixed)
    layers = hopf_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    ent1_traj, entT_traj, spread_traj = [], [], []
    energy_traj, delta_traj, beta_traj = [], [], []
    for step in range(steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            ent1_traj.append(sum(l.last_read_entropy_step1 for l in layers) / len(layers))
            entT_traj.append(sum(l.last_read_entropy_stepT for l in layers) / len(layers))
            spread_traj.append(sum(l.last_key_spread for l in layers) / len(layers))
            energy_traj.append([sum(l.last_energy_traj[j] for l in layers) / len(layers)
                                for j in range(len(layers[0].last_energy_traj))])
            delta_traj.append([sum(l.last_delta_traj[j] for l in layers) / len(layers)
                               for j in range(len(layers[0].last_delta_traj))])
            beta_traj.append(sum(l.last_beta for l in layers) / len(layers))
    result = {
        "model": "hopf",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "n_iters": n_iters,
        "beta_fixed": beta_fixed,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "mean_read_entropy_step1": float(sum(ent1_traj) / len(ent1_traj)) if ent1_traj else 0.0,
        "late_read_entropy_step1": float(ent1_traj[-1]) if ent1_traj else 0.0,
        "mean_read_entropy_stepT": float(sum(entT_traj) / len(entT_traj)) if entT_traj else 0.0,
        "late_read_entropy_stepT": float(entT_traj[-1]) if entT_traj else 0.0,
        "read_entropy_step1_traj": [round(v, 3) for v in ent1_traj],
        "read_entropy_stepT_traj": [round(v, 3) for v in entT_traj],
        "key_spread_traj": [round(v, 3) for v in spread_traj],
        "mean_key_spread": float(sum(spread_traj) / len(spread_traj)) if spread_traj else 0.0,
        "late_key_spread": float(spread_traj[-1]) if spread_traj else 0.0,
        "energy_traj": [[round(v, 3) for v in e] for e in energy_traj],
        "delta_traj": [[round(v, 4) for v in dd] for dd in delta_traj],
        "beta_traj": [round(v, 3) for v in beta_traj],
        "late_beta": float(beta_traj[-1]) if beta_traj else 0.0,
    }
    if task == "parity":
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, layers, batch, L)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        abl = {}
        for L in eval_lens:
            abl[str(L)] = _eval_parity(model, layers, batch, L, ablate="read")
        result["ablation_read"] = abl
        result["key_spread"] = result["late_key_spread"]
    else:
        acc, ev_loss, spread, ent1, entT, beta, energy, delta = _eval_generic(
            model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        result["key_spread"] = spread
        result["read_entropy_step1"] = ent1
        result["read_entropy_stepT"] = entT
        result["beta"] = beta
        result["energy_traj_eval"] = [round(v, 3) for v in energy]
        result["delta_traj_eval"] = [round(v, 4) for v in delta]
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
        # Eval-time ablation on the same trained weights: zero the
        # Hopfield read. If the task stays solved, the memory is decoration.
        r_acc, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                    ablate="read")
        result["ablation_read"] = r_acc
        # Iteration ablation: T=1 on the same weights = flat attention
        # over the stored keys. If T=4 does not beat it, the iteration
        # is decoration.
        acc1, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                  n_iters=1)
        result["accuracy_n_iters_1"] = acc1
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
            sweep1 = _eval_mqar_sweep(model, layers, batch, n_iters=1)
            result["mqar_pair_sweep_n_iters_1"] = sweep1
    # Falsifier verdicts from the candidate 43 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if result["key_spread"] > 0.9:
        result["falsifier_key_spread"] = "KILL-KEYS-COLLAPSED"
    else:
        result["falsifier_key_spread"] = "OK"
    if task == "mqar":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if acc_pct >= base["trm_attn"] else
            "PASS-ABOVE-TRANSFORMER" if acc_pct > base["transformer"] else
            "KILL" if acc_pct <= 12.0 else "BELOW-TRANSFORMER")
        sweep64 = result["mqar_pair_sweep"]["64"] * 100
        result["falsifier_pair_sweep"] = (
            "PASS-HOLDS-40-AT-64" if sweep64 >= 40.0 else
            "KILL-COLLAPSES-LIKE-42")
        acc1_64 = result["mqar_pair_sweep_n_iters_1"]["64"] * 100
        result["falsifier_iteration"] = (
            "PASS-ITERATION-HELPS" if sweep64 - acc1_64 >= 10.0 else
            "KILL-ITERATION-DECORATION")
        abl = result["ablation_read"] * 100
        result["falsifier_read_ablation"] = (
            "KILL-DECORATION" if abl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-READ-USED")
        energy = result["energy_traj_eval"]
        result["falsifier_energy"] = (
            "PASS-FALLING" if all(energy[i] >= energy[i + 1] for i in range(len(energy) - 1))
            else "KILL-NO-ATTRACTOR")
    if task == "rcopy":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_rcopy"] = (
            "PRESERVED" if acc_pct >= 90.0 else
            "TRADEOFF" if acc_pct >= base["transformer"] else "KILL-BROKE-LIFO")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    if task == "copy" and steps == 200:
        # Smoke-test criteria from the spec: finite loss, above chance
        # (6.25%), energy falling across iterations, step-T accuracy >
        # step-1 accuracy (the iteration sharpens). Judged on the
        # held-out eval: read entropy at step T below step 1, and the
        # T=4 accuracy above the T=1 accuracy on the same weights.
        energy = result["energy_traj_eval"]
        energy_falling = all(energy[i] >= energy[i + 1]
                             for i in range(len(energy) - 1))
        sharpens = result["read_entropy_stepT"] < result["read_entropy_step1"]
        iter_helps = result["heldout_accuracy"] > result["accuracy_n_iters_1"]
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.0625
              and energy_falling and sharpens and iter_helps)
        result["smoke_pass"] = bool(ok)
        result["smoke_energy_falling"] = bool(energy_falling)
        result["smoke_sharpens"] = bool(sharpens)
        result["smoke_iter_helps"] = bool(iter_helps)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if beta_fixed is not None:
        suffix += f"-b{beta_fixed}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    path = RESULTS / f"torch-hopf-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="copy")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--val-dim", type=int, default=16)
    ap.add_argument("--n-iters", type=int, default=4)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, n_iters=args.n_iters,
        beta_fixed=args.beta, train_len=args.train_len,
        eval_lens=tuple(args.eval_lens), seed=args.seed)
