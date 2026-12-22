"""Train + evaluate candidate 45 (In-Context kNN Memory).

Usage:
  python3 train_knn.py --task mqar --steps 200             (smoke test)
  python3 train_knn.py --task mqar --steps 2000            (headline)
  python3 train_knn.py --task copy --steps 1500
  python3 train_knn.py --task parity --steps 1000
  python3 train_knn.py --task switch --steps 2000
  python3 train_knn.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py
and the candidate 43 runs in train_hopf.py, so the comparison is
clean. Trunk = flat transformer (2 causal attention layers); the kNN
read sits after the trunk, before the output head.

Writes ai-architectures/results/torch-knn-<task>[-sN][-seedN].json
with the same core fields as train_hopf.py plus kNN diagnostics
(top-k hit rate / lambda / vote entropy / nearest & 4th distances)
and the falsifier verdicts from candidate 45's spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from knn import KNNModel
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


def build_knn(vocab, d=64, k=4, tau=1.0):
    return KNNModel(vocab, d=d, k=k, tau=tau)


def _set_eval(read, ablate=None):
    read.set_ablate(lambda0=(ablate == "lambda0"))


def _hit_rate(read, y, mask):
    """Fraction of masked positions where the target token is among the
    top-k retrieved items' stored tokens."""
    topk_vals = read.last_topk_vals
    if topk_vals is None:
        return 0.0
    hit = (topk_vals == y.unsqueeze(-1)).any(-1).float()
    return float((hit * mask).sum() / mask.sum().clamp(min=1))


def _eval_parity(model, read, batch, length, n_batches=10, ablate=None):
    """Held-out parity accuracy at one length, optionally with lambda=0
    on the same weights. No counter in this candidate, so parity is
    expected at chance — reported, never a kill."""
    _set_eval(read, ablate)
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    _set_eval(read)
    return float(sum(accs) / len(accs))


def _eval_generic(model, read, task, batch, lm, n_batches=10,
                  ablate=None, **kw):
    _set_eval(read, ablate)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    lams, vote_ents, nn_dists, kth_dists, hit_rates = [], [], [], [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            spreads.append(read.last_key_spread)
            lams.append(read.last_lambda)
            vote_ents.append(read.last_vote_entropy)
            nn_dists.append(read.last_nn_dist)
            kth_dists.append(read.last_kth_dist)
            hit_rates.append(_hit_rate(read, y, mask))
    _set_eval(read)
    n = len(accs)
    return {
        "acc": float(sum(accs) / n),
        "eval_loss": float(sum(eval_losses) / n),
        "key_spread": float(sum(spreads) / n),
        "lambda": float(sum(lams) / n),
        "vote_entropy": float(sum(vote_ents) / n),
        "nn_dist": float(sum(nn_dists) / n),
        "kth_dist": float(sum(kth_dists) / n),
        "hit_rate": float(sum(hit_rates) / n),
    }


def _eval_mqar_sweep(model, read, batch, n_batches=10):
    """MQAR accuracy at 4/8/16/32/64 pairs with the same weights."""
    sweep, sweep_hit = {}, {}
    for P in (4, 8, 16, 32, 64):
        r = _eval_generic(model, read, "mqar", batch, None,
                          n_batches=n_batches, n_pairs=P, n_queries=P)
        sweep[str(P)] = r["acc"]
        sweep_hit[str(P)] = r["hit_rate"]
    return sweep, sweep_hit


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3, k=4, tau=1.0,
        train_len=16, eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_knn(vocab, d=d, k=k, tau=tau)
    read = model.read
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    lam_traj, ent_traj, spread_traj, hit_traj = [], [], [], []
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
            lam_traj.append(read.last_lambda)
            ent_traj.append(read.last_vote_entropy)
            spread_traj.append(read.last_key_spread)
            hit_traj.append(_hit_rate(read, y, mask))
    result = {
        "model": "knn",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "k": k,
        "tau": tau,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "lambda_traj": [round(v, 3) for v in lam_traj],
        "mean_lambda": float(sum(lam_traj) / len(lam_traj)) if lam_traj else 0.0,
        "late_lambda": float(lam_traj[-1]) if lam_traj else 0.0,
        "vote_entropy_traj": [round(v, 3) for v in ent_traj],
        "mean_vote_entropy": float(sum(ent_traj) / len(ent_traj)) if ent_traj else 0.0,
        "late_vote_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "key_spread_traj": [round(v, 3) for v in spread_traj],
        "mean_key_spread": float(sum(spread_traj) / len(spread_traj)) if spread_traj else 0.0,
        "late_key_spread": float(spread_traj[-1]) if spread_traj else 0.0,
        "hit_rate_traj": [round(v, 3) for v in hit_traj],
        "mean_hit_rate": float(sum(hit_traj) / len(hit_traj)) if hit_traj else 0.0,
        "late_hit_rate": float(hit_traj[-1]) if hit_traj else 0.0,
    }
    if task == "parity":
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, read, batch, L)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        abl = {}
        for L in eval_lens:
            abl[str(L)] = _eval_parity(model, read, batch, L, ablate="lambda0")
        result["ablation_lambda0"] = abl
        result["key_spread"] = result["late_key_spread"]
        result["lambda"] = result["late_lambda"]
        result["vote_entropy"] = result["late_vote_entropy"]
        result["hit_rate"] = result["late_hit_rate"]
    else:
        ev = _eval_generic(model, read, task, batch, lm)
        result["heldout_accuracy"] = ev["acc"]
        result["eval_loss"] = ev["eval_loss"]
        result["key_spread"] = ev["key_spread"]
        result["lambda"] = ev["lambda"]
        result["vote_entropy"] = ev["vote_entropy"]
        result["nn_dist"] = ev["nn_dist"]
        result["kth_dist"] = ev["kth_dist"]
        result["hit_rate"] = ev["hit_rate"]
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev["eval_loss"]))
        # Vote ablation (the spec's mandatory mechanism test): lambda
        # forced to 0 on the same trained weights. If the task stays
        # solved, the memory is decoration.
        abl = _eval_generic(model, read, task, batch, lm, ablate="lambda0")
        result["ablation_lambda0"] = abl["acc"]
        result["ablation_lambda0_hit_rate"] = abl["hit_rate"]
        if task == "mqar":
            sweep, sweep_hit = _eval_mqar_sweep(model, read, batch)
            result["mqar_pair_sweep"] = sweep
            result["mqar_pair_sweep_hit_rate"] = sweep_hit
    # Falsifier verdicts from the candidate 45 spec.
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
            "KILL-COLLAPSES-LIKE-39")
        hit8 = result["mqar_pair_sweep_hit_rate"]["8"] * 100
        result["falsifier_hit_rate"] = (
            "PASS-HIT-RATE" if hit8 >= 80.0 else "KILL-HIT-RATE-LOW")
        result["falsifier_lambda"] = (
            "PASS-LAMBDA-OPEN" if result["lambda"] > 0.1 else "KILL-LAMBDA-COLLAPSED")
        abl_pct = result["ablation_lambda0"] * 100
        result["falsifier_vote_ablation"] = (
            "OK-MEMORY-USED" if abl_pct < acc_pct - 10.0 else "KILL-DECORATION")
        result["falsifier_distance_scale"] = (
            "DEGENERATE-SINGLE-NN" if result["vote_entropy"] < 0.05 else
            "DEGENERATE-UNIFORM" if result["vote_entropy"] > math.log(4) - 0.05 else
            "OK")
    if task == "rcopy":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_rcopy"] = (
            "PRESERVED" if acc_pct >= 90.0 else
            "TRADEOFF" if acc_pct >= base["transformer"] else "KILL-BROKE-LIFO")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    if task == "mqar" and steps == 200:
        # Smoke-test criteria from the spec: finite loss, above chance
        # (1.6% at 8 pairs), top-k hit rate > 0.5, lambda > 0.1, vote
        # entropy strictly between 0 and log 4.
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and result["hit_rate"] > 0.5
              and result["lambda"] > 0.1
              and 0.0 < result["vote_entropy"] < math.log(4))
        result["smoke_pass"] = bool(ok)
        result["smoke_acc_above_chance"] = bool(result["heldout_accuracy"] > 0.016)
        result["smoke_hit_rate_ok"] = bool(result["hit_rate"] > 0.5)
        result["smoke_lambda_ok"] = bool(result["lambda"] > 0.1)
        result["smoke_entropy_ok"] = bool(0.0 < result["vote_entropy"] < math.log(4))
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if k != 4:
        suffix += f"-k{k}"
    if tau != 1.0:
        suffix += f"-tau{tau}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    path = RESULTS / f"torch-knn-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mqar")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        k=args.k, tau=args.tau, train_len=args.train_len,
        eval_lens=tuple(args.eval_lens), seed=args.seed)
