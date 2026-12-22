"""Train + evaluate candidate 50 (Stack + Register Composition with CAGrad).

Candidate 44 is candidate 41's exact model (Comp41Model in comp41.py,
reused as-is: same trunk d=64, same CASLayer stack, same 6-bit
BinCountLayer register, same per-task heads) trained with CAGrad
(Yu et al., arXiv:2001.06782): each step draws one parity batch and
one retrieval batch, computes both task gradients on the shared
parameters (trunk + embeddings), and if the two gradients conflict
(Liu et al. 2021) reweights toward the worst task and renormalises
its direction to the ball radius c*||g0||, so it can amplify the
magnitude-starved parity gradient that PCGrad could never lift
plane before summing. Device-specific parameters (stack controller,
register gate, per-task heads) receive only their own task's
gradient, untouched by the projection.

Usage:
  python3 train_comp50.py --steps 200 --c 0.1
      (smoke test: 200 paired steps, CAGrad c=0.1)
  python3 train_comp50.py --steps 2000 --c 0.5 --sweep
      (headline: 2000 paired steps, CAGrad c=0.5, MQAR pair sweep)
      (control: same paired batches, plain summed gradients)

Paired batches: one parity batch (train len <=16, get_batch /
batch_parity seed 1000+step) + one retrieval batch per step,
rcopy and MQAR alternating by step parity, batch size 64, same
seeds as train_comp41.py so the data matches 41's run. AdamW
lr 2e-3, wd 0.01, cosine to 0.1x. CAS tau anneals 1.0 -> 0.1
(train_casm.py); register gate tau stays 1.0 (train_bincount.py
v1). Eval uses CAS tau 0.1, register tau 1.0.

Writes JSON (same core fields as train_comp41.py: model/task/steps/
heldout_accuracy/seconds, plus per-task accuracies and both
devices' diagnostics) plus the CAGrad diagnostics the spec
mandates: per-100-step gradient cosine, both gradient norms and
their ratio, read entropy, key spread, pop rate, stack depth,
per-bit flip rates, and a summary (cosine mean/min, fraction of
steps with negative cosine, number of projections applied, mean
norm ratio).
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp41 import Comp41Model
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
}


def _train_batch(task, batch, step, train_len):
    if task == "parity":
        return batch_parity(batch, length=train_len, seed=1000 + step)
    if task == "mqar":
        return get_batch(task, batch, seed=1000 + step,
                         n_pairs=8, n_queries=8)
    return get_batch(task, batch, seed=1000 + step)


def _eval_batch(task, batch, i, train_len, n_pairs=8):
    if task == "parity":
        return batch_parity(batch, length=train_len, seed=90000 + i)
    if task == "mqar":
        return get_batch(task, batch, seed=90000 + i,
                         n_pairs=n_pairs, n_queries=n_pairs)
    return get_batch(task, batch, seed=90000 + i)


def _eval_task(model, task, batch, length=None, n_pairs=8, n_batches=10):
    """Held-out accuracy for one task (parity takes a length, mqar
    takes a pair count). Returns (acc, eval_loss)."""
    model.eval()
    accs, losses = [], []
    with torch.no_grad():
        for i in range(n_batches):
            if task == "parity":
                x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            elif task == "mqar":
                x, y, mask = get_batch(task, batch, seed=90000 + i,
                                       n_pairs=n_pairs, n_queries=n_pairs)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x, task)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses))


# Parameter groups. Shared = trunk + embeddings (the only parameters
# both tasks' gradients reach). The LayerNorm before the retrieval
# head is only used on retrieval steps, so it takes the retrieval
# gradient alone, like the stack controller and retrieval head.
# The register gate and parity head take the parity gradient alone.
def _param_groups(model):
    shared, retrieval, parity = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("emb.") or name.startswith("trunk."):
            shared.append((name, p))
        elif (name.startswith("cas.") or name.startswith("ret_head.")
              or name.startswith("ln.")):
            retrieval.append((name, p))
        elif name.startswith("counter.") or name.startswith("parity_head."):
            parity.append((name, p))
        else:
            raise ValueError(f"unclassified parameter: {name}")
    return shared, retrieval, parity


def _flat_grads(params, grad_map):
    """Concatenated gradient vector for `params` from grad_map
    (name -> tensor or None), zero where a task did not touch it."""
    vecs = []
    for name, p in params:
        g = grad_map.get(name)
        if g is None:
            vecs.append(torch.zeros_like(p))
        else:
            vecs.append(g.reshape(-1))
    return torch.cat(vecs)


def _unflatten(vec, params):
    out = {}
    i = 0
    for name, p in params:
        n = p.numel()
        out[name] = vec[i:i + n].reshape(p.shape).clone()
        i += n
    return out




def _cagrad_update(gp, gr, c):
    """CAGrad dual solve for K=2 (Liu et al. 2021, Alg. 1).

    g0 = (gp+gr)/2; phi = c^2 ||g0||^2. Grid w in [0,1] minimising
    F(w) = g_w^T g0 + sqrt(phi) * ||g_w||, g_w = w*gp + (1-w)*gr.
    d* = g0 + (sqrt(phi)/||g_w*||) * g_w*. c=0 recovers plain GD.
    Returns (w*, d*, dev, worst_cagrad, worst_gd) where
    dev = ||d*-g0||/||g0|| and worst_* = min_i <g_i, d>.
    """
    g0 = 0.5 * (gp + gr)
    norm_g0 = float(g0.norm())
    sqrt_phi = c * norm_g0
    best_w, best_f = 0.5, float("inf")
    for i in range(201):
        w = i / 200.0
        gw = w * gp + (1 - w) * gr
        f = float(gw @ g0) + sqrt_phi * float(gw.norm())
        if f < best_f:
            best_f, best_w = f, w
    lo, hi = max(0.0, best_w - 0.01), min(1.0, best_w + 0.01)
    for i in range(101):
        w = lo + (hi - lo) * i / 100.0
        gw = w * gp + (1 - w) * gr
        f = float(gw @ g0) + sqrt_phi * float(gw.norm())
        if f < best_f:
            best_f, best_w = f, w
    gw_star = best_w * gp + (1 - best_w) * gr
    norm_gw = float(gw_star.norm())
    worst_gd = min(float(gp @ g0), float(gr @ g0))
    if norm_g0 < 1e-12 or norm_gw < 1e-12:
        return best_w, g0, 0.0, worst_gd, worst_gd
    d_star = g0 + (sqrt_phi / norm_gw) * gw_star
    dev = float((d_star - g0).norm()) / norm_g0
    worst_cagrad = min(float(gp @ d_star), float(gr @ d_star))
    return best_w, d_star, dev, worst_cagrad, worst_gd


def run(steps=2000, batch=64, seed=0, d=64, k=6, lr=2e-3,
        max_depth=32, key_dim=16, push_dim=16, train_len=16,
        eval_lens=(16, 32, 64), c=0.5, sweep=False,
        out=None, save_checkpoint=None):
    torch.manual_seed(seed)
    model = Comp41Model(d=d, k=k, max_depth=max_depth, key_dim=key_dim,
                        push_dim=push_dim)
    shared, retrieval, parity_params = _param_groups(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses_p, losses_r = [], []
    cas = model.cas
    counter = model.counter
    log = []
    cosines, norm_ps, norm_rs = [], [], []
    w_paritys, devs, worst_cs, worst_gds = [], [], [], []
    for step in range(steps):
        # CAS tau anneal 1.0 -> 0.1 (cosine); register tau fixed 1.0.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        cas.set_tau(tau)
        counter.set_tau(1.0)
        # Paired batches: parity + one retrieval batch (rcopy on
        # even steps, mqar on odd steps), same seeds as 41.
        ret_task = "rcopy" if step % 2 == 0 else "mqar"
        xp, yp, maskp = _train_batch("parity", batch, step, train_len)
        xr, yr, maskr = _train_batch(ret_task, batch, step, train_len)
        logits_p = model(xp, "parity")
        loss_p = masked_ce(logits_p, yp, maskp)
        logits_r = model(xr, ret_task)
        loss_r = masked_ce(logits_r, yr, maskr)
        # Separate backwards, collecting per-task gradients.
        opt.zero_grad()
        loss_p.backward(retain_graph=True)
        grad_p = {n: (p.grad.clone() if p.grad is not None else None)
                  for n, p in model.named_parameters()}
        opt.zero_grad()
        loss_r.backward()
        grad_r = {n: (p.grad.clone() if p.grad is not None else None)
                  for n, p in model.named_parameters()}
        # CAGrad on the shared parameters only.
        gp = _flat_grads(shared, grad_p)
        gr = _flat_grads(shared, grad_r)
        norm_p = float(gp.norm())
        norm_r = float(gr.norm())
        denom = max(norm_p * norm_r, 1e-12)
        cos = float((gp @ gr) / denom)
        cosines.append(cos)
        norm_ps.append(norm_p)
        norm_rs.append(norm_r)
        # CAGrad on the shared parameters only: reweight toward the
        # worst task and renormalise its direction to the ball radius.
        w_star, combined, dev, worst_c, worst_g = _cagrad_update(gp, gr, c)
        w_paritys.append(w_star)
        devs.append(dev)
        worst_cs.append(worst_c)
        worst_gds.append(worst_g)
        combined_map = _unflatten(combined, shared)
        # Assemble the step gradient: shared <- combined, device
        # params <- their own task's gradient only.
        for name, p in model.named_parameters():
            if name in combined_map:
                p.grad = combined_map[name]
            elif name in dict(retrieval):
                g = grad_r.get(name)
                p.grad = g.clone() if g is not None else torch.zeros_like(p)
            else:
                g = grad_p.get(name)
                p.grad = g.clone() if g is not None else torch.zeros_like(p)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses_p.append(loss_p.item())
        losses_r.append(loss_r.item())
        if step % 100 == 0:
            log.append({
                "step": step,
                "cosine": round(cos, 4),
                "grad_norm_parity": round(norm_p, 4),
                "grad_norm_retrieval": round(norm_r, 4),
                "grad_norm_ratio": round(norm_p / max(norm_r, 1e-12), 4),
                "w_parity": round(w_star, 4),
                "update_deviation": round(dev, 4),
                "worst_improvement_cagrad": round(worst_c, 4),
                "worst_improvement_gd": round(worst_g, 4),
                "read_entropy": round(cas.last_read_entropy, 4),
                "key_spread": round(cas.last_key_spread, 4),
                "pop_rate": round(cas.last_pop_rate, 4),
                "mean_stack_depth": round(cas.last_mean_depth, 3),
                "flip_rates": [round(v, 3) for v in counter.last_flip_rates],
            })
    # --- eval (CAS tau 0.1, register tau 1.0) ---
    cas.set_tau(0.1)
    counter.set_tau(1.0)
    result = {
        "model": "comp50",
        "task": "joint:parity,rcopy,mqar (paired batches, cagrad c=%s)" % c,
        "steps": steps,
        "paired_steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "k_bits": k,
        "max_depth": max_depth,
        "key_dim": key_dim,
        "push_dim": push_dim,
        "train_len": train_len,
        "params": model.n_params(),
        "seconds": round(time.time() - t0, 1),
        "c": c,
    }
    result["final_train_loss_parity"] = float(
        sum(losses_p[-50:]) / len(losses_p[-50:]))
    result["final_train_loss_retrieval"] = float(
        sum(losses_r[-50:]) / len(losses_r[-50:]))
    result["final_train_loss"] = float(
        (result["final_train_loss_parity"]
         + result["final_train_loss_retrieval"]) / 2)
    # Held-out accuracy per task.
    heldout = {}
    eval_set = sorted(set([train_len]) | set(eval_lens))
    parity_acc = {}
    for L in eval_set:
        acc, _ = _eval_task(model, "parity", batch, length=L)
        parity_acc[str(L)] = acc
    result["parity_by_len"] = parity_acc
    heldout["parity"] = parity_acc[str(train_len)]
    for t in ("rcopy", "mqar"):
        acc, ev_loss = _eval_task(model, t, batch)
        heldout[t] = acc
        result[f"heldout_accuracy_{t}"] = acc
        result[f"eval_loss_{t}"] = ev_loss
    result["heldout_accuracy"] = heldout
    if sweep:
        sweep_acc = {}
        for n_pairs in (4, 8, 16, 32, 64):
            acc, _ = _eval_task(model, "mqar", batch, n_pairs=n_pairs)
            sweep_acc[str(n_pairs)] = acc
        result["mqar_pair_sweep"] = sweep_acc
    # --- diagnostics (same probes as train_comp41.py) ---
    with torch.no_grad():
        x, y, mask = batch_parity(8, length=32, seed=99999)
        model.eval()
        _ = model(x, "parity")
        result["flip_rates_len32"] = [
            round(v, 3) for v in counter.last_flip_rates]
        result["carry_survival_len32"] = round(
            counter.last_carry_survival, 4)
        result["gate_on_ones"] = round(counter.last_gate_on_ones, 3)
        result["gate_on_zeros"] = round(counter.last_gate_on_zeros, 3)
        result["b0_traj"] = [round(v, 2)
                             for v in counter.last_b0[0].tolist()]
        result["b0_traj_inputs"] = [int(v)
                                    for v in x[0, :32].tolist()]
    with torch.no_grad():
        spreads, pops, depths, read_ents = [], [], [], []
        for i in range(10):
            x, y, mask = _eval_batch("rcopy", batch, i, train_len)
            model.eval()
            _ = model(x, "rcopy")
            spreads.append(cas.last_key_spread)
            pops.append(cas.last_pop_rate)
            depths.append(cas.last_mean_depth)
            read_ents.append(cas.last_read_entropy)
    result["key_spread"] = float(sum(spreads) / len(spreads))
    result["pop_rate"] = float(sum(pops) / len(pops))
    result["mean_stack_depth"] = float(sum(depths) / len(depths))
    result["read_entropy"] = float(sum(read_ents) / len(read_ents))
    # --- CAGrad diagnostics (mandatory per spec) ---
    result["cagrad_log"] = log
    result["cosine_mean"] = float(sum(cosines) / len(cosines))
    result["cosine_min"] = float(min(cosines))
    result["cosine_max"] = float(max(cosines))
    result["cosine_frac_negative"] = float(
        sum(1 for c in cosines if c < 0) / len(cosines))
    result["mean_w_parity"] = float(sum(w_paritys) / len(w_paritys))
    result["w_parity_min"] = float(min(w_paritys))
    result["w_parity_max"] = float(max(w_paritys))
    result["mean_update_deviation"] = float(sum(devs) / len(devs))
    result["mean_worst_improvement_cagrad"] = float(
        sum(worst_cs) / len(worst_cs))
    result["mean_worst_improvement_gd"] = float(
        sum(worst_gds) / len(worst_gds))
    result["grad_norm_ratio_mean"] = float(
        sum(p / max(r, 1e-12) for p, r in zip(norm_ps, norm_rs))
        / len(norm_ps))
    result["grad_norm_parity_mean"] = float(sum(norm_ps) / len(norm_ps))
    result["grad_norm_retrieval_mean"] = float(sum(norm_rs) / len(norm_rs))
    # --- smoke / stability verdicts (same bars as 41) ---
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    result["falsifier_key_spread"] = (
        "KILL-KEYS-COLLAPSED" if result["key_spread"] > 0.9 else "OK")
    p = heldout["parity"]
    result["falsifier_parity_smoke"] = (
        "SMOKE-PASS" if p > 0.80 else
        "SMOKE-ABOVE-CHANCE" if p > 0.60 else "SMOKE-FAIL")
    r = heldout["rcopy"]
    result["falsifier_rcopy_smoke"] = (
        "SMOKE-PASS" if r >= 0.90 else
        "SMOKE-ABOVE-CHANCE" if r > 0.10 else "SMOKE-FAIL")
    if save_checkpoint:
        torch.save(model.state_dict(), save_checkpoint)
        result["checkpoint"] = save_checkpoint
    if out:
        path = Path(out)
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        suffix = "" if c == 0.5 else f"-c{c}"
        if steps != 2000:
            suffix += f"-s{steps}"
        if seed != 0:
            suffix += f"-seed{seed}"
        if train_len != 16:
            suffix += f"-len{train_len}"
        path = RESULTS / f"torch-comp50-joint{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=32)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--push-dim", type=int, default=16)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-checkpoint", default=None)
    args = ap.parse_args()
    run(steps=args.steps, batch=args.batch, lr=args.lr, d=args.d, k=args.k,
        max_depth=args.max_depth, key_dim=args.key_dim,
        push_dim=args.push_dim, train_len=args.train_len,
        eval_lens=tuple(args.eval_lens), seed=args.seed,
        c=args.c, sweep=args.sweep, out=args.out,
        save_checkpoint=args.save_checkpoint)
