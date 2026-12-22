"""Train + evaluate candidate 77 (Transductive Store Adaptation, matrix 25).

Base model: the load-trained read, frozen — the 58 hops=1 control
(train_load58.py, TwoHopReadLayer hops=1, train-pairs 64, lam 0.0,
seed 0, d=64), reproduced here with weights SAVED (the original 52a/58
runs saved no checkpoint). Base-choice note: the spec says "52a's
load-trained read", but 52a was built with max_pos=256 (89,412 params)
and its sweep stops at 64 pairs — it cannot even be evaluated at 128
(pos_emb index out of range). The spec's own falsifier bars are the
58 control's (MQAR >= 90.88%, sweep >= 61.7% at 64, 128-pair >= 42.1%
bar from 61b), and K=0 must reproduce the 58 control headline
(90.9% / 61.7% / 34.3%). So the base here IS the 58 hops=1 control:
the same read (hop 1 IS 52's sparse Hopfield read), same train-pairs-64
protocol, max_pos 512 so the 128 sweep is evaluable. The base result
JSON records the reproduction check against the 58 control numbers.

Adaptation (eval only, base frozen): per row, a rank-4 LoRA-style
adapter on each read layer's key and value projections
(dW = A @ B, A (16,4) zero-init, B (4,64) small-random, so dW = 0 at
K=0). Inner loss: CE of the read's value prediction given the key,
computed on the row's own store pairs — the inner sequence is the
store + sep + the store keys in store order, targets the store
values (the eval queries are never in the inner loss; the queries
ask for a random subset of the same store associations, which is
the mechanism, not cheating — the random-pair control is what
separates mechanism from leakage). Plain SGD lr 0.05, K steps, no
momentum, no weight decay. Adapter discarded after the row's
queries are answered.

Modes:
  --train-base   reproduce the 58 control (2000 steps, tp64, lam 0)
                 with checkpoint.py wiring (--resume, --ckpt-interval);
                 saves checkpoints/load77-base.pt + the base result JSON
                 (torch-load77-base-mqar.json) with the full sweep.
  --smoke        base loaded; K in {0,3} on 8-pair rows, n_batches=3.
                 Criteria: K=0 reproduces the base eval exactly,
                 K=3 finite loss and ||dW|| > 1e-3, wall time <= 5x.
  --adapt        headline: sweep K=3 and K=0 (4/8/16/32/64/128),
                 K in {1,5} at 64/128, random-pair K=3 at 64/128.
                 Writes torch-load77-mqar.json.

One eval at a time (box rule). Local CPU.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from train_load58 import build_load58, load58_layers
from tasks import VOCAB, get_batch
from train import masked_acc, masked_ce
import checkpoint
import eval_common

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

BASE_CKPT = CKPT / "load77-base.pt"
RANK = 4
INNER_LR = 0.05


def _fresh_base(seed=0):
    torch.manual_seed(seed)
    return build_load58(VOCAB["mqar"], d=64, key_dim=16, val_dim=16,
                        top_k=8, beta_fixed=None, alpha_init=0.5, hops=1)


def train_base(steps=2000, batch=64, seed=0, resume=False,
               ckpt_interval=500):
    """Reproduce the 58 hops=1 control exactly (train_load58.run
    loop verbatim for mqar/tp64/lam 0, hops=1), plus checkpoint.py
    wiring and a saved final state_dict."""
    model = _fresh_base(seed)
    layers = load58_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=2e-3 * 0.1)
    prefix = "load77-base"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            if extra.get("total_steps") is not None and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps}", flush=True)
            sched.last_epoch = resumed_from + 1
            sched._step_count = resumed_from + 2
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    losses = []
    t0 = time.time()
    for step in range(start_step, steps):
        x, y, mask = get_batch("mqar", batch, seed=1000 + step,
                               n_pairs=64, n_queries=64)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(
            prefix, model, opt, step, ckpt_interval,
            extra={"rng": torch.get_rng_state(), "total_steps": steps})
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.3f}", flush=True)
    secs = time.time() - t0
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "seed": seed}, BASE_CKPT)
    result = {
        "model": "load77-base", "candidate": 77, "stage": "base",
        "task": "mqar", "steps": steps, "batch": batch, "seed": seed,
        "d": 64, "train_pairs": 64, "lambda_contrastive": 0.0,
        "hops": 1, "params": model.n_params(),
        "seconds": round(secs, 1), "resumed_from": resumed_from,
        "final_train_loss": checkpoint.mean_last(losses),
        "checkpoint": "checkpoints/load77-base.pt",
        "base_note": ("58 hops=1 control reproduced (52a read, max_pos 512 "
                      "so the 128 sweep is evaluable); K=0 target is the "
                      "58 control headline 90.88% / 61.7% / 34.3%"),
    }
    model.eval()
    acc, ev_loss, *_ = eval_common._eval_generic(
        model, layers, "mqar", batch, None, n_batches=10)
    result["heldout_accuracy"] = acc
    result["eval_loss"] = ev_loss
    result["mqar_pair_sweep"] = eval_common._eval_mqar_sweep(
        model, layers, batch)
    result["hit_rate_8_pairs"] = eval_common._eval_hit_rate(
        model, layers, batch, 8)
    result["hit_rate_64_pairs"] = eval_common._eval_hit_rate(
        model, layers, batch, 64)
    result["hit_rate_128_pairs"] = eval_common._eval_hit_rate(
        model, layers, batch, 128)
    result["margin_128_pairs"] = eval_common._eval_margin(
        model, layers, batch, 128)
    # Reproduction check vs the 58 control (recorded matrix-19 numbers).
    result["control_mqar"] = 0.9087890625
    result["control_sweep64"] = 0.616650390625
    result["control_sweep128"] = 0.34349365234375
    result["reproduces_control"] = bool(
        abs(acc - 0.9087890625) <= 0.005
        and abs(result["mqar_pair_sweep"]["64"] - 0.616650390625) <= 0.005
        and abs(result["mqar_pair_sweep"]["128"] - 0.34349365234375) <= 0.005)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-load77-base-mqar.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def _load_base():
    model = _fresh_base(0)
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


def _init_adapter(batch, gen):
    """Per-row rank-4 adapters for both read layers. A zero-init,
    B small-random (spec) — dW = 0 at K=0. Returns a list (per layer)
    of (Ak, Bk, Av, Bv), each requiring grad."""
    layers_ad = []
    for _ in range(2):
        Ak = torch.zeros(batch, 16, RANK, requires_grad=True)
        Bk = torch.randn(batch, RANK, 64, generator=gen) * 0.02
        Bk.requires_grad_(True)
        Av = torch.zeros(batch, 16, RANK, requires_grad=True)
        Bv = torch.randn(batch, RANK, 64, generator=gen) * 0.02
        Bv.requires_grad_(True)
        layers_ad.append((Ak, Bk, Av, Bv))
    return layers_ad


def _adapter_tensors(layers_ad):
    return [t for quad in layers_ad for t in quad]


def _adapter_norm(layers_ad):
    """Mean ||dW||_F over rows, layers, and both projections."""
    norms = []
    for (Ak, Bk, Av, Bv) in layers_ad:
        for A, B in ((Ak, Bk), (Av, Bv)):
            dW = torch.einsum("blr,brd->bld", A, B)
            norms.append(dW.norm(dim=(1, 2)))
    return float(torch.cat(norms).mean().detach())


def _set_adapters(model, layers_ad):
    layers = load58_layers(model)
    for layer, quad in zip(layers, layers_ad):
        layer.set_adapter(quad)


def _clear_adapters(model):
    for layer in load58_layers(model):
        layer.set_adapter(None)


def _inner_batch(x, P, random_pairs=False, gen=None):
    """Inner sequence for one eval batch: store + sep + store keys in
    store order, targets = store values. x is the eval batch
    (B, 2P+1+Q) from batch_mqar2: pairs flat, sep (vocab-1), queries.
    random_pairs shuffles the TARGET values within each row (the
    store itself stays true — the supervision pairs keys with wrong
    values)."""
    B = x.shape[0]
    pairs = x[:, :2 * P].reshape(B, P, 2)
    keys = pairs[:, :, 0]
    vals = pairs[:, :, 1]
    sep = x[:, 2 * P:2 * P + 1]
    x_in = torch.cat([pairs.reshape(B, -1), sep, keys], dim=1)
    if random_pairs:
        perm = torch.stack([torch.randperm(P, generator=gen)
                            for _ in range(B)])
        vals = torch.gather(vals, 1, perm)
    y_in = torch.zeros_like(x_in)
    mask_in = torch.zeros_like(x_in, dtype=torch.float32)
    qpos = torch.arange(2 * P + 1, 2 * P + 1 + P)
    y_in[:, qpos] = vals
    mask_in[:, qpos] = 1.0
    return x_in, y_in, mask_in


def eval_adapted(model, P, K, n_batches=10, random_pairs=False,
                 seed_base=90000):
    """Mean accuracy at load P with K adaptation steps, plus mean
    ||dW|| after K steps, mean inner loss, and wall time. Eval
    batches mirror _eval_generic exactly (seeds 90000+i)."""
    accs, norms, inner_losses = [], [], []
    t0 = time.time()
    for i in range(n_batches):
        x, y, mask = get_batch("mqar", 64, seed=seed_base + i,
                               n_pairs=P, n_queries=P)
        gen = torch.Generator().manual_seed(1234 + i * 17 + P)
        layers_ad = _init_adapter(64, gen)
        _set_adapters(model, layers_ad)
        x_in, y_in, mask_in = _inner_batch(
            x, P, random_pairs=random_pairs, gen=gen)
        for _ in range(K):
            logits_in = model(x_in)
            loss_in = masked_ce(logits_in, y_in, mask_in)
            loss_in.backward()
            with torch.no_grad():
                for p in _adapter_tensors(layers_ad):
                    if p.grad is not None:
                        p -= INNER_LR * p.grad
                        p.grad = None
            inner_losses.append(float(loss_in.detach()))
        norms.append(_adapter_norm(layers_ad))
        with torch.no_grad():
            for quad in layers_ad:
                for p in quad:
                    p.requires_grad_(False)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
        _clear_adapters(model)
    return {
        "accuracy": float(sum(accs) / len(accs)),
        "adapter_norm_mean": float(sum(norms) / len(norms)),
        "inner_loss_mean": (float(sum(inner_losses) / len(inner_losses))
                            if inner_losses else None),
        "seconds": round(time.time() - t0, 1),
    }


def run_smoke():
    model = _load_base()
    layers = load58_layers(model)
    # K=0 must reproduce the base eval exactly (adapter at zero IS
    # the base model). Reference: plain _eval_generic at 8 pairs.
    with torch.no_grad():
        ref, _, *_ = eval_common._eval_generic(
            model, layers, "mqar", 64, None, n_batches=3,
            n_pairs=8, n_queries=8)
    k0 = eval_adapted(model, 8, 0, n_batches=3)
    k3 = eval_adapted(model, 8, 3, n_batches=3)
    t0 = time.time()
    with torch.no_grad():
        eval_common._eval_generic(model, layers, "mqar", 64, None,
                                  n_batches=3, n_pairs=8, n_queries=8)
    base_secs = time.time() - t0
    result = {
        "model": "load77", "candidate": 77, "stage": "smoke",
        "task": "mqar", "steps": 200, "batch": 64, "seed": 0, "d": 64,
        "params": model.n_params(),
        "heldout_accuracy": k0["accuracy"],
        "k0_accuracy_8_pairs": k0["accuracy"],
        "k0_reference_accuracy_8_pairs": ref,
        "k0_reproduces_base": bool(abs(k0["accuracy"] - ref) <= 0.005),
        "k3_accuracy_8_pairs": k3["accuracy"],
        "k3_inner_loss_mean": k3["inner_loss_mean"],
        "k3_adapter_norm_mean": k3["adapter_norm_mean"],
        "k3_adapter_norm_gt_1e-3": bool(k3["adapter_norm_mean"] > 1e-3),
        "k3_seconds": k3["seconds"],
        "base_eval_seconds_3_batches": round(base_secs, 1),
        "wall_ratio_k3_vs_base": (round(k3["seconds"] / base_secs, 2)
                                  if base_secs > 0 else None),
    }
    result["smoke_pass"] = bool(
        result["k0_reproduces_base"]
        and math.isfinite(k3["inner_loss_mean"] or float("nan"))
        and result["k3_adapter_norm_gt_1e-3"]
        and (result["wall_ratio_k3_vs_base"] or 99) <= 5.0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-load77-mqar-s200.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_adapt():
    model = _load_base()
    result = {
        "model": "load77", "candidate": 77, "stage": "headline",
        "task": "mqar", "batch": 64, "seed": 0, "d": 64,
        "params": model.n_params(),
        "adapt": {"rank": RANK, "lr": INNER_LR,
                  "inner_loss": "CE value-from-key on the row's own "
                                "store pairs (store + sep + store keys, "
                                "targets store values)",
                  "base": "58 hops=1 control, frozen (see base note in "
                          "torch-load77-base-mqar.json)"},
        "bars": {"mqar_ge": 0.9088, "sweep64_ge": 0.617,
                 "sweep128_ge": 0.421},
    }
    t0 = time.time()
    for K in (0, 3):
        sweep, norms = {}, {}
        for P in (4, 8, 16, 32, 64, 128):
            r = eval_adapted(model, P, K)
            sweep[str(P)] = r["accuracy"]
            norms[str(P)] = r["adapter_norm_mean"]
        result[f"k{K}_sweep"] = sweep
        result[f"k{K}_adapter_norm"] = norms
        result[f"k{K}_mqar_8_pairs"] = sweep["8"]
    # K-sweep at 64/128.
    for K in (1, 5):
        for P in (64, 128):
            r = eval_adapted(model, P, K)
            result[f"k{K}_acc_{P}_pairs"] = r["accuracy"]
            result[f"k{K}_adapter_norm_{P}_pairs"] = r["adapter_norm_mean"]
    # Random-pair control, K=3 at 64/128.
    for P in (64, 128):
        r = eval_adapted(model, P, 3, random_pairs=True)
        result[f"random_pairs_k3_acc_{P}_pairs"] = r["accuracy"]
        result[f"random_pairs_k3_adapter_norm_{P}_pairs"] = (
            r["adapter_norm_mean"])
    result["seconds"] = round(time.time() - t0, 1)
    k0, k3 = result["k0_sweep"], result["k3_sweep"]
    result["headline_mqar_k3"] = k3["8"]
    result["headline_sweep64_k3"] = k3["64"]
    result["headline_sweep128_k3"] = k3["128"]
    result["k0_reproduces_control"] = bool(
        abs(k0["8"] - 0.9087890625) <= 0.005
        and abs(k0["64"] - 0.616650390625) <= 0.005
        and abs(k0["128"] - 0.34349365234375) <= 0.005)
    result["random_pair_flat_128"] = bool(
        abs(result["random_pairs_k3_acc_128_pairs"] - k0["128"]) <= 0.02)
    result["k_sweep_monotone"] = bool(
        k0["64"] <= result["k1_acc_64_pairs"] <= k3["64"]
        and k0["128"] <= result["k1_acc_128_pairs"] <= k3["128"])
    result["verdict"] = (
        "PASS" if (k3["8"] >= 0.9088 and k3["64"] >= 0.617
                   and k3["128"] >= 0.421
                   and result["k0_reproduces_control"]
                   and result["random_pair_flat_128"])
        else "KILL")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "torch-load77-mqar.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-base", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    if args.train_base:
        train_base(steps=args.steps, seed=args.seed,
                   resume=args.resume, ckpt_interval=args.ckpt_interval)
    elif args.smoke:
        run_smoke()
    elif args.adapt:
        run_adapt()
    else:
        ap.error("choose one of --train-base / --smoke / --adapt")
