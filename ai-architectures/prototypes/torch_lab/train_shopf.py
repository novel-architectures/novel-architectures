"""Train + evaluate candidate 47 (Sparse Hopfield Memory).

Usage:
  python3 train_shopf.py --task copy --steps 200            (smoke test)
  python3 train_shopf.py --task copy --steps 200 --top-k 2  (k sweep)
  python3 train_shopf.py --task mqar --steps 2000           (headline)
  python3 train_shopf.py --task copy --steps 1500
  python3 train_shopf.py --task rcopy --steps 1500          (expected weak)
  python3 train_shopf.py --task parity --steps 1000
  python3 train_shopf.py --task switch --steps 2000
  python3 train_shopf.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py
and the candidate 43 runs in train_hopf.py, so the comparison is
clean. Two Sparse Hopfield layers in Block form (+ MLP). One read
step only — no attractor iteration (43: T=1 ≡ T=4, decoration).

Writes ai-architectures/results/torch-shopf-<task>[-sN][-seedN][-kN].json
with the same core fields as train_hopf.py plus sparse diagnostics
(effective support / read entropy / top-1 hit rate at 8 and 64
pairs / beta) and the falsifier verdicts from candidate 47's spec.

CORRECTION (same structural problem as 37/42/43): the write key
binds the PREVIOUS token's state, and the query shares the key
projection (tied) — see sparse_hopf.py. Without that, the read
cannot start on top of the right pattern by construction.

Sparsity ablation (the spec's mandatory mechanism test): eval-time
dense softmax over the full store on the same trained weights
(43's read). If sparse does not beat dense by >=5 pts on MQAR at
64 pairs, sparsity is decoration — 45 already showed hard top-k
on untrained keys collapses the same way, so 47 has to earn the
gap on learned keys.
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
from sparse_hopf import SparseHopfieldLayer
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


def build_shopf(vocab, d=64, key_dim=16, val_dim=16, top_k=4,
                beta_fixed=None):
    layers = [Block(d, SparseHopfieldLayer(d, key_dim=key_dim, val_dim=val_dim,
                                           top_k=top_k, beta_fixed=beta_fixed)),
              Block(d, SparseHopfieldLayer(d, key_dim=key_dim, val_dim=val_dim,
                                           top_k=top_k, beta_fixed=beta_fixed))]
    return SequenceModel(vocab, d, layers, "shopf")


def shopf_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None, dense=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_dense(dense)


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None,
                 dense=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation on the same weights. No counter in this
    candidate, so parity is expected at chance — reported, never a
    kill."""
    _set_eval(layers, ablate, dense)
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
                  ablate=None, dense=None, **kw):
    _set_eval(layers, ablate, dense)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    supports, ents, betas = [], [], []
    expected_supports = []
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
            supports.append(sum(l.last_support for l in layers) / len(layers))
            ents.append(sum(l.last_read_entropy for l in layers) / len(layers))
            betas.append(sum(l.last_beta for l in layers) / len(layers))
            # Expected mean support for a top-k read on a sequence of
            # length T: mean over steps of min(k, t+1) — the store
            # holds t+1 patterns at step t, so the warm-up steps
            # pull the mean below k. Comparing raw support to k
            # flags a measurement artifact, not a mechanism finding.
            k = layers[0].top_k
            T = x.shape[1]
            expected_supports.append(
                sum(min(k, t + 1) for t in range(T)) / T)
    _set_eval(layers)
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)),
            float(sum(spreads) / len(spreads)),
            float(sum(supports) / len(supports)),
            float(sum(ents) / len(ents)),
            float(sum(betas) / len(betas)),
            float(sum(expected_supports) / len(expected_supports)))


def _eval_hit_rate(model, layers, batch, n_pairs, n_batches=5):
    """Top-1 hit rate on MQAR: for each query position, is the
    argmax read pattern the stored pattern whose key token equals
    the query token? The write at step s binds key_proj(x_{s-1}),
    so the stored pattern for key token at position j is entry
    j+1 in the store. Reported per layer, averaged."""
    _set_eval(layers)
    model.eval()
    hits, total = 0, 0
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            _ = model(x)
            B, T = x.shape
            for l in layers:
                top1 = l.last_top1  # (B, T) argmax pattern index
                for b in range(B):
                    for t in range(T):
                        if not mask[b, t]:
                            continue
                        # Keys live at EVEN positions in the pair
                        # block (0..2P-1); values at odd ones can
                        # coincidentally equal the query token, so
                        # only even positions count. Take the first
                        # matching key — duplicate keys make the
                        # query ambiguous anyway. The write at step
                        # s binds key_proj(x_{s-1}), so the stored
                        # entry for key token at position j is j+1.
                        js = [j for j in range(0, 2 * n_pairs, 2)
                              if int(x[b, j].item()) == int(x[b, t].item())]
                        if not js:
                            continue
                        true_idx = js[0] + 1
                        total += 1
                        if int(top1[b, t].item()) == true_idx:
                            hits += 1
    _set_eval(layers)
    return float(hits / total) if total else 0.0


def _eval_mqar_sweep(model, layers, batch, n_batches=10, dense=None):
    """MQAR accuracy at 4/8/16/32/64 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64):
        acc, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                              n_batches=n_batches,
                                              n_pairs=P, n_queries=P,
                                              dense=dense)
        sweep[str(P)] = acc
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, top_k=4, beta_fixed=None,
        train_len=16, eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_shopf(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
                        top_k=top_k, beta_fixed=beta_fixed)
    layers = shopf_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    ent_traj, spread_traj, support_traj, beta_traj = [], [], [], []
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
            ent_traj.append(sum(l.last_read_entropy for l in layers) / len(layers))
            spread_traj.append(sum(l.last_key_spread for l in layers) / len(layers))
            support_traj.append(sum(l.last_support for l in layers) / len(layers))
            beta_traj.append(sum(l.last_beta for l in layers) / len(layers))
    result = {
        "model": "shopf",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "top_k": top_k,
        "beta_fixed": beta_fixed,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "mean_read_entropy": float(sum(ent_traj) / len(ent_traj)) if ent_traj else 0.0,
        "late_read_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "read_entropy_traj": [round(v, 3) for v in ent_traj],
        "key_spread_traj": [round(v, 3) for v in spread_traj],
        "mean_key_spread": float(sum(spread_traj) / len(spread_traj)) if spread_traj else 0.0,
        "late_key_spread": float(spread_traj[-1]) if spread_traj else 0.0,
        "support_traj": [round(v, 2) for v in support_traj],
        "mean_support": float(sum(support_traj) / len(support_traj)) if support_traj else 0.0,
        "late_support": float(support_traj[-1]) if support_traj else 0.0,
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
        acc, ev_loss, spread, support, ent, beta, exp_support = _eval_generic(
            model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        result["key_spread"] = spread
        result["read_support"] = support
        result["expected_support"] = exp_support
        result["read_entropy"] = ent
        result["beta"] = beta
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
        # Eval-time ablation on the same trained weights: zero the
        # sparse read. If the task stays solved, the memory is decoration.
        r_acc, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                ablate="read")
        result["ablation_read"] = r_acc
        # Sparsity ablation: dense softmax over the full store on the
        # same weights (43's read). Sparse must beat dense by >=5 pts
        # at 64 pairs or sparsity is decoration.
        d_acc, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                dense=True)
        result["accuracy_dense"] = d_acc
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
            sweep_dense = _eval_mqar_sweep(model, layers, batch, dense=True)
            result["mqar_pair_sweep_dense"] = sweep_dense
            result["hit_rate_8_pairs"] = _eval_hit_rate(model, layers, batch, 8)
            result["hit_rate_64_pairs"] = _eval_hit_rate(model, layers, batch, 64)
    # Falsifier verdicts from the candidate 47 spec.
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
        dense64 = result["mqar_pair_sweep_dense"]["64"] * 100
        result["falsifier_sparsity"] = (
            "PASS-SPARSE-BEATS-DENSE" if sweep64 - dense64 >= 5.0 else
            "KILL-SPARSE-DECORATION")
        abl = result["ablation_read"] * 100
        result["falsifier_read_ablation"] = (
            "KILL-DECORATION" if abl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-READ-USED")
        # Support is exactly min(k, N) by construction; the check is
        # a sanity flag that the mask is what the spec says it is,
        # judged against the warm-up-aware expectation, not raw k.
        result["falsifier_support"] = (
            "OK-SUPPORT-AT-K"
            if abs(result["read_support"] - result["expected_support"]) <= 0.5
            else "FLAG-SUPPORT-DRIFT")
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
        # (6.25%), support at k, sparse accuracy >= dense accuracy on
        # the same weights (the selection must not hurt before it can
        # help).
        support_ok = (abs(result["read_support"] - result["expected_support"])
                      <= 0.5)
        sparse_ok = result["heldout_accuracy"] >= result["accuracy_dense"]
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.0625
              and support_ok and sparse_ok)
        result["smoke_pass"] = bool(ok)
        result["smoke_support_ok"] = bool(support_ok)
        result["smoke_sparse_ge_dense"] = bool(sparse_ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if beta_fixed is not None:
        suffix += f"-b{beta_fixed}"
    if top_k != 4:
        suffix += f"-k{top_k}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    path = RESULTS / f"torch-shopf-{task}{suffix}.json"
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
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, top_k=args.top_k,
        beta_fixed=args.beta, train_len=args.train_len,
        eval_lens=tuple(args.eval_lens), seed=args.seed)
