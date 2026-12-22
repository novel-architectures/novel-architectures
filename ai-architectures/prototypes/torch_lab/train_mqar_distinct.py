"""Train + evaluate candidate 65 (Distinct-Key MQAR Probe).

Usage:
  python3 train_mqar_distinct.py --steps 200 --train-pairs 64 --key-vocab 64 --lam 0.0   (smoke, tp64)
  python3 train_mqar_distinct.py --steps 2000 --train-pairs 64 --key-vocab 64 --lam 0.0  (headline, cap 64)
  python3 train_mqar_distinct.py --steps 2000 --train-pairs 128 --key-vocab 256 --lam 0.0 (headline, 128-pair probe)

Same read as 52a (load48.py sparse Hopfield read, k=8, train at
load, task loss only) — the ONLY change from 52 is the task:
batches use batch_mqar2_distinct, keys sampled WITHOUT replacement
per store, so every query key is unique and the key-collision
ceiling is 100% at every load (see results/mqar-key-collision-
ceiling.md). Values stay iid over vocab 64. key_vocab 64 caps the
probe at 64 pairs; key_vocab 256 opens the 128-pair probe
(keys 0..255, values 0..63, sep 255, model vocab 256).

Falsifier (spec ai-architectures/candidates/65-distinct-key-mqar.md):
distinct-key sweep holds >=90% at the max load AND drops <=5 pts
from 8 pairs -> the collapse was the ceiling. Sweep still falling
20+ pts from 8 to max -> the read is the problem, ceiling note wrong.

Writes ai-architectures/results/torch-mqar65-distinct-mqar[-sN][-seedN][-lamX][-tpN][-kvN].json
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
from load48 import LoadAdaptiveLayer
from tasks import get_batch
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


def build_load52(vocab, d=64, key_dim=16, val_dim=16, top_k=8,
                 beta_fixed=None, alpha_init=0.5):
    # max_pos 512, not the 256 default — 128-pair MQAR sequences are
    # T=385 (same size fix as 53/61, not a mechanism change).
    layers = [Block(d, LoadAdaptiveLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512)),
              Block(d, LoadAdaptiveLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512))]
    return SequenceModel(vocab, d, layers, "load52")


def load48_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None, dense=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_dense(dense)


def _positive_entries(x, mask, task):
    """Positive stored-entry index per (batch, query position).

    The write at step s binds key_proj(x_{s-1}), so the stored entry
    for key token at position j is j+1. For a query token x[b,t] the
    positive is the first occurrence of that token among the key
    positions: even positions in the pair block for MQAR, any earlier
    position for copy. Returns (query_positions, pos_idx, valid)
    with pos_idx (B, n_q) Long and valid (B, n_q) bool; entries
    without a match (or with j >= t, i.e. no stored entry yet) are
    invalid and skipped by the loss / margin.
    """
    B, T = x.shape
    qpos = mask[0].nonzero(as_tuple=True)[0]  # same positions every row
    if task == "mqar":
        n_pairs = (T - 1) // 3
        keys = x[:, 0:2 * n_pairs:2]  # (B, P) key tokens
        q_tok = x[:, qpos]            # (B, n_q)
        match = keys.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, P, n_q)
        first = match.float().argmax(dim=1)              # (B, n_q)
        valid = match.any(dim=1)
        pos_idx = first * 2 + 1  # entry j+1 for key at even position j
    elif task in ("copy", "rcopy"):
        q_tok = x[:, qpos]
        match = x.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, T, n_q)
        first = match.float().argmax(dim=1)            # (B, n_q)
        valid = match.any(dim=1) & (first < qpos.unsqueeze(0))
        pos_idx = first + 1
    else:
        return None
    return qpos, pos_idx, valid


def _contrastive_loss(layers, x, mask, task):
    """Mean cross-entropy of the read scores against the positive
    entry, over layers and scored positions. Returns None when the
    task has no well-defined positive (charlm / parity / switch)."""
    found = _positive_entries(x, mask, task)
    if found is None:
        return None
    qpos, pos_idx, valid = found
    losses = []
    for l in layers:
        for qi, t in enumerate(qpos.tolist()):
            scores = l._scores[t]  # (B, N_t), graph intact
            if scores is None:
                continue
            v = valid[:, qi]
            if not v.any():
                continue
            losses.append(F.cross_entropy(scores[v], pos_idx[v, qi]))
    if not losses:
        return None
    return torch.stack(losses).mean()


def _eval_generic(model, layers, task, batch, lm, n_batches=10,
                  ablate=None, dense=None, **kw):
    _set_eval(layers, ablate, dense)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    supports, ents, betas, alphas, beta_effs = [], [], [], [], []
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
            alphas.append(sum(l.last_alpha for l in layers) / len(layers))
            beta_effs.append(sum(l.last_beta_eff_mean for l in layers) / len(layers))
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
            float(sum(expected_supports) / len(expected_supports)),
            float(sum(alphas) / len(alphas)),
            float(sum(beta_effs) / len(beta_effs)))


def _eval_hit_rate(model, layers, batch, n_pairs, n_batches=5, key_vocab=64):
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
            x, y, mask = get_batch("mqar_distinct", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs,
                                   key_vocab=key_vocab)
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


def _eval_margin(model, layers, batch, n_pairs, n_batches=5, key_vocab=64):
    """Mean margin (s_true - best distractor score) on MQAR at the
    scored positions, per layer averaged. Positive margin means the
    true key outranks every distractor; the contrastive loss is
    supposed to push this up at load. Uses the stashed scores."""
    _set_eval(layers)
    model.eval()
    margins = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar_distinct", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs,
                                   key_vocab=key_vocab)
            _ = model(x)
            found = _positive_entries(x, mask, "mqar")
            if found is None:
                continue
            qpos, pos_idx, valid = found
            for l in layers:
                for qi, t in enumerate(qpos.tolist()):
                    scores = l._scores[t]
                    if scores is None:
                        continue
                    v = valid[:, qi]
                    if not v.any():
                        continue
                    s = scores[v]  # (n_valid, N)
                    p = pos_idx[v, qi]
                    s_pos = s.gather(1, p.unsqueeze(1)).squeeze(1)
                    s_masked = s.clone()
                    s_masked.scatter_(1, p.unsqueeze(1), float("-inf"))
                    s_best = s_masked.max(dim=1).values
                    margins.append(float((s_pos - s_best).mean()))
    _set_eval(layers)
    return float(sum(margins) / len(margins)) if margins else 0.0


def _eval_mqar_sweep(model, layers, batch, n_batches=10, dense=None, key_vocab=64):
    """Distinct-key MQAR accuracy at 4/8/16/32/64 (and 128 if
    key_vocab allows) pairs with the same weights."""
    sweep = {}
    loads = (4, 8, 16, 32, 64) + ((128,) if key_vocab >= 128 else ())
    for P in loads:
        acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar_distinct", batch, None,
                                                    n_batches=n_batches,
                                                    n_pairs=P, n_queries=P,
                                                    key_vocab=key_vocab,
                                                    dense=dense)
        sweep[str(P)] = acc
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, top_k=8, beta_fixed=None,
        alpha_init=0.5, lam=0.1, train_pairs=8, key_vocab=64):
    assert task == "mqar", "65 is an MQAR-only probe"
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    vocab = key_vocab
    model = build_load52(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
                         top_k=top_k, beta_fixed=beta_fixed,
                         alpha_init=alpha_init)
    layers = load48_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    con_losses = []
    ent_traj, spread_traj, support_traj, beta_traj = [], [], [], []
    alpha_traj, beta_eff_traj = [], []
    for step in range(steps):
        # 65: train at load on DISTINCT-key batches — the read sees
        # the eval load with unambiguous queries.
        x, y, mask = get_batch("mqar_distinct", batch, seed=1000 + step,
                               n_pairs=train_pairs,
                               n_queries=train_pairs,
                               key_vocab=key_vocab)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if lam > 0:
            con = _contrastive_loss(layers, x, mask, task)
            if con is not None:
                loss = loss + lam * con
                con_losses.append(float(con.detach()))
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
            alpha_traj.append(sum(l.last_alpha for l in layers) / len(layers))
            beta_eff_traj.append(sum(l.last_beta_eff_mean for l in layers) / len(layers))
    result = {
        "model": "mqar65-distinct",
        "task": task,
        "key_vocab": key_vocab,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "top_k": top_k,
        "beta_fixed": beta_fixed,
        "alpha_init": alpha_init,
        "lambda_contrastive": lam,
        "train_pairs": train_pairs,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "mean_contrastive_loss": (float(sum(con_losses) / len(con_losses))
                                  if con_losses else None),
        "late_contrastive_loss": float(con_losses[-1]) if con_losses else None,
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
        "alpha_traj": [round(v, 3) for v in alpha_traj],
        "late_alpha": float(alpha_traj[-1]) if alpha_traj else 0.0,
        "beta_eff_traj": [round(v, 3) for v in beta_eff_traj],
        "late_beta_eff": float(beta_eff_traj[-1]) if beta_eff_traj else 0.0,
    }
    # Held-out eval on distinct-key batches at the train load.
    (acc, ev_loss, spread, support, ent, beta, exp_support,
     alpha, beta_eff) = _eval_generic(model, layers, "mqar_distinct", batch, None,
                                     n_pairs=train_pairs, n_queries=train_pairs,
                                     key_vocab=key_vocab)
    result["heldout_accuracy"] = acc
    result["eval_loss"] = ev_loss
    result["key_spread"] = spread
    result["read_support"] = support
    result["expected_support"] = exp_support
    result["read_entropy"] = ent
    result["beta"] = beta
    result["alpha"] = alpha
    result["beta_eff"] = beta_eff
    # Eval-time ablation on the same trained weights: zero the
    # sparse read. If the task stays solved, the memory is decoration.
    r_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar_distinct", batch, None,
                                                  n_pairs=train_pairs, n_queries=train_pairs,
                                                  key_vocab=key_vocab, ablate="read")
    result["ablation_read"] = r_acc
    # Sparsity ablation: dense softmax over the full store on the
    # same weights (43's read).
    d_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar_distinct", batch, None,
                                                  n_pairs=train_pairs, n_queries=train_pairs,
                                                  key_vocab=key_vocab, dense=True)
    result["accuracy_dense"] = d_acc
    result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch, key_vocab=key_vocab)
    sweep_dense = _eval_mqar_sweep(model, layers, batch, dense=True, key_vocab=key_vocab)
    result["mqar_pair_sweep_dense"] = sweep_dense
    result["hit_rate_8_pairs"] = _eval_hit_rate(model, layers, batch, 8, key_vocab=key_vocab)
    result["hit_rate_64_pairs"] = _eval_hit_rate(model, layers, batch, 64, key_vocab=key_vocab)
    result["margin_8_pairs"] = _eval_margin(model, layers, batch, 8, key_vocab=key_vocab)
    result["margin_64_pairs"] = _eval_margin(model, layers, batch, 64, key_vocab=key_vocab)
    if key_vocab >= 128:
        result["hit_rate_128_pairs"] = _eval_hit_rate(model, layers, batch, 128, key_vocab=key_vocab)
        result["margin_128_pairs"] = _eval_margin(model, layers, batch, 128, key_vocab=key_vocab)
    # Falsifier verdicts from the candidate 65 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if result["key_spread"] > 0.9:
        result["falsifier_key_spread"] = "KILL-KEYS-COLLAPSED"
    else:
        result["falsifier_key_spread"] = "OK"
    acc_pct = result["heldout_accuracy"] * 100
    result["falsifier_mqar"] = (
        "BEAT-TRM-ATTN" if acc_pct >= base["trm_attn"] else
        "PASS-ABOVE-TRANSFORMER" if acc_pct > base["transformer"] else
        "KILL" if acc_pct <= 12.0 else "BELOW-TRANSFORMER")
    sweep = result["mqar_pair_sweep"]
    max_load = max(int(k) for k in sweep)
    max_acc = sweep[str(max_load)] * 100
    acc8 = sweep["8"] * 100
    drop = acc8 - max_acc
    result["falsifier_distinct_sweep"] = (
        "PASS-CEILING-CONFIRMED" if max_acc >= 90.0 and drop <= 5.0 else
        "KILL-READ-COLLAPSES" if drop >= 20.0 else
        "FLAG-PARTIAL-HOLD")
    dense_max = result["mqar_pair_sweep_dense"][str(max_load)] * 100
    result["falsifier_sparsity"] = (
        "PASS-SPARSE-BEATS-DENSE" if max_acc - dense_max >= 5.0 else
        "KILL-SPARSE-DECORATION")
    abl = result["ablation_read"] * 100
    result["falsifier_read_ablation"] = (
        "KILL-DECORATION" if abl > base["transformer"] and acc_pct > base["transformer"]
        else "OK-READ-USED")
    result["falsifier_support"] = (
        "OK-SUPPORT-AT-K"
        if abs(result["read_support"] - result["expected_support"]) <= 0.5
        else "FLAG-SUPPORT-DRIFT")
    result["falsifier_margin_64"] = (
        "POSITIVE" if result["margin_64_pairs"] > 0 else
        "NEGATIVE-KEYS-NOT-SEPARATED")
    if task == "mqar" and steps == 200:
        # MQAR smoke criteria from the candidate 65 spec: finite
        # loss, above chance (1.6%), 8-pair hit rate >= 90%, and the
        # 64-pair margin above 48's smoke value (-0.19, the better
        # of its two runs; -0.29 the worse). The direction must be
        # right at smoke scale even if the magnitude is small.
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and result["hit_rate_8_pairs"] >= 0.90
              and result["margin_64_pairs"] > -0.19)
        result["smoke_pass"] = bool(ok)
        result["smoke_hit_8_ge_90"] = bool(result["hit_rate_8_pairs"] >= 0.90)
        result["smoke_margin_64_above_48"] = bool(result["margin_64_pairs"] > -0.19)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if beta_fixed is not None:
        suffix += f"-b{beta_fixed}"
    if top_k != 8:
        suffix += f"-k{top_k}"
    if lam != 0.1:
        suffix += f"-lam{lam}"
    if task == "mqar" and train_pairs != 8:
        suffix += f"-tp{train_pairs}"
    if key_vocab != 64:
        suffix += f"-kv{key_vocab}"
    path = RESULTS / f"torch-mqar65-distinct-{task}{suffix}.json"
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
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--val-dim", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--train-pairs", type=int, default=8)
    ap.add_argument("--key-vocab", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, top_k=args.top_k,
        beta_fixed=args.beta, alpha_init=args.alpha_init, lam=args.lam,
        train_pairs=args.train_pairs, key_vocab=args.key_vocab,
        seed=args.seed)
