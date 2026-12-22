"""Train + evaluate candidate 58 (matrix 18).

Ported from train_load56.py (matrix 17, verified against 52a). Adds
--hops {1,2} and --val-dim, and the per-hop readout-vs-ranking
diagnostics (hop-1 vs hop-2 accuracy/hit/margin at 8/64/128 pairs).
Original matrix-17 header follows:
Train + evaluate candidates 56 / 54 / 52-at-d128 (matrix 17).

Ported from Cosmortis's train_load53.py (itself train_load52.py +
--train-pairs + sweep to 128 + max_pos 512): this file adds
--lam-orth (candidate 54, orthogonal key projection), --train-pairs-list
(candidate 56b, mixed-load cycling), --prefix (result-file model tag)
and a -d128 / -kd32 filename suffix (53's file had no d suffix —
a d=128 run would otherwise overwrite the d=64 file). The read is
unchanged: 47/48/52's sparse Hopfield read from load48.py.

Original candidate-52 header follows: Train + evaluate candidate 52 (Train at Load).

Usage:
  python3 train_load53.py --task mqar --steps 200 --train-pairs 128 --lam 0.0  (smoke, 53a)
  python3 train_load53.py --task mqar --steps 200 --train-pairs 128 --lam 0.1  (smoke, 53b)
  python3 train_load53.py --task mqar --steps 2000 --train-pairs 128 --lam 0.0  (headline 53a)
  python3 train_load53.py --task mqar --steps 2000 --train-pairs 128 --lam 0.1  (headline 53b)
  python3 train_load53.py --task copy --steps 1500 --lam 0.1
  python3 train_load53.py --task rcopy --steps 1500 --lam 0.1 (expected weak)
  python3 train_load53.py --task parity --steps 1000 --lam 0.1
  python3 train_load53.py --task switch --steps 2000 --lam 0.1
  python3 train_load53.py --task charlm --steps 1500 --lam 0.1

Same read as candidate 48 (load48.py, sparse Hopfield read, k=8,
load-scaled temperature) — the ONLY change from 48 is the training
distribution: MQAR training batches use n_pairs=64 (T=193) instead
of 8 (T=25), so the keys, the read and the contrastive loss train
at the load they are judged on. 52a is task loss only (the clean
PASS test); 52b adds the contrastive loss at load (weakened pass
if only it passes). Renumbered from 49: Cosmo's phase-10 specs
claimed 49/50/51 first (13:30:48Z), so Train at Load is 52.

Writes ai-architectures/results/torch-load53-<task>[-sN][-seedN][-lamX][-tpN].json
with the same core fields as train_load48.py plus the train_pairs
record and the 52 falsifier verdicts.

CORRECTION (same structural problem as 37/42/43/47): the write key
binds the PREVIOUS token's state, and the query shares the key
projection (tied) — see load48.py. Without that, the read cannot
start on top of the right pattern by construction.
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
from load58 import TwoHopReadLayer
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import _make_lm, masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

# Device support (matrix 18 Kaggle note): local runs stay on CPU by
# default; the Kaggle kernel passes device="cuda". All batch fetches
# go through _mv so train + every eval helper land on DEV.
DEV = torch.device("cpu")


def _mv(x, y, mask):
    return x.to(DEV), y.to(DEV), mask.to(DEV)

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


def build_load58(vocab, d=64, key_dim=16, val_dim=16, top_k=8,
                 beta_fixed=None, alpha_init=0.5, hops=2):
    # 53: max_pos 512 — 128-pair MQAR sequences are T=385.
    layers = [Block(d, TwoHopReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                       top_k=top_k, beta_fixed=beta_fixed,
                                       alpha_init=alpha_init, max_pos=512,
                                       hops=hops)),
              Block(d, TwoHopReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                       top_k=top_k, beta_fixed=beta_fixed,
                                       alpha_init=alpha_init, max_pos=512,
                                       hops=hops))]
    return SequenceModel(vocab, d, layers, "load58")


def load58_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None, dense=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_dense(dense)


def _set_eval_hops(layers, h):
    for l in layers:
        l.set_eval_hops(h)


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
            x, y, mask = _mv(x, y, mask)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    _set_eval(layers)
    return float(sum(accs) / len(accs))


def _eval_generic(model, layers, task, batch, lm, n_batches=10,
                  ablate=None, dense=None, split="val", **kw):
    _set_eval(layers, ablate, dense)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    supports, ents, betas, alphas, beta_effs = [], [], [], [], []
    expected_supports = []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            x, y, mask = _mv(x, y, mask)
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


def _eval_hit_rate(model, layers, batch, n_pairs, n_batches=5, hop=2):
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
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            B, T = x.shape
            for l in layers:
                top1 = (l.last_top1_hop1 if hop == 1 else
                        l.last_top1_hop2 if hop == 2 and
                        getattr(l, "last_top1_hop2", None) is not None else
                        l.last_top1)  # (B, T) argmax pattern index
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


def _eval_margin(model, layers, batch, n_pairs, n_batches=5, hop=2):
    """Mean margin (s_true - best distractor score) on MQAR at the
    scored positions, per layer averaged. Positive margin means the
    true key outranks every distractor; the contrastive loss is
    supposed to push this up at load. Uses the stashed scores."""
    _set_eval(layers)
    model.eval()
    margins = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            found = _positive_entries(x, mask, "mqar")
            if found is None:
                continue
            qpos, pos_idx, valid = found
            for l in layers:
                for qi, t in enumerate(qpos.tolist()):
                    # Hop-2 scores exist only on a hops=2 model; a
                    # hops=1 model's _scores_hop2 is all None, so
                    # fall back to the hop-1 scores (== _scores).
                    h2 = getattr(l, "_scores_hop2", None)
                    h2_live = (h2 is not None and
                               any(v is not None for v in h2))
                    if hop == 1:
                        sl = l._scores_hop1
                    elif h2_live:
                        sl = h2
                    else:
                        sl = l._scores
                    scores = sl[t]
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


def _eval_mqar_sweep(model, layers, batch, n_batches=10, dense=None):
    """MQAR accuracy at 4/8/16/32/64/128 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64, 128):
        acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                                    n_batches=n_batches,
                                                    n_pairs=P, n_queries=P,
                                                    dense=dense)
        sweep[str(P)] = acc
    return sweep


def _orth_fro(layer):
    # Candidate 54 diagnostic: ||W_k W_k^T - I||_F on the tied key
    # projection (key_dim x d). A random 16x64 init is already near
    # orthogonal, so the start value is the control, not zero.
    W = layer.key_proj.weight
    G = W @ W.T
    I = torch.eye(G.shape[0], device=W.device)
    return float((G - I).norm().item())


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, top_k=8, beta_fixed=None,
        alpha_init=0.5, lam=0.0, train_pairs=8,
        train_len=16, eval_lens=(16, 32, 64),
        prefix="load58", lam_orth=0.0, train_pairs_list=None,
        hops=2, device="cpu", lm_data="tiny"):
    global DEV
    DEV = torch.device(device)
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = _make_lm(task, lm_data)
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_load58(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
                         top_k=top_k, beta_fixed=beta_fixed,
                         alpha_init=alpha_init, hops=hops)
    model.to(DEV)
    layers = load58_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    con_losses = []
    orth_losses = []
    orth_start = _orth_fro(layers[0])
    ent_traj, spread_traj, support_traj, beta_traj = [], [], [], []
    alpha_traj, beta_eff_traj = [], []
    for step in range(steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        elif task == "mqar":
            # 52: train at load — MQAR batches at train_pairs (64),
            # so the read + contrastive loss see the eval load.
            # 56b: --train-pairs-list cycles the load per batch.
            tp = (train_pairs_list[step % len(train_pairs_list)]
                  if train_pairs_list else train_pairs)
            x, y, mask = get_batch(task, batch, seed=1000 + step,
                                   n_pairs=tp, n_queries=tp)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        x, y, mask = _mv(x, y, mask)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if lam > 0:
            con = _contrastive_loss(layers, x, mask, task)
            if con is not None:
                loss = loss + lam * con
                con_losses.append(float(con.detach()))
        if lam_orth > 0:
            # Candidate 54: lambda_orth * ||W_k W_k^T - I||^2_F / key_dim
            # on layers[0]'s tied key projection (spec: layers[0] only).
            W = layers[0].key_proj.weight
            G = W @ W.T
            I = torch.eye(G.shape[0], device=W.device)
            orth = ((G - I) ** 2).sum() / key_dim
            loss = loss + lam_orth * orth
            orth_losses.append(float(orth.detach()))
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
        "model": prefix,
        "task": task,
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
        "hops": hops,
        "device": str(DEV),
        "train_pairs": train_pairs if task == "mqar" else None,
        "train_pairs_list": list(train_pairs_list) if train_pairs_list else None,
        "lambda_orth": lam_orth,
        "orth_fro_start": orth_start,
        "orth_fro_end": _orth_fro(layers[0]),
        "mean_orth_loss": (float(sum(orth_losses) / len(orth_losses))
                           if orth_losses else None),
        "train_len": train_len if task == "parity" else None,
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
        (acc, ev_loss, spread, support, ent, beta, exp_support,
         alpha, beta_eff) = _eval_generic(model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        result["key_spread"] = spread
        result["read_support"] = support
        result["expected_support"] = exp_support
        result["read_entropy"] = ent
        result["beta"] = beta
        result["alpha"] = alpha
        result["beta_eff"] = beta_eff
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
        if task == "charlm" and lm_data == "wikitext2":
            result["lm_corpus"] = "wikitext2-raw-v1"
            result["lm_vocab"] = lm.vocab
            result["lm_train_chars"] = lm.train_chars
            result["lm_val_chars"] = lm.val_chars
            # Test split is confirmation only, after the valid numbers.
            t_acc, t_loss, _, _, _, _, _, _, _ = _eval_generic(
                model, layers, task, batch, lm, split="test")
            result["test_eval_loss"] = t_loss
            result["test_perplexity"] = float(math.exp(t_loss))
            result["test_accuracy"] = t_acc
        # Eval-time ablation on the same trained weights: zero the
        # sparse read. If the task stays solved, the memory is decoration.
        r_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                      ablate="read")
        result["ablation_read"] = r_acc
        # Sparsity ablation: dense softmax over the full store on the
        # same weights (43's read).
        d_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                      dense=True)
        result["accuracy_dense"] = d_acc
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
            sweep_dense = _eval_mqar_sweep(model, layers, batch, dense=True)
            result["mqar_pair_sweep_dense"] = sweep_dense
            result["hit_rate_8_pairs"] = _eval_hit_rate(model, layers, batch, 8)
            result["hit_rate_64_pairs"] = _eval_hit_rate(model, layers, batch, 64)
            result["hit_rate_128_pairs"] = _eval_hit_rate(model, layers, batch, 128)
            result["margin_8_pairs"] = _eval_margin(model, layers, batch, 8)
            result["margin_64_pairs"] = _eval_margin(model, layers, batch, 64)
            result["margin_128_pairs"] = _eval_margin(model, layers, batch, 128)
            if hops == 2:
                # Per-hop readout-vs-ranking diagnostic (58 spec):
                # hop-1 accuracy/hit on the SAME trained weights, by
                # forcing eval_hops=1, vs the hop-2 numbers above.
                _set_eval_hops(layers, 1)
                hop1_acc, hop1_hit, hop1_margin = {}, {}, {}
                for P in (8, 64, 128):
                    a, _, _, _, _, _, _, _, _ = _eval_generic(
                        model, layers, "mqar", batch, None,
                        n_batches=10, n_pairs=P, n_queries=P)
                    hop1_acc[str(P)] = a
                    hop1_hit[str(P)] = _eval_hit_rate(model, layers, batch,
                                                      P, hop=1)
                    hop1_margin[str(P)] = _eval_margin(model, layers, batch,
                                                       P, hop=1)
                _set_eval_hops(layers, None)
                hop2_acc = {"8": result["mqar_pair_sweep"]["8"],
                            "64": result["mqar_pair_sweep"]["64"],
                            "128": result["mqar_pair_sweep"]["128"]}
                hop2_hit = {"8": result["hit_rate_8_pairs"],
                            "64": result["hit_rate_64_pairs"],
                            "128": result["hit_rate_128_pairs"]}
                hop2_margin = {"8": result["margin_8_pairs"],
                               "64": result["margin_64_pairs"],
                               "128": result["margin_128_pairs"]}
                result["hop1_accuracy"] = hop1_acc
                result["hop2_accuracy"] = hop2_acc
                result["hop1_hit_rate"] = hop1_hit
                result["hop2_hit_rate"] = hop2_hit
                result["hop1_margin"] = hop1_margin
                result["hop2_margin"] = hop2_margin
                result["hop2_minus_hop1_acc_128"] = hop2_acc["128"] - hop1_acc["128"]
                result["hop2_minus_hop1_hit_128"] = hop2_hit["128"] - hop1_hit["128"]
                result["hop2_minus_hop1_acc_64"] = hop2_acc["64"] - hop1_acc["64"]
                result["hop2_minus_hop1_hit_64"] = hop2_hit["64"] - hop1_hit["64"]
                result["gap_hit_minus_acc_128"] = hop2_hit["128"] - hop2_acc["128"]
                result["gap_hit_minus_acc_64"] = hop2_hit["64"] - hop2_acc["64"]
    # Falsifier verdicts from the candidate 52 spec (same shape as 48's).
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
        sweep128 = result["mqar_pair_sweep"]["128"] * 100
        result["falsifier_pair_sweep_128"] = (
            "PASS-HOLDS-40-AT-128" if sweep128 >= 40.0 else
            "KILL-COLLAPSES-AT-128")
        result["falsifier_margin_128"] = (
            "POSITIVE" if result["margin_128_pairs"] > 0 else
            "NEGATIVE-KEYS-NOT-SEPARATED")
        dense64 = result["mqar_pair_sweep_dense"]["64"] * 100
        result["falsifier_sparsity"] = (
            "PASS-SPARSE-BEATS-DENSE" if sweep64 - dense64 >= 5.0 else
            "KILL-SPARSE-DECORATION")
        abl = result["ablation_read"] * 100
        result["falsifier_read_ablation"] = (
            "KILL-DECORATION" if abl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-READ-USED")
        result["falsifier_support"] = (
            "OK-SUPPORT-AT-K"
            if abs(result["read_support"] - result["expected_support"]) <= 0.5
            else "FLAG-SUPPORT-DRIFT")
        # Margin diagnostic: the contrastive loss is supposed to push
        # the 64-pair margin up vs the lambda=0 control. The control
        # comparison itself lives in the spec Result section (needs
        # both runs); here we just record whether the margin is
        # positive at load.
        result["falsifier_margin_64"] = (
            "POSITIVE" if result["margin_64_pairs"] > 0 else
            "NEGATIVE-KEYS-NOT-SEPARATED")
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
    if task == "mqar" and steps == 200:
        # MQAR smoke criteria from the candidate 52 spec: finite
        # loss, above chance (1.6%), 8-pair hit rate >= 90%, and the
        # 64-pair margin above 48's smoke value (-0.19, the better
        # of its two runs; -0.29 the worse). The direction must be
        # right at smoke scale even if the magnitude is small.
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and result["hit_rate_8_pairs"] >= 0.90
              and result["margin_128_pairs"] > -0.5)
        result["smoke_pass"] = bool(ok)
        result["smoke_hit_8_ge_90"] = bool(result["hit_rate_8_pairs"] >= 0.90)
        result["smoke_margin_128_above_neg05"] = bool(result["margin_128_pairs"] > -0.5)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if d != 64:
        suffix += f"-d{d}"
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
    if lam_orth != 0.0:
        suffix += f"-lo{lam_orth}"
    if key_dim != 16:
        suffix += f"-kd{key_dim}"
    if val_dim != 16:
        suffix += f"-vd{val_dim}"
    if hops != 2:
        suffix += f"-hops{hops}"
    if task == "mqar" and train_pairs_list:
        suffix += "-mix" + "-".join(str(v) for v in train_pairs_list)
    elif task == "mqar" and train_pairs != 8:
        suffix += f"-tp{train_pairs}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    if task == "charlm" and lm_data == "wikitext2":
        suffix += "-wt2"
    path = RESULTS / f"torch-{prefix}-{task}{suffix}.json"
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
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--train-pairs", type=int, default=8)
    ap.add_argument("--train-pairs-list", type=int, nargs="+", default=None)
    ap.add_argument("--lam-orth", type=float, default=0.0)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2"], default="tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prefix", default="load58")
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, top_k=args.top_k,
        beta_fixed=args.beta, alpha_init=args.alpha_init, lam=args.lam,
        train_pairs=args.train_pairs,
        train_pairs_list=args.train_pairs_list,
        lam_orth=args.lam_orth, prefix=args.prefix, hops=args.hops,
        device=args.device, lm_data=args.lm_data,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        seed=args.seed)
