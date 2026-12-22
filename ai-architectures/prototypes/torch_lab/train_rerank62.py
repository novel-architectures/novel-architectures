"""Train + evaluate candidate 62 (Two-Stage Re-ranked Read).

Usage:
  python3 train_rerank62.py --task mqar --steps 200 --lam 0.0  (smoke, 62a)
  python3 train_rerank62.py --task mqar --steps 200 --lam 0.1  (smoke, 62b)
  python3 train_rerank62.py --task mqar --steps 2000 --lam 0.0  (headline 62a)
  python3 train_rerank62.py --task mqar --steps 2000 --lam 0.1  (headline 62b)
  python3 train_rerank62.py --task copy --steps 1500 --lam 0.1
  python3 train_rerank62.py --task rcopy --steps 1500 --lam 0.1 (expected weak)
  python3 train_rerank62.py --task parity --steps 1000 --lam 0.1
  python3 train_rerank62.py --task switch --steps 2000 --lam 0.1
  python3 train_rerank62.py --task charlm --steps 1500 --lam 0.1

Same store/write as candidate 53 (load48.py's store, tied query/key
projection, previous-token write binding, train at 128 pairs) — the
ONLY change from 53 is the read: stage 1 is the sparse Hopfield
top-k (k=8), stage 2 is a learned MLP re-ranker on (query, key_i,
value_i) triples, softmax over the 8, weighted value sum. 62a is
task loss only (the clean PASS test); 62b adds the contrastive loss
at load (weakened pass if only it passes). The control is free and
already committed: 53a (MQAR 89.14%, sweep 40.4% at 128 pairs,
hit128 57.6%, margin128 +0.073).

Writes ai-architectures/results/torch-rerank62-<task>[-sN][-seedN][-lamX][-tpN].json
with the same core fields as train_load53.py plus recall@8, the
stage-2-off sweep, and the 62 falsifier verdicts.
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
from rerank62 import RerankedReadLayer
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


def build_rerank62(vocab, d=64, key_dim=16, val_dim=16, top_k=8,
                   beta_fixed=None, alpha_init=0.5):
    # 62: max_pos 512, same as 53 — 128-pair MQAR sequences are
    # T=385 and the default table indexes out of range past 256.
    layers = [Block(d, RerankedReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512)),
              Block(d, RerankedReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512))]
    return SequenceModel(vocab, d, layers, "rerank62")


def load48_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None, rerank_off=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_rerank_off(rerank_off)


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
                 rerank_off=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation on the same weights. No counter in this
    candidate, so parity is expected at chance — reported, never a
    kill."""
    _set_eval(layers, ablate, rerank_off)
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
                  ablate=None, rerank_off=None, **kw):
    _set_eval(layers, ablate, rerank_off)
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


def _eval_margin(model, layers, batch, n_pairs, n_batches=5):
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


def _eval_mqar_sweep(model, layers, batch, n_batches=10, rerank_off=None):
    """MQAR accuracy at 4/8/16/32/64/128 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64, 128):
        acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                                    n_batches=n_batches,
                                                    n_pairs=P, n_queries=P,
                                                    rerank_off=rerank_off)
        sweep[str(P)] = acc
    return sweep


def _eval_recall_at_k(model, layers, batch, n_pairs, k=8, n_batches=5):
    """Stage-1 recall@k on MQAR: for each query position, is the
    stored pattern whose key token equals the query token among the
    top-k stage-1 candidates? The write at step s binds
    key_proj(x_{s-1}), so the stored pattern for key token at
    position j is entry j+1 in the store. The re-ranker can only
    help if the true key survives stage 1 — this is the gate."""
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
                topk = l.last_topk  # (B, T, k) stage-1 indices
                for b in range(B):
                    for t in range(T):
                        if not mask[b, t]:
                            continue
                        js = [j for j in range(0, 2 * n_pairs, 2)
                              if int(x[b, j].item()) == int(x[b, t].item())]
                        if not js:
                            continue
                        true_idx = js[0] + 1
                        total += 1
                        if int(true_idx) in topk[b, t].tolist():
                            hits += 1
    _set_eval(layers)
    return float(hits / total) if total else 0.0


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, top_k=8, beta_fixed=None,
        alpha_init=0.5, lam=0.1, train_pairs=128,
        train_len=16, eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_rerank62(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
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
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        elif task == "mqar":
            # 62: train at load — MQAR batches at train_pairs (128),
            # same as 53a, so the re-ranker is the only new variable.
            x, y, mask = get_batch(task, batch, seed=1000 + step,
                                   n_pairs=train_pairs,
                                   n_queries=train_pairs)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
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
        "model": "rerank62",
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
        "train_pairs": train_pairs if task == "mqar" else None,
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
        # Eval-time ablation on the same trained weights: zero the
        # re-ranked read. If the task stays solved, the memory is decoration.
        r_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                      ablate="read")
        result["ablation_read"] = r_acc
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
            # Stage-2-off ablation: same weights, stage 2 replaced
            # by a plain top-1 dot-product read over the same store.
            # The re-ranker must beat this by >= 5 pts at 128 pairs
            # or it is decoration.
            sweep_off = _eval_mqar_sweep(model, layers, batch, rerank_off=True)
            result["mqar_pair_sweep_stage2off"] = sweep_off
            result["accuracy_stage2off"] = sweep_off["8"]
            result["recall_at_8_8_pairs"] = _eval_recall_at_k(model, layers, batch, 8)
            result["recall_at_8_64_pairs"] = _eval_recall_at_k(model, layers, batch, 64)
            result["recall_at_8_128_pairs"] = _eval_recall_at_k(model, layers, batch, 128)
            result["hit_rate_8_pairs"] = _eval_hit_rate(model, layers, batch, 8)
            result["hit_rate_64_pairs"] = _eval_hit_rate(model, layers, batch, 64)
            result["hit_rate_128_pairs"] = _eval_hit_rate(model, layers, batch, 128)
            result["margin_8_pairs"] = _eval_margin(model, layers, batch, 8)
            result["margin_64_pairs"] = _eval_margin(model, layers, batch, 64)
            result["margin_128_pairs"] = _eval_margin(model, layers, batch, 128)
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
        sweep8 = result["mqar_pair_sweep"]["8"] * 100
        result["falsifier_guard_8"] = (
            "PASS-GUARD-90" if sweep8 >= 90.0 else
            "KILL-GUARD-MISSES-90")
        sweep64 = result["mqar_pair_sweep"]["64"] * 100
        result["falsifier_pair_sweep"] = (
            "PASS-HOLDS-40-AT-64" if sweep64 >= 40.0 else
            "KILL-COLLAPSES-AT-64")
        sweep128 = result["mqar_pair_sweep"]["128"] * 100
        result["falsifier_pair_sweep_128"] = (
            "PASS-HOLDS-40-AT-128" if sweep128 >= 40.0 else
            "KILL-COLLAPSES-AT-128")
        # Re-ranker mechanism test: 62a's 128-pair sweep must beat
        # 53a's 40.38% by >= 5 pts, or the ranking-ceiling hypothesis
        # is dead even if the guard holds.
        result["falsifier_reranker_gain"] = (
            "PASS-BEATS-53A-BY-5" if sweep128 - 40.38 >= 5.0 else
            "KILL-RERANKER-BUYS-NOTHING")
        # Stage-2-off ablation: the re-ranker must beat its own
        # top-1 dot-product read by >= 5 pts at 128 pairs.
        off128 = result["mqar_pair_sweep_stage2off"]["128"] * 100
        result["falsifier_stage2_off"] = (
            "PASS-RERANKER-USED" if sweep128 - off128 >= 5.0 else
            "KILL-RERANKER-DECORATION")
        # Recall@8 gate: if the true key is not in the top 8, no
        # second stage can recover it — a stage-1 failure, not a
        # re-ranker failure.
        result["falsifier_recall8_gate"] = (
            "PASS-RECALL8-AT-128" if result["recall_at_8_128_pairs"] >= 0.90 else
            "KILL-STAGE1-BOTTLENECK")
        result["falsifier_margin_128"] = (
            "POSITIVE" if result["margin_128_pairs"] > 0 else
            "NEGATIVE-KEYS-NOT-SEPARATED")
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
        # (6.25%), support at k. The re-ranker must not hurt before
        # it can help — that comparison lives in the MQAR smoke
        # (recall@8 gate) and the headline stage-2-off ablation.
        support_ok = (abs(result["read_support"] - result["expected_support"])
                      <= 0.5)
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.0625
              and support_ok)
        result["smoke_pass"] = bool(ok)
        result["smoke_support_ok"] = bool(support_ok)
    if task == "mqar" and steps == 200:
        # MQAR smoke criteria from the candidate 62 spec: finite
        # loss, above chance (1.6%), recall@8 at 128 pairs >= 90%
        # (the gate — if the true key is not in the top 8, no
        # second stage can recover it), 8-pair hit rate >= 90%,
        # and the 128-pair margin above -0.5.
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and result["recall_at_8_128_pairs"] >= 0.90
              and result["hit_rate_8_pairs"] >= 0.90
              and result["margin_128_pairs"] > -0.5)
        result["smoke_pass"] = bool(ok)
        result["smoke_recall8_128_ge_90"] = bool(result["recall_at_8_128_pairs"] >= 0.90)
        result["smoke_hit_8_ge_90"] = bool(result["hit_rate_8_pairs"] >= 0.90)
        result["smoke_margin_128_above_neg05"] = bool(result["margin_128_pairs"] > -0.5)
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
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    path = RESULTS / f"torch-rerank62-{task}{suffix}.json"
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
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--train-pairs", type=int, default=128)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, top_k=args.top_k,
        beta_fixed=args.beta, alpha_init=args.alpha_init, lam=args.lam,
        train_pairs=args.train_pairs,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        seed=args.seed)
