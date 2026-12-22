"""Train + evaluate candidate 39 (Content-Addressed Stack Memory).

Usage:
  python3 train_casm.py --task copy --steps 200           (smoke test)
  python3 train_casm.py --task mqar --steps 2000          (headline)
  python3 train_casm.py --task rcopy --steps 1500         (must preserve)
  python3 train_casm.py --task copy --steps 1500
  python3 train_casm.py --task parity --steps 1000
  python3 train_casm.py --task switch --steps 2000
  python3 train_casm.py --task charlm --steps 1500

Same LR / optimizer / steps as the flat transformer runs in train.py
and the candidate 36 runs in train_scm.py, so the comparison is
clean. Two CAS layers in Block form (+ MLP). Tau (action
temperature) anneals 1.0 -> 0.1 over training; eval uses tau=0.1.

The ONLY change vs candidate 36 is the read: each pushed item
carries a key, and the read is a softmax(q . k) weighted sum over
the items in the stack instead of the top item. Counters are
dropped. Variant 1 (soft read) only — variant 2 (pop-matching)
is a later step, only if variant 1 works.

Writes ai-architectures/results/torch-casm-<task>[-sN][-seedN].json
with the same core fields as train_scm.py plus CAS diagnostics
(key spread / read entropy / pop rate / pair sweep / ablations)
and the falsifier verdicts from candidate 39's spec.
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
from casm import CASLayer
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


def build_casm(vocab, d=64, max_depth=32, key_dim=16, push_dim=16):
    layers = [Block(d, CASLayer(d, max_depth=max_depth, key_dim=key_dim,
                                push_dim=push_dim)),
              Block(d, CASLayer(d, max_depth=max_depth, key_dim=key_dim,
                                push_dim=push_dim))]
    return SequenceModel(vocab, d, layers, "casm")


def casm_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_eval(layers, ablate=None):
    for l in layers:
        l.set_tau(0.1)
        if ablate == "content":
            l.set_ablate(content=True)
        elif ablate == "stack":
            l.set_ablate(stack=True)
        else:
            l.set_ablate()


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation ('content' = top-only read, 'stack' = zero
    read) on the same weights. No counters in this candidate, so
    parity is expected at chance — reported, never a kill."""
    _set_eval(layers, ablate)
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
                  ablate=None, **kw):
    _set_eval(layers, ablate)
    model.eval()
    accs, eval_losses, spreads, read_ents = [], [], [], []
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
            read_ents.append(sum(l.last_read_entropy for l in layers) / len(layers))
    _set_eval(layers)
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)),
            float(sum(spreads) / len(spreads)),
            float(sum(read_ents) / len(read_ents)))


def _eval_mqar_sweep(model, layers, batch, n_batches=10):
    """MQAR accuracy at 4/8/16/32/64 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64):
        acc, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                     n_batches=n_batches,
                                     n_pairs=P, n_queries=P)
        sweep[str(P)] = acc
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        max_depth=32, key_dim=16, push_dim=16, train_len=16,
        eval_lens=(16, 32, 64)):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_casm(vocab, d=d, max_depth=max_depth, key_dim=key_dim,
                       push_dim=push_dim)
    layers = casm_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    ent_traj, push_traj, pop_traj, depth_traj = [], [], [], []
    spread_traj, read_ent_traj = [], []
    for step in range(steps):
        # Tau anneal 1.0 -> 0.1 (cosine): soft actions early, sharp late.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in layers:
            l.set_tau(tau)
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
            ent_traj.append(sum(l.last_action_entropy for l in layers) / len(layers))
            push_traj.append(sum(l.last_push_rate for l in layers) / len(layers))
            pop_traj.append(sum(l.last_pop_rate for l in layers) / len(layers))
            depth_traj.append(sum(l.last_mean_depth for l in layers) / len(layers))
            spread_traj.append(sum(l.last_key_spread for l in layers) / len(layers))
            read_ent_traj.append(sum(l.last_read_entropy for l in layers) / len(layers))
    result = {
        "model": "casm",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "max_depth": max_depth,
        "key_dim": key_dim,
        "push_dim": push_dim,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "action_entropy": float(sum(ent_traj) / len(ent_traj)) if ent_traj else 0.0,
        "early_action_entropy": float(ent_traj[0]) if ent_traj else 0.0,
        "late_action_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "action_entropy_traj": [round(v, 3) for v in ent_traj],
        "mean_push_rate": float(sum(push_traj) / len(push_traj)) if push_traj else 0.0,
        "late_push_rate": float(push_traj[-1]) if push_traj else 0.0,
        "mean_pop_rate": float(sum(pop_traj) / len(pop_traj)) if pop_traj else 0.0,
        "late_pop_rate": float(pop_traj[-1]) if pop_traj else 0.0,
        "mean_stack_depth": float(sum(depth_traj) / len(depth_traj)) if depth_traj else 0.0,
        "late_stack_depth": float(depth_traj[-1]) if depth_traj else 0.0,
        "key_spread_traj": [round(v, 3) for v in spread_traj],
        "mean_key_spread": float(sum(spread_traj) / len(spread_traj)) if spread_traj else 0.0,
        "late_key_spread": float(spread_traj[-1]) if spread_traj else 0.0,
        "mean_read_entropy": float(sum(read_ent_traj) / len(read_ent_traj)) if read_ent_traj else 0.0,
        "late_read_entropy": float(read_ent_traj[-1]) if read_ent_traj else 0.0,
    }
    if task == "parity":
        # Headline is length generalisation at 16/32/64 (expected
        # chance — no counter in this candidate; informational only).
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, layers, batch, L)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        abl_content, abl_stack = {}, {}
        for L in eval_lens:
            abl_content[str(L)] = _eval_parity(model, layers, batch, L, ablate="content")
            abl_stack[str(L)] = _eval_parity(model, layers, batch, L, ablate="stack")
        result["ablation_toponly"] = abl_content
        result["ablation_stack"] = abl_stack
        result["key_spread"] = result["late_key_spread"]
    else:
        acc, ev_loss, spread, read_ent = _eval_generic(model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        result["key_spread"] = spread
        result["read_entropy"] = read_ent
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
        # Eval-time ablations on the same trained weights.
        c_acc, _, _, _ = _eval_generic(model, layers, task, batch, lm, ablate="content")
        s_acc, _, _, _ = _eval_generic(model, layers, task, batch, lm, ablate="stack")
        result["ablation_toponly"] = c_acc
        result["ablation_stack"] = s_acc
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
    # Falsifier verdicts from the candidate 39 spec.
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    if diverged:
        result["falsifier_stability"] = "KILL-DIVERGED"
    else:
        result["falsifier_stability"] = "OK"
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
        # Content-addressing ablation: if top-only read keeps MQAR
        # solved, the addressing was not doing the retrieving.
        abl = result["ablation_toponly"] * 100
        result["falsifier_content_ablation"] = (
            "KILL-ADDRESSING-NOT-USED" if abl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-ADDRESSING-USED")
        # Stack ablation: if zeroing the read keeps MQAR solved,
        # the stack was decoration.
        sabl = result["ablation_stack"] * 100
        result["falsifier_stack_ablation"] = (
            "KILL-DECORATION" if sabl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-STACK-USED")
    if task == "rcopy":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_rcopy"] = (
            "PRESERVED" if acc_pct >= 90.0 else
            "TRADEOFF" if acc_pct >= base["transformer"] else "KILL-BROKE-LIFO")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    path = RESULTS / f"torch-casm-{task}{suffix}.json"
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
    ap.add_argument("--max-depth", type=int, default=32)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--push-dim", type=int, default=16)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        max_depth=args.max_depth, key_dim=args.key_dim, push_dim=args.push_dim,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        seed=args.seed)
