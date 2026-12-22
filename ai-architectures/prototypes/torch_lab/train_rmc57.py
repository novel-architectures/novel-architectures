"""Train + evaluate candidate 57 (Per-Slot Read RMC, matrix 18).

Ported from train_rmc_div.py (candidate 51). Adds --read {mean,
perslot} (default perslot), the read-entropy diagnostic, and the
read-zero ablation. Result files torch-rmc_psr-*.json.
Original candidate-51 header follows:
Train + evaluate candidate 51 (Slot-Diversity RMC).

Candidate 46's exact model + trainer, plus the diversity penalty:
loss = masked_ce + div_lambda * mean-step pairwise cos^2 between
slots (read off model.rmc.last_div_loss after the forward pass, so
the penalty's gradient flows through M into the write path).
div_lambda = 0.0 reproduces 46 exactly (penalty not computed).

Usage:
  python3 train_rmc_div.py --task mqar --steps 200 --div-lambda 1.0  (smoke)
  python3 train_rmc_div.py --task mqar --steps 2000 --div-lambda 1.0 (headline)
  python3 train_rmc_div.py --task multihop --steps 2000 --div-lambda 1.0
  python3 train_rmc_div.py --task mqar --steps 2000 --div-lambda 0.0  (control)

Same LR / optimizer / steps as 46, so the comparison is clean.
Writes ai-architectures/results/torch-rmc_div-<task>[-sN][-lamX].json
with the same core fields as train_rmc.py plus div diagnostics
(div_lambda / div_loss / slot_norm) and 51's falsifier verdicts.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from rmc57 import RMCModel
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000, "multihop": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "multihop": {"transformer": 9.4, "trm_attn": 10.9, "armt": 45.6},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance; no counter here
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_rmc(vocab, d=64, n_slots=8, n_heads=2, div_lambda=0.0,
              read="perslot"):
    return RMCModel(vocab, d=d, n_slots=n_slots, n_heads=n_heads,
                    div_lambda=div_lambda, read=read)


def _set_eval(model, ablate=None):
    model.set_ablate(no_interaction=(ablate == "no_interaction"),
                     read=(ablate == "read"))


def _eval_parity(model, batch, length, n_batches=10, ablate=None):
    """Held-out parity accuracy at one length, optionally with the
    no-interaction ablation on the same weights."""
    _set_eval(model, ablate)
    model.eval()
    accs, ents, coss, gis, gfs, norms, rents = [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
            ents.append(model.rmc.last_slot_attn_entropy)
            coss.append(model.rmc.last_slot_cosine)
            gis.append(model.rmc.last_input_gate)
            gfs.append(model.rmc.last_forget_gate)
            norms.append(model.rmc.last_slot_norm)
            rents.append(model.rmc.last_read_entropy_bits)
    _set_eval(model)
    n = len(accs)
    return {
        "acc": float(sum(accs) / n),
        "slot_attn_entropy": float(sum(ents) / n),
        "slot_cosine": float(sum(coss) / n),
        "input_gate": float(sum(gis) / n),
        "forget_gate": float(sum(gfs) / n),
        "slot_norm": float(sum(norms) / n),
        "read_entropy_bits": float(sum(rents) / n),
    }


def _eval_generic(model, task, batch, lm, n_batches=10, ablate=None,
                  shuffle=False, **kw):
    _set_eval(model, ablate)
    model.eval()
    accs, eval_losses, ents, coss, gis, gfs, norms, rents = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            elif task == "multihop":
                x, y, mask = get_batch(task, batch, seed=90000 + i,
                                       shuffle=shuffle)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            ents.append(model.rmc.last_slot_attn_entropy)
            coss.append(model.rmc.last_slot_cosine)
            gis.append(model.rmc.last_input_gate)
            gfs.append(model.rmc.last_forget_gate)
            norms.append(model.rmc.last_slot_norm)
            rents.append(model.rmc.last_read_entropy_bits)
    _set_eval(model)
    n = len(accs)
    return {
        "acc": float(sum(accs) / n),
        "eval_loss": float(sum(eval_losses) / n),
        "slot_attn_entropy": float(sum(ents) / n),
        "slot_cosine": float(sum(coss) / n),
        "input_gate": float(sum(gis) / n),
        "forget_gate": float(sum(gfs) / n),
        "slot_norm": float(sum(norms) / n),
        "read_entropy_bits": float(sum(rents) / n),
    }


def _eval_mqar_sweep(model, batch, n_batches=10):
    """MQAR accuracy at 4/8/16/32/64 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64):
        r = _eval_generic(model, "mqar", batch, None,
                          n_batches=n_batches, n_pairs=P, n_queries=P)
        sweep[str(P)] = r["acc"]
    return sweep


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3, n_slots=8,
        n_heads=2, train_len=16, eval_lens=(16, 32, 64), div_lambda=0.0,
        read="perslot"):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_rmc(vocab, d=d, n_slots=n_slots, n_heads=n_heads,
                      div_lambda=div_lambda, read=read)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    ent_traj, cos_traj, gi_traj, gf_traj = [], [], [], []
    div_traj, norm_traj = [], []
    for step in range(steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if div_lambda > 0:
            # Penalty read off the layer after the forward pass, so
            # its gradient flows through M into the write path.
            loss = loss + div_lambda * model.rmc.last_div_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 50 == 0:
            ent_traj.append(model.rmc.last_slot_attn_entropy)
            cos_traj.append(model.rmc.last_slot_cosine)
            gi_traj.append(model.rmc.last_input_gate)
            gf_traj.append(model.rmc.last_forget_gate)
            div_val = model.rmc.last_div_loss
            div_traj.append(float(div_val.detach().item())
                            if torch.is_tensor(div_val) else 0.0)
            norm_traj.append(model.rmc.last_slot_norm)
    result = {
        "model": "rmc_psr",
        "read": read,
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "n_slots": n_slots,
        "n_heads": n_heads,
        "div_lambda": div_lambda,
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "slot_attn_entropy_traj": [round(v, 3) for v in ent_traj],
        "slot_cosine_traj": [round(v, 3) for v in cos_traj],
        "input_gate_traj": [round(v, 3) for v in gi_traj],
        "forget_gate_traj": [round(v, 3) for v in gf_traj],
        "div_loss_traj": [round(v, 4) for v in div_traj],
        "slot_norm_traj": [round(v, 3) for v in norm_traj],
    }
    if task == "parity":
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, batch, L)["acc"]
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        ev = _eval_parity(model, batch, train_len)
        result["slot_attn_entropy"] = ev["slot_attn_entropy"]
        result["slot_cosine"] = ev["slot_cosine"]
        result["input_gate"] = ev["input_gate"]
        result["forget_gate"] = ev["forget_gate"]
        result["slot_norm"] = ev["slot_norm"]
        result["read_entropy_bits"] = ev["read_entropy_bits"]
        result["div_loss"] = float(sum(div_traj) / len(div_traj)) if div_traj else 0.0
        abl = _eval_parity(model, batch, train_len, ablate="no_interaction")
        result["ablation_no_interaction"] = abl["acc"]
    else:
        ev = _eval_generic(model, task, batch, lm)
        result["heldout_accuracy"] = ev["acc"]
        result["eval_loss"] = ev["eval_loss"]
        result["slot_attn_entropy"] = ev["slot_attn_entropy"]
        result["slot_cosine"] = ev["slot_cosine"]
        result["input_gate"] = ev["input_gate"]
        result["forget_gate"] = ev["forget_gate"]
        result["slot_norm"] = ev["slot_norm"]
        result["read_entropy_bits"] = ev["read_entropy_bits"]
        # Candidate 57 read ablation (mandatory): zero the per-slot
        # read on the same weights. If the task stays solved, the
        # memory is decoration.
        r_abl = _eval_generic(model, task, batch, lm, ablate="read")
        result["ablation_read"] = r_abl["acc"]
        result["div_loss"] = float(sum(div_traj) / len(div_traj)) if div_traj else 0.0
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev["eval_loss"]))
        # No-interaction ablation (the spec's mandatory mechanism
        # test): slot-slot attention off on the same trained weights.
        # If the task stays solved, the interaction is decoration.
        abl = _eval_generic(model, task, batch, lm, ablate="no_interaction")
        result["ablation_no_interaction"] = abl["acc"]
        result["ablation_no_interaction_slot_cosine"] = abl["slot_cosine"]
        if task == "multihop":
            shuf = _eval_generic(model, task, batch, lm, shuffle=True)
            result["heldout_accuracy_shuffled"] = shuf["acc"]
            shuf_abl = _eval_generic(model, task, batch, lm, shuffle=True,
                                     ablate="no_interaction")
            result["ablation_no_interaction_shuffled"] = shuf_abl["acc"]
        if task == "mqar":
            sweep = _eval_mqar_sweep(model, batch)
            result["mqar_pair_sweep"] = sweep
    # Falsifier verdicts from the candidate 51 spec (46's kept where
    # they still apply).
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if result["slot_cosine"] > 0.9:
        result["falsifier_slot_cosine"] = "KILL-SLOTS-COLLAPSED"
    else:
        result["falsifier_slot_cosine"] = "OK"
    # 51's mechanism bar: mean pairwise slot cosine < 0.5 at eval.
    result["falsifier_diversity"] = (
        "PASS-DIVERSE" if result["slot_cosine"] < 0.5 else "NOT-DIVERSE")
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
        abl_pct = result["ablation_no_interaction"] * 100
        result["falsifier_interaction_ablation"] = (
            "OK-INTERACTION-USED" if abl_pct < acc_pct - 10.0 else
            "KILL-DECORATION")
        result["falsifier_gates"] = (
            "KILL-GATES-STARVED" if result["input_gate"] < 0.05 else "OK")
    if task == "multihop":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_multihop"] = (
            "PASS-CLEARS-40" if acc_pct > 40.0 else
            "ABOVE-TRANSFORMER" if acc_pct > base["transformer"] else "KILL")
        abl_pct = result["ablation_no_interaction"] * 100
        result["falsifier_interaction_ablation"] = (
            "OK-INTERACTION-USED" if abl_pct < acc_pct - 10.0 else
            "KILL-DECORATION")
        shuf_pct = result["heldout_accuracy_shuffled"] * 100
        result["falsifier_shuffle"] = (
            "OK-ORDER-MATTERS" if shuf_pct < acc_pct - 5.0 else
            "ORDER-BLIND-LIKE-23")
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
        # Smoke-test criteria from the 57 spec: finite loss, above
        # chance (1.6%), slot cosine below 51's smoke level (0.98)
        # for lam=1.0, read entropy below 3 bits (the read must
        # select, not spread), 8-pair MQAR not below 51's smoke
        # level (4.5%) as lambda rises. The cosine gate does not
        # apply at lam=0 (no penalty to hold slots apart).
        cos_ok = (result["slot_cosine"] < 0.98) if div_lambda > 0 else True
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and cos_ok
              and result["read_entropy_bits"] < 3.0)
        result["smoke_pass"] = bool(ok)
        result["smoke_acc_above_chance"] = bool(result["heldout_accuracy"] > 0.016)
        result["smoke_cosine_below_46"] = bool(cos_ok)
        result["smoke_read_entropy_below_3bits"] = bool(
            result["read_entropy_bits"] < 3.0)
        result["smoke_input_gate_ok"] = bool(result["input_gate"] > 0.05)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if n_slots != 8:
        suffix += f"-n{n_slots}"
    if n_heads != 2:
        suffix += f"-h{n_heads}"
    if div_lambda != 0.0:
        suffix += f"-lam{div_lambda}"
    else:
        suffix += "-lam0.0"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    r_suffix = "-meanread" if read == "mean" else ""
    path = RESULTS / f"torch-rmc_psr-{task}{r_suffix}{suffix}.json"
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
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--div-lambda", type=float, default=0.0)
    ap.add_argument("--read", default="perslot", choices=["mean", "perslot"])
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        n_slots=args.n_slots, n_heads=args.n_heads,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        seed=args.seed, div_lambda=args.div_lambda, read=args.read)
