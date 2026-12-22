"""Train + evaluate candidate 63 (Sequential Columns with Freezing,
matrix 19).

59's three columns unchanged (comp59.Comp59Model), trained IN
SEQUENCE with hard freezing — the schedule is the whole candidate:

  Stage 1 — stack alone, rcopy only, 2000 steps. Freeze the stack
      column once it clears its bar (rcopy >= 90% AND pop >= 10%
      AND mean depth >= 2.0). Snapshot the embedding.
  Stage 2 — recall alone, MQAR only tp64, 2000 steps. Embedding
      keeps training; frozen stack re-checked; drift reported.
  Stage 3 — parity alone, 1000 steps, train len <= 16. Freeze the
      parity column once it clears 100% at 16/32/64. Re-check
      rcopy + MQAR.
  Stage 4 — assembled model, no further training: joint falsifier
      + sweep + double-dissociation ablations + drift diagnostic.

One stage per invocation; checkpoints (local only, NOT synced to
the repo) live in ../../checkpoints/comp63-stage{N}.pt so a
restart resumes at the next missing stage instead of re-running
a finished one. AdamW lr 2e-3, seed 0 throughout, batch 64.

Usage:
  python3 train_comp63.py --stage 1 --steps 200    (stage-1 smoke)
  python3 train_comp63.py --stage 1 --steps 2000   (stage-1 headline)
  python3 train_comp63.py --stage 2 --steps 2000   (loads stage-1 ckpt)
  python3 train_comp63.py --stage 3 --steps 1000   (loads stage-2 ckpt)
  python3 train_comp63.py --stage 4                (eval only)

Writes ../../results/torch-comp63-stage1-rcopy[-sN].json,
torch-comp63-stage2-mqar[-sN].json,
torch-comp63-stage3-parity[-sN][-seedN].json,
torch-comp63-joint.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp59 import Comp59Model
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce
from train_comp59 import _eval_task, _train_batch

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

# Parameter routing: name prefix -> owning task (same as 59).
TASK_PREFIXES = {
    "mqar": ("recall_layers.", "ln_recall.", "mqar_head."),
    "rcopy": ("stack_layers.", "ln_stack.", "rcopy_head."),
    "parity": ("counter.", "parity_head."),
}
SHARED_PREFIXES = ("emb.",)


def _owner(name):
    for task, prefixes in TASK_PREFIXES.items():
        if name.startswith(prefixes):
            return task
    return None


def _is_shared(name):
    return name.startswith(SHARED_PREFIXES)


def _set_trainable(model, stage_task):
    """Only the shared embedding + the stage's column train. Every
    other column is frozen (requires_grad=False)."""
    for n, p in model.named_parameters():
        if _is_shared(n) or _owner(n) == stage_task:
            p.requires_grad = True
        else:
            p.requires_grad = False


def _freeze_column(model, task):
    for n, p in model.named_parameters():
        if _owner(n) == task:
            p.requires_grad = False


def _frozen_grad_max(model):
    """Max |grad| over frozen params after a backward pass. Must be
    0.0 (frozen params get no grad at all)."""
    mx = 0.0
    for n, p in model.named_parameters():
        if not p.requires_grad and p.grad is not None:
            mx = max(mx, float(p.grad.abs().max()))
    return mx


def _emb_drift(snapshot, model):
    """Mean per-row cosine between the snapshot embedding matrix and
    the current one. 1.0 = no drift."""
    if snapshot is None:
        return None
    a = snapshot
    b = model.emb.weight.detach()
    an = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    bn = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return float((an * bn).sum(dim=-1).mean())


def _stack_diag(model, batch=64):
    """Stack diagnostics on held-out rcopy batches (eval, tau 0.1)."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    depths, act_ents, push, pop = [], [], [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            model.eval()
            _ = model(x, "rcopy")
            depths.append(model.stack_mixers()[0].last_mean_depth)
            act_ents.append(model.stack_mixers()[0].last_action_entropy)
            push.append(model.stack_mixers()[0].last_push_rate)
            pop.append(model.stack_mixers()[0].last_pop_rate)
    return {
        "mean_stack_depth": float(sum(depths) / len(depths)),
        "stack_action_entropy": float(sum(act_ents) / len(act_ents)),
        "stack_push_rate": float(sum(push) / len(push)),
        "stack_pop_rate": float(sum(pop) / len(pop)),
    }


def _counter_diag(model):
    with torch.no_grad():
        x, y, mask = batch_parity(8, length=32, seed=99999)
        model.eval()
        _ = model(x, "parity")
        return {
            "flip_rates_len32": [round(v, 3) for v in model.counter.last_flip_rates],
            "carry_survival_len32": round(model.counter.last_carry_survival, 4),
            "gate_on_ones": round(model.counter.last_gate_on_ones, 3),
            "gate_on_zeros": round(model.counter.last_gate_on_zeros, 3),
        }


def _save_ckpt(model, stage, emb_snapshot, seed):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"comp63-stage{stage}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "emb_snapshot_after_stage1": emb_snapshot,
        "stage": stage,
        "seed": seed,
    }, path)
    return path


def _load_ckpt(stage):
    path = CKPT / f"comp63-stage{stage}.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def _fresh_model(seed):
    torch.manual_seed(seed)
    return Comp59Model(d=64, k=6, key_dim=16, val_dim=16,
                       max_depth=32, push_dim=16)


def _train_stage(model, task, steps, batch, lr, seed, train_len=16):
    """Train one task with only its column + the embedding live.
    Returns (losses, frozen_grad_max)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    stack_layers = model.stack_mixers()
    counter = model.counter
    losses = []
    frozen_max = 0.0
    t0 = time.time()
    for step in range(steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for l in stack_layers:
            l.set_tau(tau if task == "rcopy" else 0.1)
        counter.set_tau(1.0)
        x, y, mask = _train_batch(task, batch, step, train_len)
        logits = model(x, task)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        frozen_max = max(frozen_max, _frozen_grad_max(model))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss_{task} {loss.item():.3f}", flush=True)
    return losses, frozen_max, time.time() - t0


def _eval_mqar_sweep(model, batch=64):
    sweep = {}
    for n in (4, 8, 16, 32, 64, 128):
        acc, _ = _eval_task(model, "mqar", batch, n_pairs=n, n_queries=n)
        sweep[str(n)] = acc
    return sweep


def _joint_eval(model, batch=64, train_len=16, eval_lens=(16, 32, 64)):
    """Full 59-style joint eval on the assembled (frozen) model:
    three tasks, MQAR sweep, double-dissociation ablations,
    embedding cosines, device diagnostics."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    result = {}
    parity_acc = {}
    for L in sorted(set([train_len]) | set(eval_lens)):
        acc, _ = _eval_task(model, "parity", batch, length=L)
        parity_acc[str(L)] = acc
    result["parity_by_len"] = parity_acc
    heldout = {"parity": parity_acc[str(train_len)]}
    for t in ("rcopy", "mqar"):
        acc, ev_loss = _eval_task(model, t, batch)
        heldout[t] = acc
        result[f"heldout_accuracy_{t}"] = acc
        result[f"eval_loss_{t}"] = ev_loss
    result["heldout_accuracy"] = heldout
    result["mqar_pair_sweep"] = _eval_mqar_sweep(model, batch)
    # Double-dissociation ablations (same weights, eval-time).
    for l in model.recall_mixers():
        l.set_ablate(read=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_read_mqar"] = a_m
    result["ablate_read_rcopy"] = a_r
    result["ablate_read_parity_len32"] = a_p
    for l in model.recall_mixers():
        l.set_ablate(read=False)
    for l in model.stack_mixers():
        l.set_ablate(stack=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_stack_mqar"] = a_m
    result["ablate_stack_rcopy"] = a_r
    result["ablate_stack_parity_len32"] = a_p
    for l in model.stack_mixers():
        l.set_ablate(stack=False)
    model.counter.set_ablate(register=True)
    a_m, _ = _eval_task(model, "mqar", batch)
    a_r, _ = _eval_task(model, "rcopy", batch)
    a_p, _ = _eval_task(model, "parity", batch, length=32)
    result["ablate_register_mqar"] = a_m
    result["ablate_register_rcopy"] = a_r
    result["ablate_register_parity_len32"] = a_p
    model.counter.set_ablate(register=False)
    result.update(_stack_diag(model, batch))
    result.update(_counter_diag(model))
    with torch.no_grad():
        ents, spreads = [], []
        for i in range(10):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=8, n_queries=8)
            model.eval()
            _ = model(x, "mqar")
            ents.append(sum(l.last_read_entropy
                            for l in model.recall_mixers()) / 2)
            spreads.append(sum(l.last_key_spread
                               for l in model.recall_mixers()) / 2)
    result["recall_read_entropy"] = float(sum(ents) / len(ents))
    result["recall_key_spread"] = float(sum(spreads) / len(spreads))
    # Falsifier verdicts (59 spec).
    p32 = parity_acc["32"] * 100
    mqar_pct = heldout["mqar"] * 100
    rcopy_pct = heldout["rcopy"] * 100
    sweep64 = result["mqar_pair_sweep"]["64"] * 100
    result["falsifier_family_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and mqar_pct > 46.7 and p32 > 80.0)
        else "KILL")
    result["falsifier_sweep_64"] = (
        "PASS-HOLDS-40-AT-64" if sweep64 >= 40.0 else "KILL-COLLAPSES-AT-64")
    result["falsifier_parity_full"] = (
        "PASS-100-AT-16-32-64" if (parity_acc["16"] >= 0.999
                                   and parity_acc["32"] >= 0.999
                                   and parity_acc["64"] >= 0.999)
        else "BELOW-40-NUMBERS")

    def _clean(own_before, own_after, others_before, others_after):
        own_moves = (own_before - own_after) * 100 >= 5.0
        others_hold = all(abs(b - a) * 100 <= 5.0
                          for b, a in zip(others_before, others_after))
        return bool(own_moves and others_hold)
    result["dissociation_read"] = _clean(
        heldout["mqar"], result["ablate_read_mqar"],
        [heldout["rcopy"], parity_acc["32"]],
        [result["ablate_read_rcopy"], result["ablate_read_parity_len32"]])
    result["dissociation_stack"] = _clean(
        heldout["rcopy"], result["ablate_stack_rcopy"],
        [heldout["mqar"], parity_acc["32"]],
        [result["ablate_stack_mqar"], result["ablate_stack_parity_len32"]])
    result["dissociation_register"] = _clean(
        parity_acc["32"], result["ablate_register_parity_len32"],
        [heldout["mqar"], heldout["rcopy"]],
        [result["ablate_register_mqar"], result["ablate_register_rcopy"]])
    return result


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_stage1(steps, batch, lr, seed):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    losses, frozen_max, secs = _train_stage(model, "rcopy", steps, batch,
                                            lr, seed)
    emb_snapshot = model.emb.weight.detach().clone()
    result = {
        "model": "comp63", "candidate": 63, "stage": 1, "stage_task": "rcopy",
        "steps": steps, "batch": batch, "seed": seed, "d": 64, "k_bits": 6,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "final_train_loss_rcopy": float(sum(losses[-50:]) / len(losses[-50:])),
        "frozen_grad_max_abs": frozen_max,
    }
    acc, ev_loss = _eval_task(model, "rcopy", batch)
    result["heldout_accuracy_rcopy"] = acc
    result["eval_loss_rcopy"] = ev_loss
    result.update(_stack_diag(model, batch))
    rcopy_pct = acc * 100
    result["stage1_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and result["stack_pop_rate"] * 100 >= 10.0
                   and result["mean_stack_depth"] >= 2.0) else "FAIL")
    if steps == 200:
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.02 and result["mean_stack_depth"] > 0
              and result["stack_pop_rate"] >= 0.01)
        result["smoke_pass"] = bool(ok)
        result["smoke_pop_ge_1pct"] = bool(result["stack_pop_rate"] >= 0.01)
    if steps == 2000:
        _freeze_column(model, "rcopy")
        _save_ckpt(model, 1, emb_snapshot, seed)
        result["checkpoint"] = "checkpoints/comp63-stage1.pt (local only)"
    suffix = "" if steps == 2000 else f"-s{steps}"
    return _write(RESULTS / f"torch-comp63-stage1-rcopy{suffix}.json", result)


def run_stage2(steps, batch, lr, seed):
    ck = _load_ckpt(1)
    model = _fresh_model(seed)
    model.load_state_dict(ck["state_dict"])
    snapshot = ck["emb_snapshot_after_stage1"]
    _set_trainable(model, "mqar")
    losses, frozen_max, secs = _train_stage(model, "mqar", steps, batch,
                                            lr, seed)
    result = {
        "model": "comp63", "candidate": 63, "stage": 2, "stage_task": "mqar",
        "steps": steps, "batch": batch, "seed": seed, "d": 64,
        "train_pairs": 64,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "final_train_loss_mqar": float(sum(losses[-50:]) / len(losses[-50:])),
        "frozen_grad_max_abs": frozen_max,
        "embedding_drift_cosine_after_stage2": _emb_drift(snapshot, model),
    }
    acc, ev_loss = _eval_task(model, "mqar", batch)
    result["heldout_accuracy_mqar"] = acc
    result["eval_loss_mqar"] = ev_loss
    result["mqar_pair_sweep"] = _eval_mqar_sweep(model, batch)
    r_acc, _ = _eval_task(model, "rcopy", batch)
    result["recheck_rcopy_after_stage2"] = r_acc
    result.update(_stack_diag(model, batch))
    mqar_pct = acc * 100
    sweep64 = result["mqar_pair_sweep"]["64"] * 100
    result["stage2_bar"] = (
        "PASS" if (mqar_pct >= 90.0 and sweep64 >= 61.5) else "FAIL")
    if steps == 200:
        ok = (math.isfinite(result["final_train_loss_mqar"])
              and acc > 0.016)
        result["smoke_pass"] = bool(ok)
    if steps == 2000:
        _freeze_column(model, "mqar")
        _save_ckpt(model, 2, snapshot, seed)
        result["checkpoint"] = "checkpoints/comp63-stage2.pt (local only)"
    suffix = "" if steps == 2000 else f"-s{steps}"
    return _write(RESULTS / f"torch-comp63-stage2-mqar{suffix}.json", result)


def run_stage3(steps, batch, lr, seed, train_len=16):
    ck = _load_ckpt(2)
    model = _fresh_model(seed)
    model.load_state_dict(ck["state_dict"])
    snapshot = ck["emb_snapshot_after_stage1"]
    _set_trainable(model, "parity")
    losses, frozen_max, secs = _train_stage(model, "parity", steps, batch,
                                            lr, seed, train_len=train_len)
    result = {
        "model": "comp63", "candidate": 63, "stage": 3, "stage_task": "parity",
        "steps": steps, "batch": batch, "seed": seed, "d": 64, "k_bits": 6,
        "train_len": train_len,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "final_train_loss_parity": float(sum(losses[-50:]) / len(losses[-50:])),
        "frozen_grad_max_abs": frozen_max,
        "embedding_drift_cosine_after_stage3": _emb_drift(snapshot, model),
    }
    parity_acc = {}
    for L in (16, 32, 64):
        acc, _ = _eval_task(model, "parity", batch, length=L)
        parity_acc[str(L)] = acc
    result["parity_by_len"] = parity_acc
    result["heldout_accuracy_parity"] = parity_acc[str(train_len)]
    r_acc, _ = _eval_task(model, "rcopy", batch)
    m_acc, _ = _eval_task(model, "mqar", batch)
    result["recheck_rcopy_after_stage3"] = r_acc
    result["recheck_mqar_after_stage3"] = m_acc
    result["recheck_mqar_sweep64_after_stage3"] = _eval_task(
        model, "mqar", batch, n_pairs=64, n_queries=64)[0]
    result.update(_counter_diag(model))
    result["stage3_bar"] = (
        "PASS" if (parity_acc["16"] >= 0.999 and parity_acc["32"] >= 0.999
                   and parity_acc["64"] >= 0.999) else "FAIL")
    if steps == 200:
        ok = (math.isfinite(result["final_train_loss_parity"])
              and parity_acc["16"] > 0.50)
        result["smoke_pass"] = bool(ok)
    if steps == 1000 and seed == 0:
        _freeze_column(model, "parity")
        _save_ckpt(model, 3, snapshot, seed)
        result["checkpoint"] = "checkpoints/comp63-stage3.pt (local only)"
    suffix = ""
    if steps != 1000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    return _write(RESULTS / f"torch-comp63-stage3-parity{suffix}.json", result)


def run_stage4(batch, seed):
    ck = _load_ckpt(3)
    model = _fresh_model(seed)
    model.load_state_dict(ck["state_dict"])
    snapshot = ck["emb_snapshot_after_stage1"]
    for p in model.parameters():
        p.requires_grad = False
    result = {
        "model": "comp63", "candidate": 63, "stage": 4,
        "stage_task": "joint-assembled-frozen",
        "steps": "2000/2000/1000 per column", "batch": batch, "seed": seed,
        "d": 64, "k_bits": 6, "train_pairs": 64, "train_len": 16,
        "params": model.n_params(),
        "embedding_drift_cosine_final": _emb_drift(snapshot, model),
        "control_59_joint_rcopy_pct": 19.7,
    }
    result.update(_joint_eval(model, batch))
    rcopy_pct = result["heldout_accuracy"]["rcopy"] * 100
    result["freezing_gain_vs_59_control_rcopy_pts"] = round(rcopy_pct - 19.7, 2)
    suffix = ""
    return _write(RESULTS / f"torch-comp63-joint{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.stage == 1:
        run_stage1(args.steps or 2000, args.batch, args.lr, args.seed)
    elif args.stage == 2:
        run_stage2(args.steps or 2000, args.batch, args.lr, args.seed)
    elif args.stage == 3:
        run_stage3(args.steps or 1000, args.batch, args.lr, args.seed)
    elif args.stage == 4:
        run_stage4(args.batch, args.seed)
    else:
        raise ValueError("stage must be 1-4")
