"""Train + evaluate candidate 78 (Anchor Shared TTT State, matrix 25).

trm_anchor: [Block(AnchorTTTLayer), AnchorTRMLayer] — the TTT layer
writes its fast-weight state W once per forward and both layers read
it through learned rank-8 read maps (see trm_anchor.py for the
builder's resolutions of the spec's dimensional looseness).

Training loop is train.py's run() verbatim (same batches, seeds,
optimizer, cosine schedule, checkpoint wiring) plus the Anchor
diagnostics in the result JSON: read-map distances from identity and
from each other, the TRM read gate, and the single-writer assert
(TTT write count > 0, TRM write count == 0).

Usage:
  python3 train_trm_anchor.py --task mqar --steps 200    (smoke)
  python3 train_trm_anchor.py --task mqar --steps 2000   (headline)
  python3 train_trm_anchor.py --task charlm --steps 1500 (headline)
  python3 train_trm_anchor.py --task copy --steps 1500
  python3 train_trm_anchor.py --task switch --steps 2000
Writes results/torch-trm_anchor-<task>[-sN][-seedN].json.
Checkpoints (local only) live in checkpoints/trm_anchor-<task>-step*.pt.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster

from tasks import get_batch
from train import DEFAULT_STEPS, _make_lm, masked_acc, masked_ce
from trm_anchor import build_trm_anchor
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"


def _read_map_diag(model):
    """Read-map diagnostic (spec, mandatory): ||R_l - I||_F and
    ||R_1 - R_2||_F, against the 0.1 * ||I||_F bar (||I||_F for
    32x32 is sqrt(32) = 5.657)."""
    ttt = model.layers[0].mixer
    trm = model.layers[1]
    R1 = ttt.read_map().detach()
    R2 = trm.read_map().detach()
    I = torch.eye(32)
    fI = float(I.norm())
    d1 = float((R1 - I).norm())
    d2 = float((R2 - I).norm())
    d12 = float((R1 - R2).norm())
    bar = 0.1 * fI
    return {
        "read_map_identity_fro": round(fI, 4),
        "read_map_dist_from_identity_l1": round(d1, 4),
        "read_map_dist_from_identity_l2": round(d2, 4),
        "read_map_dist_between_l1_l2": round(d12, 4),
        "read_map_bar": round(bar, 4),
        "read_map_l1_differs_from_identity": bool(d1 > bar),
        "read_map_l2_differs_from_identity": bool(d2 > bar),
        "read_maps_differ_from_each_other": bool(d12 > bar),
        "read_map_diagnostic_pass": bool(
            d1 > bar and d2 > bar and d12 > bar),
        "trm_read_gate": float(trm.read_gate.detach()),
    }


def _writer_diag(model):
    """Single-writer check (spec, mandatory): W is written ONLY by
    the TTT layer's chunk update. Counts are from the last eval
    forward (same forwards the accuracy came from)."""
    ttt = model.layers[0].mixer
    trm = model.layers[1]
    return {
        "ttt_write_count_per_forward": int(ttt.last_write_count),
        "trm_write_count_per_forward": int(trm.last_write_count),
        "single_writer_ok": bool(ttt.last_write_count > 0
                                 and trm.last_write_count == 0),
    }


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        resume=False, ckpt_interval=500):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = _make_lm(task, "tiny")
    vocab = lm.vocab if lm else None
    from tasks import VOCAB
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_trm_anchor(vocab, d=d, chunk=16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    prefix = f"trm_anchor-{task}"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            # Defensive guard (matrix 25 bug): a checkpoint at/after
            # this run's step count would execute zero training steps
            # and crash the result line on the empty loss list.
            # latest(before_step=steps) should already exclude it;
            # refuse it here too so the trainer is safe on its own.
            import re as _re
            _m = _re.search(r"-step(\d+)\.pt$", ckpt_path.name)
            _ckpt_step = int(_m.group(1)) if _m else -1
            if _ckpt_step >= steps:
                print(f"refusing resume: checkpoint at step {_ckpt_step} "
                      f"is at/past this run's steps={steps}; starting "
                      f"fresh instead", flush=True)
                ckpt_path = None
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
    t0 = time.time()
    losses = []
    for step in range(start_step, steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(prefix, model, opt, step, ckpt_interval,
                                 extra={"rng": torch.get_rng_state(),
                                        "total_steps": steps})
        losses.append(loss.item())
    model.eval()
    accs, eval_losses = [], []
    with torch.no_grad():
        for i in range(10):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    result = {
        "model": "trm_anchor", "candidate": 78, "stage": "headline",
        "task": task, "steps": steps, "batch": batch, "seed": seed,
        "d": d, "chunk": 16, "resumed_from": resumed_from,
        "params": model.n_params(),
        "param_ceiling": "~102000 (trm_ttt 99,905 + maps ~1,024 + gate 1)",
        "params_within_ceiling": bool(model.n_params() <= 102000),
        "final_train_loss": checkpoint.mean_last(losses),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "seconds": round(time.time() - t0, 1),
        "trm_z_delta": model.layers[1].last_z_delta,
    }
    if task == "charlm":
        result["val_perplexity"] = float(math.exp(result["eval_loss"]))
    result.update(_read_map_diag(model))
    result.update(_writer_diag(model))
    # Headline bars (spec): MQAR >= 69.5% AND char-LM ppl <= 3.86 AND
    # params <= ~102k. Per-task verdicts are composed in the matrix
    # summary from the two result files; record the per-task leg here.
    if task == "mqar":
        result["headline_mqar_leg"] = bool(
            result["heldout_accuracy"] >= 0.695
            and result["params_within_ceiling"])
    if task == "charlm":
        result["headline_charlm_leg"] = bool(
            result["val_perplexity"] <= 3.86
            and result["params_within_ceiling"])
    if steps == 200:
        ok = (math.isfinite(result["final_train_loss"])
              and result["single_writer_ok"])
        if task == "mqar":
            ok = ok and result["heldout_accuracy"] > 0.016
        result["smoke_pass"] = bool(ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-trm_anchor-{task}{suffix}.json"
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr,
        d=args.d, seed=args.seed, resume=args.resume,
        ckpt_interval=args.ckpt_interval)
