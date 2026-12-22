"""Parity length-generalisation test (standalone).

Trains a model on parity of length <= train_len, then evaluates on
longer lengths it never saw. A model that learned a real counter /
stack generalises; a model that memorised length-specific behaviour
collapses. This is the SCM falsification test from
candidates/05-stack-counter.md.

Usage:
  python3 eval_parity_gen.py --model scm --train-len 16 --steps 1500
  python3 eval_parity_gen.py --model transformer --train-len 16 --steps 1500

Writes results/parity-gen-<model>.json with accuracy at each length.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models import build_model
from tasks import batch_parity

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"


def masked_ce(logits, y, mask):
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
    return (loss.reshape(y.shape) * mask).sum() / mask.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="scm")
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model = build_model(args.model, 2, d=64)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    t0 = time.time()
    for step in range(args.steps):
        x, y, mask = batch_parity(args.batch, length=args.train_len, seed=2000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    accs = {}
    with torch.no_grad():
        for L in (args.train_len, 24, 32, 48, 64):
            correct, total = 0.0, 0.0
            for i in range(10):
                x, y, mask = batch_parity(args.batch, length=L, seed=90000 + i)
                pred = model(x).argmax(-1)
                correct += float(((pred == y).float() * mask).sum())
                total += float(mask.sum())
            accs[str(L)] = round(correct / total, 4)
    result = {
        "model": args.model,
        "task": "parity-length-generalisation",
        "train_len": args.train_len,
        "steps": args.steps,
        "lr": args.lr,
        "params": model.n_params(),
        "accuracy_by_length": accs,
        "seconds": round(time.time() - t0, 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"parity-gen-{args.model}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
