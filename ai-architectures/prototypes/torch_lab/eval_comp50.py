"""Evaluate a trained candidate 50 checkpoint, with device ablations.

Usage:
  python3 eval_comp50.py --checkpoint ~/workspace/c44work/comp50-headline.pt \
      --ablate none --out ~/workspace/c44work/torch-comp50-headline-eval.json
  python3 eval_comp50.py --checkpoint ... --ablate stack-zero --out ...
  python3 eval_comp50.py --checkpoint ... --ablate register-zero --out ...

Ablations (same as candidate 41):
  stack-zero    -- the stack read is replaced by zeros: rcopy and MQAR
                   must collapse while parity stays >80%.
  register-zero -- the register is frozen at zero (b_0 = 0 always):
                   parity must collapse while rcopy/MQAR hold.

Evaluates parity len 16/32/64, rcopy and MQAR (8 pairs) held-out,
10 batches of 64 each, same seeds as train_comp50.py.
"""
import argparse
import json
import time
from pathlib import Path

import torch
torch.set_num_threads(2)
import torch.nn.functional as F

from comp41 import Comp41Model
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce
from train_comp50 import _eval_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ablate", choices=["none", "stack-zero", "register-zero"],
                    default="none")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=32)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--push-dim", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = Comp41Model(d=args.d, k=args.k, max_depth=args.max_depth,
                        key_dim=args.key_dim, push_dim=args.push_dim)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()
    model.cas.set_tau(0.1)
    model.counter.set_tau(1.0)

    if args.ablate == "stack-zero":
        # The stack read is zeros: the retrieval head sees trunk only.
        model.cas.forward = lambda h: torch.zeros_like(h)
    elif args.ablate == "register-zero":
        # The register is frozen at zero: b_0 is always 0, so the
        # parity head sees a constant and parity must fall to chance.
        def _zero_counter(h, tokens=None):
            model.counter.last_b0 = torch.zeros(
                h.shape[0], h.shape[1], device=h.device)
            return None
        model.counter.forward = _zero_counter

    t0 = time.time()
    result = {
        "model": "comp50",
        "checkpoint": args.checkpoint,
        "ablation": args.ablate,
        "batch": args.batch,
        "seconds": 0.0,
    }
    parity_acc = {}
    for L in (16, 32, 64):
        acc, _ = _eval_task(model, "parity", args.batch, length=L)
        parity_acc[str(L)] = acc
    result["parity_by_len"] = parity_acc
    for t in ("rcopy", "mqar"):
        acc, ev_loss = _eval_task(model, t, args.batch)
        result[f"heldout_accuracy_{t}"] = acc
        result[f"eval_loss_{t}"] = ev_loss
    result["heldout_accuracy"] = {
        "parity": parity_acc["16"],
        "rcopy": result["heldout_accuracy_rcopy"],
        "mqar": result["heldout_accuracy_mqar"],
    }
    result["seconds"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
