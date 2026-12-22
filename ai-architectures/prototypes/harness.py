"""Pure-numpy prototype harness for the Nov 18 architecture burn.

No torch needed. Three tiny sequence models, all trained with plain
gradient descent on toy tasks, so a candidate architecture can be
compared against baselines in minutes on CPU.

Models (in models.py):
  - linear_attention: a simple linear-attention / kernel model.
  - gated_ssm: a tiny gated state-space style recurrence (diagonal state,
    input-dependent gate). This is the SSM family in miniature.
  - mlp_baseline: a plain per-position MLP with no recurrence, to show
    what a model with no memory at all can and cannot do.

Tasks:
  - copy: input is a short random sequence, then a delay, then the model
    must reproduce it. Tests long-range memory.
  - parity: output the parity (even/odd count of ones) of a binary
    sequence. Tests state tracking.

Usage:
  python3 harness.py --model gated_ssm --task copy --steps 300
  python3 harness.py --all   (runs every model on every task, short)

Results go to ../results/ as JSON, one file per run.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from models import build_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def make_batch(task, batch, length, rng):
    if task == "copy":
        x = rng.integers(0, 2, size=(batch, length)).astype(np.float64)
        # input: sequence, then zeros for the delay, then a cue.
        # target: the original sequence, shifted to the output window.
        inp = np.concatenate([x, np.zeros((batch, length)), np.ones((batch, 1))], axis=1)
        target = np.concatenate([np.zeros((batch, length)), x, np.zeros((batch, 1))], axis=1)
        return inp, target
    if task == "parity":
        x = rng.integers(0, 2, size=(batch, length)).astype(np.float64)
        parity = (x.sum(axis=1) % 2).reshape(-1, 1)
        inp = np.concatenate([x, np.zeros((batch, 1))], axis=1)
        target = np.concatenate([np.zeros((batch, length)), parity], axis=1)
        return inp, target
    raise ValueError(task)


def run(model_name, task, steps=300, length=8, batch=64, seed=0):
    rng = np.random.default_rng(seed)
    model = build_model(model_name, length)
    t0 = time.time()
    losses = []
    for step in range(steps):
        inp, target = make_batch(task, batch, length, rng)
        loss = model.train_step(inp, target)
        losses.append(loss)
    # held-out check
    inp, target = make_batch(task, 256, length, np.random.default_rng(999))
    pred = model.predict(inp)[:, :, 0]
    # accuracy on the output window only (where target is non-trivial)
    if task == "copy":
        out = slice(length, 2 * length)
    else:
        out = slice(length, length + 1)
    acc = float(np.mean((pred[:, out] > 0.5) == (target[:, out] > 0.5)))
    result = {
        "model": model_name,
        "task": task,
        "steps": steps,
        "length": length,
        "final_loss": float(np.mean(losses[-20:])),
        "heldout_accuracy": acc,
        "seconds": round(time.time() - t0, 1),
        "params": model.n_params(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{model_name}-{task}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gated_ssm")
    ap.add_argument("--task", default="copy")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        for m in ("linear_attention", "gated_ssm", "mlp_baseline"):
            for t in ("copy", "parity"):
                run(m, t, steps=args.steps)
    else:
        run(args.model, args.task, steps=args.steps)
