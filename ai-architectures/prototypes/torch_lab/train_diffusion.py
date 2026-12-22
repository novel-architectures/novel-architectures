"""Train + evaluate candidate 33 (Test-Time Diffusion).

Usage:
  python3 train_diffusion.py --task parity --steps 1000 --T 16
  python3 train_diffusion.py --task mqar --steps 2000 --T 16 --remask
  python3 train_diffusion.py --task copy --steps 1500 --T 4   (smoke test)

Training: MDLM objective (uniform masking rate per sequence, CE on
masked positions only). Same LR / optimizer / steps as the flat
transformer runs in train.py, so the comparison is clean.

Evaluation: conditional generation — context positions are given,
answer positions (mask==1 in the task batch) start as MASK and are
filled by T diffusion steps. Accuracy is scored only on the answer
positions, on 10 fresh batches, same as train.py's held-out eval.

Writes ai-architectures/results/torch-diffusion-<task>.json with the
same core fields as train.py plus diffusion diagnostics (per-step
confidence, re-mask rate, steps to full unmask, converged flag) and
the falsifier verdicts from candidate 33's spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from diffusion import MaskedDiffusion, generate, mask_random
from tasks import VOCAB, CharLM, get_batch

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "parity": 1000, "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md)
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def full_sequence(task, x, y, mask, lm=None):
    """Build the sequence the denoiser trains on: context tokens plus
    the TRUE answer tokens at answer positions (standard masked
    diffusion: the model learns to recover masked positions)."""
    if task == "charlm":
        # x is data[i:i+128], y is data[i+1:i+129]; the underlying
        # text window is 129 tokens long.
        return torch.cat([x[:, :1], y], dim=1)
    seq = x.clone()
    seq[mask.bool()] = y[mask.bool()]
    return seq


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3, T=16,
        remask=False, eval_Ts=None):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = CharLM(DATA) if task == "charlm" else None
    vocab = lm.vocab if lm else VOCAB[task]
    model = MaskedDiffusion(vocab, d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses = []
    for step in range(steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        seq = full_sequence(task, x, y, mask, lm)
        g = torch.Generator().manual_seed(2000 + step)
        m = mask_random(seq, g)
        masked = seq.clone()
        masked[m.bool()] = model.mask_id
        t = torch.randint(0, max(T, 1), (batch,))
        logits = model(masked, t)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab), seq.reshape(-1), reduction="none"
        ).reshape(seq.shape)
        loss = (loss * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    # held-out evaluation: conditional generation, 10 fresh batches
    eval_Ts = eval_Ts or [T]
    evals = {}
    for Te in eval_Ts:
        accs, diags = [], []
        with torch.no_grad():
            for i in range(10):
                if lm:
                    # charlm: mask a random 50% of positions (seeded)
                    # and measure recovery — flagged as masked-recovery,
                    # not a perplexity, in the result JSON.
                    x, y, _ = lm.batch(batch, seed=90000 + i, split="val")
                    seq = full_sequence(task, x, y, None, lm)
                    g = torch.Generator().manual_seed(777000 + i)
                    m = (torch.rand(seq.shape, generator=g) < 0.5).float()
                    pred, diag = generate(model, seq, m, T=Te, remask=remask)
                    accs.append(float(((pred == seq).float() * m).sum() / m.sum()))
                    diags.append(diag)
                else:
                    x, y, mask = get_batch(task, batch, seed=90000 + i)
                    seq = full_sequence(task, x, y, mask)
                    pred, diag = generate(model, seq, mask, T=Te, remask=remask)
                    accs.append(float(((pred == seq).float() * mask).sum() / mask.sum()))
                    diags.append(diag)
        evals[Te] = {
            "heldout_accuracy": float(sum(accs) / len(accs)),
            "mean_steps_to_full_unmask": float(
                sum(d["steps_to_full_unmask"] for d in diags) / len(diags)),
            "mean_final_remask_rate": float(
                sum(d["final_remask_rate"] for d in diags) / len(diags)),
            "all_converged": all(d["converged"] for d in diags),
            "per_step_confidence": diags[0]["per_step_confidence"],
            "per_step_remask_rate": diags[0]["per_step_remask_rate"],
        }
    main = evals[T]
    result = {
        "model": "diffusion",
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "T": T,
        "remask": remask,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "heldout_accuracy": main["heldout_accuracy"],
        "seconds": round(time.time() - t0, 1),
        "evals_by_T": {str(k): v for k, v in evals.items()},
        "converged": main["all_converged"],
        "steps_to_full_unmask": main["mean_steps_to_full_unmask"],
        "final_remask_rate": main["mean_final_remask_rate"],
    }
    # Falsifier verdicts from the candidate 33 spec.
    base = BASELINE.get(task, {})
    if task == "parity":
        result["falsifier_parity"] = (
            "BREAKTHROUGH" if main["heldout_accuracy"] >= 0.90 else
            "FAIL-global-consistency-story-wrong-at-toy-scale"
            if main["heldout_accuracy"] < 0.60 else "PARTIAL")
    if task == "mqar":
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if main["heldout_accuracy"] * 100 >= base["trm_attn"] else
            "KILL" if main["heldout_accuracy"] * 100 < base["transformer"] else
            "BELOW-BAR")
    if task == "charlm":
        # masked-recovery accuracy, not perplexity — not comparable to
        # the AR 9.96 number; recorded for the record only.
        result["note_charlm"] = (
            "masked-recovery accuracy, NOT perplexity — not comparable "
            "to AR charlm perplexity; diffusion evaluated on infilling")
    if not main["all_converged"] or main["mean_final_remask_rate"] > 0.10:
        result["falsifier_stability"] = "KILL-on-stability"
    else:
        result["falsifier_stability"] = "OK"
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = f"-T{T}" if T != 16 else ""
    if remask:
        suffix += "-remask"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    path = RESULTS / f"torch-diffusion-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="parity")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--remask", action="store_true")
    ap.add_argument("--eval_Ts", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        T=args.T, remask=args.remask, eval_Ts=args.eval_Ts, seed=args.seed)
