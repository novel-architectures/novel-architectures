"""Candidate 87 as a character LM (WikiText-2 probe) — balanced stack.

The 81 charlm probe trainer verbatim, plus two cheap pressures on
charlm steps ONLY, to teach the stack to pop on text (81 on WT2:
push ~53%/45%, pop ~0.1%, mean depth 68/57 — a growing memory,
not a balanced stack):

  (a) depth budget: lambda_depth * mean(max(0, depth - 16) / 16),
      exactly zero while depth <= 16 (rcopy's max needed depth);
  (b) push cost: lambda_push * mean(push rate).

Defaults lambda_depth=0.1, lambda_push=0.01 (spec: one halving
each, 0.05 / 0.005, is the named remedy if the LM degrades — not
repeated tuning).

Model is Comp68Model UNCHANGED — the pressures are loss terms in
the trainer only, no new parameters. Joint legs are inherited
from 81 (already passed both seeds at d=64 and d=128) and are NOT
re-run: the pressures never touch joint steps.

How the terms are computed (no model change): after the forward
pass each stack mixer's last_ctrl_logits (B,T,3, differentiable)
gives the controller's soft actions at the current tau,
acts = softmax(logits / tau). The SCM's own depth update is
depth <- max(0, depth + a_push - a_pop), so the budget term
rebuilds that trajectory from the same actions (teacher forcing
is off on charlm steps, so acts_eff == acts exactly). Push rate
is mean acts[:,:,0]. Both terms are averaged over the two stack
layers.

Depth-trajectory diagnostic (mandatory, spec): mean end-of-seq
depth (the same quantity as 81's reported 68.29/57.42) averaged
over each 200-step window, recorded in depth_trajectory — it must
fall and hold <= 32 by step 1000.

Checkpointing (checkpoint.py contract): --resume + --ckpt-interval
(default 500), prefix comp87-charlm[-dN][-seedN], resumed_from in
the result JSON. The cosine LR schedule and the tau anneal are
pure functions of step, rebuilt from the restored step.

Eval is the 81 probe's eval verbatim (10 val + 10 test batches,
same seeds, eval tau 0.1, stack ablation on the same weights) —
no penalty terms at eval.

Result: results/torch-comp87-charlm-d128-wt2.json
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import checkpoint
from comp68 import Comp68Model
from train import DEFAULT_STEPS, RESULTS, _make_lm, masked_acc, masked_ce

ROOT = Path(__file__).resolve().parent.parent.parent

# rcopy's max needed depth: the budget is exactly zero at/below this.
DEPTH_FREE = 16.0


def _charlm_logits(model, x):
    """Full-81-model LM logits for a char batch."""
    h = model.emb(x)
    hr = h
    for blk in model.recall_layers:
        hr = blk(hr)
    hs = h
    for blk in model.stack_layers:
        hs = blk(hs)
    return model.mqar_head(model.ln_recall(hr) + model.ln_stack(hs))


def _set_tau(model, tau):
    for blk in model.stack_layers:
        blk.mixer.set_tau(tau)


def _stack_pressures(model, tau):
    """(depth_budget, push_cost) — differentiable, averaged over layers.

    Rebuilds the SCM's own soft-depth trajectory from the
    controller logits of the just-run forward pass:
    depth_t = max(0, depth_{t-1} + a_push - a_pop).
    """
    budget_terms, push_terms = [], []
    for blk in model.stack_layers:
        cl = blk.mixer.last_ctrl_logits  # (B, T, 3), differentiable
        acts = F.softmax(cl / tau, dim=-1)
        a_push, a_pop = acts[:, :, 0], acts[:, :, 1]
        push_terms.append(a_push.mean())
        depth = torch.zeros_like(a_push[:, 0])
        excess = torch.zeros((), dtype=acts.dtype, device=acts.device)
        for t in range(acts.shape[1]):
            depth = (depth + a_push[:, t] - a_pop[:, t]).clamp(min=0.0)
            excess = excess + F.relu(depth - DEPTH_FREE).mean()
        budget_terms.append(excess / acts.shape[1] / DEPTH_FREE)
    return (sum(budget_terms) / len(budget_terms),
            sum(push_terms) / len(push_terms))


def _eval_lm(model, lm, batch, dev, split):
    """(acc, loss) over 10 fresh batches, plus stack diagnostics."""
    model.eval()
    accs, losses = [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            logits = _charlm_logits(model, x)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    diag = {}
    for j, blk in enumerate(model.stack_layers):
        m = blk.mixer
        diag[f"layer{j}_mean_depth"] = round(m.last_mean_depth, 3)
        diag[f"layer{j}_push_rate"] = round(m.last_push_rate, 4)
        diag[f"layer{j}_pop_rate"] = round(m.last_pop_rate, 4)
        diag[f"layer{j}_noop_rate"] = round(m.last_noop_rate, 4)
        diag[f"layer{j}_action_entropy"] = round(m.last_action_entropy, 4)
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses)), diag


def run_charlm87(steps=None, batch=64, seed=0, d=128, lr=2e-3,
                 lm_data="wikitext2", device="cuda",
                 lambda_depth=0.1, lambda_push=0.01,
                 resume=False, ckpt_interval=500):
    torch.manual_seed(seed)
    dev = torch.device(device)
    steps = steps or DEFAULT_STEPS["charlm"]
    lm = _make_lm("charlm", lm_data)
    vocab = lm.vocab
    assert vocab == 1153, f"WT2 union vocab expected 1153, got {vocab}"
    model = Comp68Model(d=d, k=6, vocab=vocab, key_dim=16, val_dim=16,
                        max_depth=32, push_dim=16)
    model.to(dev)
    pdev = next(model.parameters()).device
    print(f"MODEL DEVICE: {pdev} (requested {dev}) params={model.n_params()} "
          f"vocab={vocab}", flush=True)
    # NB: torch.device("cuda") != torch.device("cuda:0") — compare
    # type + index (None index = any index of that type).
    assert pdev.type == dev.type and (dev.index is None
                                      or pdev.index == dev.index), \
        f"model not on {dev} (got {pdev}) — CPU fallback, abort"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.time()
    losses, lm_losses, depth_terms, push_terms = [], [], [], []
    # Depth trajectory: mean end-of-seq depth per 200-step window
    # (layers averaged), vs 81's 68 — must fall and hold <= 32 by
    # step 1000.
    depth_traj = {}
    _win_depths = []

    prefix = "comp87-charlm"
    if d != 128:
        prefix += f"-d{d}"
    if seed != 0:
        prefix += f"-seed{seed}"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            if extra.get("total_steps") is not None and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps} — the tau/LR schedules will differ "
                      f"from the original run", flush=True)
            sched.last_epoch = resumed_from + 1
            sched._step_count = resumed_from + 2
            depth_traj = dict(extra.get("depth_trajectory", {}))
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    for step in range(start_step, steps):
        # Joint-run tau anneal, cosine 1.0 -> 0.1 over the run.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        _set_tau(model, tau)
        x, y, mask = lm.batch(batch, seed=1000 + step)
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        if step == 0:
            print(f"BATCH DEVICE: {x.device} (requested {dev})", flush=True)
            assert x.device.type == dev.type and (dev.index is None
                                                  or x.device.index == dev.index), \
                "batch not on device — CPU fallback, abort"
        model.train()
        logits = _charlm_logits(model, x)
        lm_loss = masked_ce(logits, y, mask)
        depth_budget, push_cost = _stack_pressures(model, tau)
        loss = lm_loss + lambda_depth * depth_budget + lambda_push * push_cost
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        lm_losses.append(lm_loss.item())
        depth_terms.append(float(depth_budget.detach()))
        push_terms.append(float(push_cost.detach()))
        _win_depths.append(sum(blk.mixer.last_mean_depth
                               for blk in model.stack_layers) / 2)
        checkpoint.periodic_save(
            prefix, model, opt, step, ckpt_interval,
            extra={"depth_trajectory": depth_traj,
                   "rng": torch.get_rng_state(),
                   "total_steps": steps})
        if (step + 1) % 200 == 0 or step == start_step:
            depth_traj[str(step + 1)] = round(
                sum(_win_depths) / len(_win_depths), 2)
            _win_depths = []
            print(f"step {step} loss {loss.item():.3f} lm {lm_loss.item():.3f} "
                  f"depth_term {float(depth_budget.detach()):.4f} "
                  f"push_term {float(push_cost.detach()):.4f} "
                  f"mean_depth {depth_traj[str(step + 1)]:.1f} tau {tau:.2f}",
                  flush=True)
        elif step % 250 == 0:
            print(f"step {step} loss {loss.item():.3f} tau {tau:.2f}",
                  flush=True)
    if _win_depths:
        depth_traj[str(steps)] = round(sum(_win_depths) / len(_win_depths), 2)
    _set_tau(model, 0.1)  # eval tau, as in the joint runs
    val_acc, val_loss, diag = _eval_lm(model, lm, batch, dev, "val")
    test_acc, test_loss, _ = _eval_lm(model, lm, batch, dev, "test")
    # Stack ablation on the same trained weights: kill the stack top
    # read (set_ablate(stack=True)) and re-eval valid.
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=True)
    ab_acc, ab_loss, _ = _eval_lm(model, lm, batch, dev, "val")
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=False)
    total_params = model.n_params()
    unused = sum(p.numel() for n, p in model.named_parameters()
                 if n.startswith(("rcopy_head", "counter", "parity_head")))
    result = {
        "model": "comp87",
        "task": "charlm",
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "lr": lr,
        "adaptation": "Comp68Model(vocab=1153); logits=mqar_head(ln_recall(recall_col) + ln_stack(stack_col)); counter/parity + rcopy_head unused; LM CE + depth budget (lambda_depth=0.1 * mean(max(0, depth-16)/16)) + push cost (lambda_push=0.01 * mean(push rate)), charlm-only; tau cosine 1.0->0.1, eval tau 0.1",
        "lambda_depth": lambda_depth,
        "lambda_push": lambda_push,
        "depth_free": DEPTH_FREE,
        "params": total_params,
        "params_active": total_params - unused,
        "params_unused_rcopy_counter_parity": unused,
        "final_train_loss": checkpoint.mean_last(losses),
        "final_train_lm_loss": checkpoint.mean_last(lm_losses),
        "final_depth_term": checkpoint.mean_last(depth_terms),
        "final_push_term": checkpoint.mean_last(push_terms),
        "depth_trajectory": depth_traj,
        "eval_loss": val_loss,
        "heldout_accuracy": val_acc,
        "val_perplexity": float(math.exp(val_loss)),
        "test_eval_loss": test_loss,
        "test_perplexity": float(math.exp(test_loss)),
        "test_accuracy": test_acc,
        "ablation_stack_val_perplexity": float(math.exp(ab_loss)),
        "ablation_stack_val_accuracy": ab_acc,
        "stack_diag_val": diag,
        "lm_corpus": "wikitext2-raw-v1",
        "lm_vocab": lm.vocab,
        "lm_train_chars": lm.train_chars,
        "lm_val_chars": lm.val_chars,
        "seconds": round(time.time() - t0, 1),
        "resumed_from": resumed_from,
        "device": str(dev),
        "device_name": (torch.cuda.get_device_name(0)
                        if dev.type == "cuda" else "cpu"),
        "cuda_available": torch.cuda.is_available(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "torch_version": torch.__version__,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS["charlm"]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if lm_data == "wikitext2":
        suffix += "-wt2"
    path = RESULTS / f"torch-comp87-charlm{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2"],
                    default="wikitext2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lambda-depth", type=float, default=0.1)
    ap.add_argument("--lambda-push", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run_charlm87(steps=args.steps, batch=args.batch, lr=args.lr,
                 d=args.d, seed=args.seed, lm_data=args.lm_data,
                 device=args.device, lambda_depth=args.lambda_depth,
                 lambda_push=args.lambda_push, resume=args.resume,
                 ckpt_interval=args.ckpt_interval)
