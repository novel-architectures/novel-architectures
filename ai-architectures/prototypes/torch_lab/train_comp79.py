"""Train + evaluate candidate 79 (Hard Stack Execution, matrix 25).

Copied verbatim from train_comp68.py (the 68 gate trainer) plus:
  * --hard: the stack update uses the argmax action (hard one-hot,
    detached) once the teacher-forcing anneal ends (step 600) and
    at eval — scm.py hard_stack flag. With --hard off the trainer
    IS train_comp68 (bit-identical trajectory; verified by the
    200-step smoke diff).
  * Gold-action-accuracy diagnostic (spec, mandatory): fraction of
    steps where the controller's argmax action equals the gold
    action, per phase (input / filler / output) at eval, layer 0.
  * Checkpoint prefix comp79-gate; result torch-comp79-gate-rcopy*.json.

Original candidate-68 header follows —

Train + evaluate candidate 68 (Teacher-Forced Stack with Entropy
Floor, matrix 21).

comp68.Comp68Model = comp66.Comp66Model copied unchanged (59's
Comp59Model with the 16-way rcopy head). Construction order and
inits unchanged, so the seed-0/seed-1 stack weights are the same
draws 66's gate used. The TRAINING changes (this file + scm.py
teacher-forcing hooks, no new parameters):
  (a) teacher forcing — with probability p_tf annealed linearly
      1.0 -> 0 over steps 0-600, each position's stack update uses
      the gold action (hard one-hot) instead of the controller's
      soft action. Gold schedule from the task structure (rcopy
      T=64: x positions 0-15 input, 16-47 filler, 48 cue, 49-63
      output): PUSH 0-15, NO-OP 16-48, POP 49-63. The pop starts
      at 49, not 48: the read at 48 (cue) needs the stack top
      intact to emit rev[0]; popping at 49 exposes rev[1].
  (b) aux action loss — L_act = CE(softmax(ctrl logits / tau),
      gold), weight w_act annealed cosine 1.0 -> 0 over steps
      0-1200, both stack layers.
  (c) entropy floor — L_ent = 0.5 * max(0, 0.5 - H) on the
      controller's 3-way action distribution (mean over both
      layers), added only while tau > 0.5, zero after.
Total loss = L_task + w_act * L_act + L_ent. AdamW lr 2e-3.

Gate FIRST (this file): the stack column alone, 63's stage-1
protocol verbatim (rcopy-only, freeze others, frozen_grad_max
check), 2000 steps, seed 0 AND seed 1. Bars: rcopy >= 90% AND
pop >= 10% AND mean depth >= 2.0 on BOTH seeds. One seed passing
= WEAKENED PASS at best; both failing = KILLED as a fresh-stack
design, do NOT proceed to joint (composition line closed).

No-op-trap diagnostic (mandatory, can fail the mechanism claim
even if the numbers pass): action entropy at step 600 >= 0.5 on
both seeds AND the phase split shows push in the input window /
pop in the output window (gold schedule — NOT 66 seed 1's
filler-push circuit). The gate eval at step 2000 is 800 steps
after supervision is fully off (step 1200).

The joint headline (59's falsifier verbatim) lives in a follow-up
once the gate passes — it reuses train_comp59's joint trainer with
Comp68Model swapped in + these same mechanisms on rcopy steps.

Smoke: gate smoke, 200 steps. Criteria: finite loss, rcopy >
6.3% and pop > 0.6% (66's floors), entropy at step 200 >= 0.5
(the floor is alive — if entropy is already ~0.01 at 200 steps
the floor failed as a build check: stop, do not run the gate).
Also logs the fraction of steps where the floor penalty was
active.

Mandatory diagnostics (spec): action-entropy trajectory over
training plus push/pop rates split by phase — input window (first
16 positions) vs filler/cue vs output window (last 16), as in 66
— plus a gold-aligned split (push 0-15 / noop 16-48 / pop 49-63)
and per-layer push/pop rates and depths.

Usage:
  python3 train_comp68.py --steps 200     (gate smoke)
  python3 train_comp68.py --steps 2000    (gate headline, seed 0)
  python3 train_comp68.py --steps 2000 --seed 1   (seed-1 gate)

Writes ../results/torch-comp68-gate-rcopy[-sN][-seedN].json.
Checkpoints (local only, NOT synced to the repo) live in
../checkpoints/comp68-gate[-seedN].pt, saved only on a gate pass.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp68 import Comp68Model
from tasks import batch_parity, get_batch
from train import masked_acc, masked_ce
from train_comp59 import _eval_task, _train_batch
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

# Parameter routing: name prefix -> owning task (same as 59/63).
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


def _frozen_grad_max(model):
    """Max |grad| over frozen params after a backward pass. Must be
    0.0 (frozen params get no grad at all)."""
    mx = 0.0
    for n, p in model.named_parameters():
        if not p.requires_grad and p.grad is not None:
            mx = max(mx, float(p.grad.abs().max()))
    return mx


def _stack_diag(model, batch=64):
    """Stack diagnostics on held-out rcopy batches (eval, tau 0.1):
    per-layer push/pop/depth/entropy + phase-split push/pop on
    layer 0 (input first 16 / filler-cue middle / output last 16)."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
    model.counter.set_tau(1.0)
    per_layer = []
    phase_push = {"input": [], "filler_cue": [], "output": []}
    phase_pop = {"input": [], "filler_cue": [], "output": []}
    with torch.no_grad():
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            model.eval()
            _ = model(x, "rcopy")
            mixers = model.stack_mixers()
            layer_rows = []
            for l in mixers:
                layer_rows.append({
                    "push_rate": round(l.last_push_rate, 4),
                    "pop_rate": round(l.last_pop_rate, 4),
                    "noop_rate": round(l.last_noop_rate, 4),
                    "mean_depth": round(l.last_mean_depth, 3),
                    "action_entropy": round(l.last_action_entropy, 4),
                })
            per_layer.append(layer_rows)
            # Phase split from layer 0's per-step actions.
            acts = mixers[0].last_actions  # (T,3) [push, pop, noop]
            T = len(acts)
            for name, sl in (("input", slice(0, 16)),
                             ("filler_cue", slice(16, T - 16)),
                             ("output", slice(T - 16, T))):
                seg = acts[sl]
                phase_push[name].append(
                    sum(a[0] for a in seg) / max(1, len(seg)))
                phase_pop[name].append(
                    sum(a[1] for a in seg) / max(1, len(seg)))
    n = len(per_layer)
    out = {}
    for li in range(2):
        for k in ("push_rate", "pop_rate", "noop_rate", "mean_depth",
                  "action_entropy"):
            out[f"layer{li}_{k}"] = round(
                sum(row[li][k] for row in per_layer) / n, 4)
    for name in ("input", "filler_cue", "output"):
        out[f"phase_{name}_push_rate"] = round(
            sum(phase_push[name]) / len(phase_push[name]), 4)
        out[f"phase_{name}_pop_rate"] = round(
            sum(phase_pop[name]) / len(phase_pop[name]), 4)
    # Layer-0 aggregates under the 63 names, for direct comparison.
    out["mean_stack_depth"] = out["layer0_mean_depth"]
    out["stack_action_entropy"] = out["layer0_action_entropy"]
    out["stack_push_rate"] = out["layer0_push_rate"]
    out["stack_pop_rate"] = out["layer0_pop_rate"]
    # 68 gold-aligned split (layer 0, free-running controller):
    # push concentrated 0-15, noop 16-48, pop 49-63. Computed from
    # the same last_actions (T,3) batch-mean rows used above.
    gold_push, gold_noop, gold_pop = [], [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            model.eval()
            _ = model(x, "rcopy")
            acts = model.stack_mixers()[0].last_actions
            T = len(acts)
            gold_push.append(sum(a[0] for a in acts[:16]) / 16)
            gold_noop.append(sum(a[2] for a in acts[16:T - 15]) / (T - 31))
            gold_pop.append(sum(a[1] for a in acts[T - 15:]) / 15)
    out["gold_input_push_rate"] = round(sum(gold_push) / len(gold_push), 4)
    out["gold_mid_noop_rate"] = round(sum(gold_noop) / len(gold_noop), 4)
    out["gold_output_pop_rate"] = round(sum(gold_pop) / len(gold_pop), 4)
    return out


def _save_ckpt(model, seed):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"comp79-gate{'-seed' + str(seed) if seed else ''}.pt"
    torch.save({"state_dict": model.state_dict(), "seed": seed}, path)
    return path


def _fresh_model(seed):
    torch.manual_seed(seed)
    return Comp68Model(d=64, k=6, key_dim=16, val_dim=16,
                       max_depth=32, push_dim=16)


def _gold_actions(batch, T):
    """Gold stack-action schedule for rcopy (T=64 x positions):
    PUSH (0) on input 0-15, NO-OP (2) on filler+cue 16-48,
    POP (1) on output 49-63. The pop starts at 49, not 48: the
    read at 48 (cue) needs the stack top intact to emit rev[0].
    Derived from T only (push first 16, pop last 15)."""
    gold = torch.full((batch, T), 2, dtype=torch.long)
    gold[:, :16] = 0
    gold[:, T - 15:] = 1
    return gold


def _ctrl_entropy(logits, tau):
    """Mean action entropy (nats) of the controller distribution
    softmax(logits / tau), over batch and positions."""
    p = F.softmax(logits / tau, dim=-1)
    h = -(p * p.clamp(min=1e-9).log()).sum(-1)
    return h.mean()


def _train_gate(model, steps, batch, lr, seed, resume=False,
                ckpt_interval=500, hard=False):
    """rcopy-only gate training (63 stage-1 protocol verbatim),
    plus 68's mechanisms: teacher forcing (p_tf 1.0 -> 0 over
    steps 0-600), aux action CE (w_act cosine 1.0 -> 0 over steps
    0-1200), entropy floor 0.5 * max(0, 0.5 - H) while tau > 0.5.
    Plus the entropy trajectory the spec mandates: layer-0 action
    entropy sampled every 200 steps."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    stack_layers = model.stack_mixers()
    counter = model.counter
    for l in stack_layers:
        l.hard_stack = hard
    losses = []
    task_losses = []
    act_losses = []
    ent_losses = []
    entropy_traj = {}
    frozen_max = 0.0
    floor_active = 0
    floor_eligible = 0
    tf_rates = []
    gold = None
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh.
    # tau / p_tf / w_act are pure functions of step, so continuing
    # the loop from step+1 rebuilds them; the cosine schedule is
    # rebuilt the same way (last_epoch set to S+1; the loaded lr
    # is already the post-step-S value).
    prefix = f"comp79-gate{'-seed' + str(seed) if seed else ''}"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            # Global RNG state rides in extra: any forward-pass
            # draw (e.g. SCM teacher forcing) must continue the
            # same stream, or the resumed trajectory diverges.
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            # Rebuild the cosine schedule from the restored step: at
            # the start of loop index S+1 the clean run has
            # last_epoch == S+1 and lr == the loaded lr (saved after
            # step S's sched.step()). Do NOT advance by calling
            # step() in a loop: CosineAnnealingLR chains each step
            # from the CURRENT lr, so replaying the early ratios
            # onto the already-annealed lr silently re-anneals it.
            if extra.get("total_steps") is not None and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps} — the tau/LR schedules will differ "
                      f"from the original run", flush=True)
            sched.last_epoch = resumed_from + 1
            sched._step_count = resumed_from + 2
            entropy_traj = dict(extra.get("entropy_traj", {}))
            floor_active = extra.get("floor_active", 0)
            floor_eligible = extra.get("floor_eligible", 0)
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    for step in range(start_step, steps):
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        p_tf = max(0.0, 1.0 - step / 600.0)
        if step < 1200:
            w_act = 0.5 * (1 + math.cos(math.pi * step / 1200.0))
        else:
            w_act = 0.0
        for l in stack_layers:
            l.set_tau(tau)
        counter.set_tau(1.0)
        x, y, mask = _train_batch("rcopy", batch, step, 16)
        if gold is None or gold.shape[1] != x.shape[1]:
            gold = _gold_actions(batch, x.shape[1])
        for l in stack_layers:
            l.teacher_gold = gold
            l.teacher_p = p_tf
        logits = model(x, "rcopy")
        loss_task = masked_ce(logits, y, mask)
        # (b) aux action CE, both stack layers.
        l_act = torch.zeros((), dtype=logits.dtype)
        h_mean = torch.zeros((), dtype=logits.dtype)
        for l in stack_layers:
            cl = l.last_ctrl_logits  # (B,T,3), differentiable
            l_act = l_act + F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1))
            h_mean = h_mean + _ctrl_entropy(cl, tau)
        l_act = l_act / len(stack_layers)
        h_mean = h_mean / len(stack_layers)
        # (c) entropy floor, only while tau > 0.5.
        if tau > 0.5:
            floor_eligible += 1
            l_ent = 0.5 * torch.clamp(0.5 - h_mean, min=0.0)
            if float(h_mean.detach()) < 0.5:
                floor_active += 1
        else:
            l_ent = torch.zeros((), dtype=logits.dtype)
        loss = loss_task + w_act * l_act + l_ent
        opt.zero_grad()
        loss.backward()
        frozen_max = max(frozen_max, _frozen_grad_max(model))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(
            prefix, model, opt, step, ckpt_interval,
            extra={"entropy_traj": entropy_traj,
                   "floor_active": floor_active,
                   "floor_eligible": floor_eligible,
                   "rng": torch.get_rng_state(),
                   "total_steps": steps})
        losses.append(loss.item())
        task_losses.append(loss_task.item())
        act_losses.append(float(l_act.detach()))
        ent_losses.append(float(l_ent.detach()))
        tf_rates.append(float(stack_layers[0].last_tf_rate))
        if step % 200 == 0:
            entropy_traj[str(step)] = round(
                stack_layers[0].last_action_entropy, 4)
            print(f"step {step} loss {loss.item():.3f} "
                  f"task {loss_task.item():.3f} act {float(l_act):.3f} "
                  f"ent_pen {float(l_ent):.3f} H {float(h_mean):.3f} "
                  f"p_tf {p_tf:.2f} w_act {w_act:.2f} "
                  f"entropy {stack_layers[0].last_action_entropy:.4f}",
                  flush=True)
    entropy_traj[str(steps)] = round(stack_layers[0].last_action_entropy, 4)
    for l in stack_layers:  # eval runs free-running, no teacher forcing
        l.teacher_gold = None
        l.teacher_p = 0.0
    stats = {
        "final_train_loss_total": checkpoint.mean_last(losses),
        "final_train_loss_act": float(sum(act_losses[-50:]) / len(act_losses[-50:])),
        "final_train_loss_ent_floor": float(sum(ent_losses[-50:]) / len(ent_losses[-50:])),
        "floor_active_frac": (floor_active / floor_eligible
                              if floor_eligible else 0.0),
        "floor_eligible_steps": floor_eligible,
        "mean_tf_rate": float(sum(tf_rates) / len(tf_rates)) if tf_rates else 0.0,
    }
    return (task_losses, frozen_max, time.time() - t0, entropy_traj,
            stats, resumed_from)



def _gold_action_acc(model, batch=64, n_batches=10):
    """Gold-action accuracy (79 diagnostic, mandatory): fraction of
    steps where layer 0's argmax action equals the gold action, per
    phase (input 0-15 / filler 16-48 / output 49-63), free-running
    eval at tau 0.1. If the gate fails on rcopy AND this is ~33%
    (chance), the hard stack is untrainable as built; if it is high
    (>80%) the controller knows the actions and the failure is in
    execution/read."""
    for l in model.stack_mixers():
        l.set_tau(0.1)
        l.teacher_gold = None
        l.teacher_p = 0.0
    model.counter.set_tau(1.0)
    model.eval()
    tot = {"input": [0, 0], "filler": [0, 0], "output": [0, 0]}
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("rcopy", batch, seed=90000 + i)
            _ = model(x, "rcopy")
            cl = model.stack_mixers()[0].last_ctrl_logits  # (B,T,3)
            pred = cl.argmax(dim=-1)
            gold = _gold_actions(batch, x.shape[1])
            T = x.shape[1]
            for name, sl in (("input", slice(0, 16)),
                             ("filler", slice(16, T - 15)),
                             ("output", slice(T - 15, T))):
                ok = (pred[:, sl] == gold[:, sl]).float().sum().item()
                n = pred[:, sl].numel()
                tot[name][0] += ok
                tot[name][1] += n
    out = {}
    for name in ("input", "filler", "output"):
        ok, n = tot[name]
        out[f"gold_acc_{name}"] = round(ok / max(1, n), 4)
    all_ok = sum(v[0] for v in tot.values())
    all_n = sum(v[1] for v in tot.values())
    out["gold_acc_overall"] = round(all_ok / max(1, all_n), 4)
    return out


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_gate(steps, batch, lr, seed, resume=False, ckpt_interval=500,
           hard=False):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    (losses, frozen_max, secs, entropy_traj, stats,
     resumed_from) = _train_gate(model, steps, batch, lr, seed,
                                 resume=resume,
                                 ckpt_interval=ckpt_interval,
                                 hard=hard)
    result = {
        "model": "comp79", "candidate": 79, "stage": "gate",
        "stage_task": "rcopy",
        "steps": steps, "batch": batch, "seed": seed, "d": 64, "k_bits": 6,
        "params": model.n_params(),
        "seconds": round(secs, 1),
        "resumed_from": resumed_from,
        "final_train_loss_rcopy": checkpoint.mean_last(losses),
        "frozen_grad_max_abs": frozen_max,
        "action_entropy_trajectory": entropy_traj,
        "entropy_at_step_600": entropy_traj.get("600"),
        "teacher_forcing": {"p_tf": "linear 1.0 -> 0 over steps 0-600",
                            "w_act": "cosine 1.0 -> 0 over steps 0-1200",
                            "entropy_floor": "0.5 * max(0, 0.5 - H) while tau > 0.5"},
    }
    result.update(stats)
    acc, ev_loss = _eval_task(model, "rcopy", batch)
    result["heldout_accuracy_rcopy"] = acc
    result["eval_loss_rcopy"] = ev_loss
    result.update(_stack_diag(model, batch))
    result.update(_gold_action_acc(model, batch))
    result["hard_stack"] = hard
    rcopy_pct = acc * 100
    result["gate_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and result["stack_pop_rate"] * 100 >= 10.0
                   and result["mean_stack_depth"] >= 2.0) else "FAIL")
    # No-op-trap diagnostic (spec): entropy at step 600 >= 0.5 AND
    # the gold phase split (push input / pop output). Reported for
    # the 2000-step gate; at 200 steps there is no step-600 sample.
    if steps == 2000:
        ent600 = entropy_traj.get("600")
        result["trap_diagnostic_pass"] = bool(
            ent600 is not None and ent600 >= 0.5
            and result["gold_input_push_rate"] >= 0.5
            and result["gold_output_pop_rate"] >= 0.5)
    if steps == 200:
        # 79 smoke criteria (spec): finite loss, rcopy > 6.25%
        # (chance floor), gold-action accuracy > 50% (the controller
        # is learning the classification — if ~33% at 200 steps, stop
        # and check the aux CE wiring, do not burn the headline).
        # The smoke does NOT gate on pop (teacher forcing still
        # mostly on; hard execution never fires in a 200-step run).
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.0625
              and result["gold_acc_overall"] > 0.50)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_6.25pct"] = bool(acc > 0.0625)
        result["smoke_gold_acc_gt_50pct"] = bool(
            result["gold_acc_overall"] > 0.50)
    if steps == 2000 and result["gate_bar"] == "PASS":
        _save_ckpt(model, seed)
        result["checkpoint"] = (
            f"checkpoints/comp79-gate{'-seed' + str(seed) if seed else ''}.pt"
            " (local only)")
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    return _write(RESULTS / f"torch-comp79-gate-rcopy{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard", action="store_true",
                    help="hard stack execution (argmax actions once teacher forcing ends)")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run_gate(args.steps, args.batch, args.lr, args.seed,
             resume=args.resume, ckpt_interval=args.ckpt_interval,
             hard=args.hard)
