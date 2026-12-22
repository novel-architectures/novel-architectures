"""Train + evaluate candidate 70 (Drift-Triggered Re-Supervision
Stack, matrix 22).

comp70.Comp70Model = comp68.Comp68Model copied unchanged (only the
class name). Construction order and inits unchanged, so the
seed-0/seed-1 stack weights are the same draws 68's gate used.
Training is 68's gate verbatim for steps 0-1200 (teacher forcing
p_tf 1.0 -> 0 over 0-600, aux action CE cosine 1.0 -> 0 over
0-1200, entropy floor while tau > 0.5), PLUS the drift trigger
after step 1200 (spec 70):
  (a) probe — every 100 steps from step 1200, the controller's
      gold-action loss (same act CE 68 logs) is evaluated on a
      small fixed probe batch (64 rcopy rows, seed 777001, never
      trained on: training batches use seeds 1000+step, eval
      batches 90000+i). Probe act loss uses the current training
      tau, so it is comparable to 68's logged act loss (0.16 at
      step 1200, 0.64 at step 2000 on seed 0).
  (b) trigger — if probe act loss > theta (0.30, from 68's own
      numbers) and no episode is active and the cooldown has
      expired and fewer than 3 episodes have fired, a re-teach
      episode fires: the next 100 training steps run with
      p_tf = 1.0 and w_act = 1.0 (68's step-0 strengths), then a
      100-step cooldown. At most 3 episodes per run.
  (c) episode log — trigger step, probe act loss at trigger, and
      the probe value after the episode + cooldown (the first
      probe at/after episode_end + cooldown), so the verdict can
      say whether drift was caught-and-fixed, or structural.
Total loss during an episode = L_task + 1.0 * L_act + L_ent
(floor still governed by tau as in 68); outside episodes after
step 1200 the loss is L_task alone, exactly as 68's. Eval always
runs free (no teacher forcing, no probe).

Gate (this file): 68's gate verbatim on 68's build + trigger,
seeds 0 AND 1: rcopy >= 90% AND pop >= 10% AND mean depth >= 2.0
on BOTH seeds. Drift diagnostic (mandatory): entropy at step 600
>= 0.5 AND gold phase split (input push >= 50%, mid noop >= 80%,
output pop >= 40%) AND probe act loss at step 2000 <= 0.30.
One seed passing = WEAKENED PASS at best; both failing = KILLED
as a schedule fix, do NOT proceed to joint.

Smoke: gate smoke, 200 steps (68's criteria: finite loss, rcopy
> 6.3% and pop > 0.6%, entropy at step 200 >= 0.5). PLUS a
forced-trigger build check, same 200-step run with --theta 0.0
--probe-start 0 so an episode fires by construction: verify the
episode executes (p_tf = 1.0 and w_act = 1.0 for 100 steps),
probe act loss drops after it, and the run continues cleanly.
If the forced episode does not move probe act loss, the re-teach
path is broken: stop, fix the trainer, do not run the gate.

Usage:
  python3 train_comp70.py --steps 200     (gate smoke)
  python3 train_comp70.py --steps 200 --theta 0.0 --probe-start 0  (forced-trigger check)
  python3 train_comp70.py --steps 2000    (gate headline, seed 0)
  python3 train_comp70.py --steps 2000 --seed 1   (seed-1 gate)

Writes ../results/torch-comp70-gate-rcopy[-sN][-seedN].json.
Checkpoints (local only, NOT synced to the repo) live in
../checkpoints/comp70-gate[-seedN].pt, saved only on a gate pass.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from comp70 import Comp70Model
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
    gold_push, gold_noop, gold_pop = [], [], []
    with torch.inference_mode():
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
            # Gold-aligned split from the SAME forward: the old code
            # re-ran these identical 10 batches in a second loop
            # (same seeds, same eval state) just for these three
            # numbers — deleted below; values are bit-identical.
            # (Windows differ slightly from the phase split above:
            # gold mid is acts[16:T-15], gold pop acts[T-15:].)
            gold_push.append(sum(a[0] for a in acts[:16]) / 16)
            gold_noop.append(sum(a[2] for a in acts[16:T - 15]) / (T - 31))
            gold_pop.append(sum(a[1] for a in acts[T - 15:]) / 15)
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
    # the same last_actions (T,3) batch-mean rows used above —
    # accumulated in the first loop (deleted 2nd loop, audit #7).
    out["gold_input_push_rate"] = round(sum(gold_push) / len(gold_push), 4)
    out["gold_mid_noop_rate"] = round(sum(gold_noop) / len(gold_noop), 4)
    out["gold_output_pop_rate"] = round(sum(gold_pop) / len(gold_pop), 4)
    return out


def _save_ckpt(model, seed):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"comp70-gate{'-seed' + str(seed) if seed else ''}.pt"
    torch.save({"state_dict": model.state_dict(), "seed": seed}, path)
    return path


def _fresh_model(seed):
    torch.manual_seed(seed)
    return Comp70Model(d=64, k=6, key_dim=16, val_dim=16,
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


# Drift trigger (candidate 70, spec section "Prototype plan").
PROBE_BATCH = 64
PROBE_SEED = 777001  # fixed probe rows; never trained on (train seeds
# 1000+step, eval seeds 90000+i)
THETA_DEFAULT = 0.30
EPISODE_LEN = 100
COOLDOWN_LEN = 100
MAX_EPISODES = 3


def _probe_act_loss(model, stack_layers, tau, gold, batch=PROBE_BATCH):
    """Gold-action CE of the controller on the fixed probe batch,
    at the given tau (same act-loss definition 68 logs in
    training). Eval-only: no grads, model restored to train mode.
    Returns mean CE over both stack layers."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x, y, mask = get_batch("rcopy", batch, seed=PROBE_SEED)
        for l in stack_layers:
            l.set_tau(tau)
            l.teacher_gold = None
            l.teacher_p = 0.0
        _ = model(x, "rcopy")
        total = 0.0
        for l in stack_layers:
            cl = l.last_ctrl_logits  # (B,T,3), differentiable in train
            total += float(F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1)))
    if was_training:
        model.train()
    return total / len(stack_layers)


class DriftTrigger:
    """Closed-loop re-teach state machine (spec 70). Call
    ``step(s, probe_fn)`` once per training step BEFORE the step's
    forward pass; it returns (p_tf, w_act) overrides when an
    episode is active, else None. Probing happens inside, at
    probe_start + k*100, and the episode log is filled in as
    post-episode probes land."""

    def __init__(self, theta=THETA_DEFAULT, probe_start=1200,
                 episode_len=EPISODE_LEN, cooldown=COOLDOWN_LEN,
                 max_episodes=MAX_EPISODES):
        self.theta = theta
        self.probe_start = probe_start
        self.episode_len = episode_len
        self.cooldown = cooldown
        self.max_episodes = max_episodes
        self.probe_traj = {}
        self.episodes = []
        self.episode_remaining = 0
        self.cooldown_remaining = 0
        self.episodes_fired = 0

    def state(self):
        """Serializable trigger state, for checkpoint extra: a
        resumed run must know whether an episode / cooldown was
        live when it was killed, or it would silently re-probe
        and re-fire."""
        return {"probe_traj": dict(self.probe_traj),
                "episodes": [dict(e) for e in self.episodes],
                "episode_remaining": self.episode_remaining,
                "cooldown_remaining": self.cooldown_remaining,
                "episodes_fired": self.episodes_fired}

    def restore(self, s):
        self.probe_traj = dict(s.get("probe_traj", {}))
        self.episodes = [dict(e) for e in s.get("episodes", [])]
        self.episode_remaining = s.get("episode_remaining", 0)
        self.cooldown_remaining = s.get("cooldown_remaining", 0)
        self.episodes_fired = s.get("episodes_fired", 0)

    def _fill_after_values(self, step, value):
        for ep in self.episodes:
            if (ep.get("probe_act_after_episode_cooldown") is None
                    and step >= ep["episode_end_step"] + self.cooldown):
                ep["probe_act_after_episode_cooldown"] = round(value, 4)

    def step(self, s, probe_fn):
        """Run the probe if due; maybe open an episode; return
        (p_tf, w_act) if an episode covers this step, else None."""
        if s >= self.probe_start and (s - self.probe_start) % 100 == 0:
            value = probe_fn()
            self.probe_traj[str(s)] = round(value, 4)
            self._fill_after_values(s, value)
            if (value > self.theta and self.episode_remaining == 0
                    and self.cooldown_remaining == 0
                    and self.episodes_fired < self.max_episodes):
                self.episode_remaining = self.episode_len
                self.episodes_fired += 1
                self.episodes.append({
                    "trigger_step": s,
                    "probe_act_at_trigger": round(value, 4),
                    "probe_act_after_episode_cooldown": None,
                    "episode_end_step": s + self.episode_len,
                })
                print(f"step {s} DRIFT-TRIGGER episode "
                      f"#{self.episodes_fired} fires: probe act "
                      f"{value:.3f} > theta {self.theta} "
                      f"(steps {s}-{s + self.episode_len - 1} "
                      f"at p_tf=1.0, w_act=1.0)", flush=True)
        if self.episode_remaining > 0:
            self.episode_remaining -= 1
            if self.episode_remaining == 0:
                self.cooldown_remaining = self.cooldown
            return (1.0, 1.0)
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
        return None


def _train_gate(model, steps, batch, lr, seed, theta=THETA_DEFAULT,
                probe_start=1200, resume=False, ckpt_interval=1000):
    """rcopy-only gate training (63 stage-1 protocol verbatim),
    plus 68's mechanisms: teacher forcing (p_tf 1.0 -> 0 over
    steps 0-600), aux action CE (w_act cosine 1.0 -> 0 over steps
    0-1200), entropy floor 0.5 * max(0, 0.5 - H) while tau > 0.5,
    PLUS 70's drift trigger after probe_start (probe every 100
    steps, episode 100 steps at p_tf = 1.0 / w_act = 1.0,
    cooldown 100, max 3 episodes). Plus the entropy trajectory
    the spec mandates: layer-0 action entropy sampled every 200
    steps."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=torch.cuda.is_available())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    stack_layers = model.stack_mixers()
    counter = model.counter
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
    trigger = DriftTrigger(theta=theta, probe_start=probe_start)
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh.
    # tau / p_tf / w_act are pure functions of step, so continuing
    # the loop from step+1 rebuilds them; the cosine schedule is
    # rebuilt the same way (last_epoch set to S+1; the loaded lr
    # is already the post-step-S value).
    # The trigger state rides in extra so a mid-episode kill
    # resumes inside the same episode/cooldown.
    prefix = f"comp70-gate{'-seed' + str(seed) if seed else ''}"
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
            trigger.restore(extra.get("trigger", {}))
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
        # Drift trigger: probe (if due) may open an episode that
        # overrides this step's supervision strengths.
        if gold is None:
            gold = _gold_actions(batch, 64)
        override = trigger.step(
            step,
            lambda: _probe_act_loss(model, stack_layers, tau, gold))
        if override is not None:
            p_tf, w_act = override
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
                   "trigger": trigger.state(),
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
    # Final probe at step 2000's tau (0.1), for the drift
    # diagnostic (probe act loss at step 2000 <= 0.30).
    final_probe = _probe_act_loss(
        model, stack_layers, 0.1, _gold_actions(batch, 64))
    trigger.probe_traj[str(steps)] = round(final_probe, 4)
    return (task_losses, frozen_max, time.time() - t0, entropy_traj,
            stats, trigger, resumed_from)


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_gate(steps, batch, lr, seed, theta=THETA_DEFAULT,
             probe_start=1200, resume=False, ckpt_interval=1000):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    (losses, frozen_max, secs, entropy_traj, stats,
     trigger, resumed_from) = _train_gate(
        model, steps, batch, lr, seed, theta=theta,
        probe_start=probe_start, resume=resume,
        ckpt_interval=ckpt_interval)
    result = {
        "model": "comp70", "candidate": 70, "stage": "gate",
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
    result["drift_trigger"] = {
        "theta": theta, "probe_start": probe_start,
        "episode_len": EPISODE_LEN, "cooldown": COOLDOWN_LEN,
        "max_episodes": MAX_EPISODES,
        "probe_batch": PROBE_BATCH, "probe_seed": PROBE_SEED}
    result["probe_act_loss_trajectory"] = trigger.probe_traj
    result["episodes_fired"] = trigger.episodes_fired
    result["episodes"] = trigger.episodes
    result["probe_act_loss_at_2000"] = trigger.probe_traj.get(str(steps))
    acc, ev_loss = _eval_task(model, "rcopy", batch)
    result["heldout_accuracy_rcopy"] = acc
    result["eval_loss_rcopy"] = ev_loss
    result.update(_stack_diag(model, batch))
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
        probe2000 = result["probe_act_loss_at_2000"]
        result["drift_diagnostic_pass"] = bool(
            ent600 is not None and ent600 >= 0.5
            and result["gold_input_push_rate"] >= 0.5
            and result["gold_mid_noop_rate"] >= 0.8
            and result["gold_output_pop_rate"] >= 0.4
            and probe2000 is not None and probe2000 <= 0.30)
    if steps == 200:
        ent200 = entropy_traj.get("200")
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.063 and result["stack_pop_rate"] > 0.006
              and ent200 is not None and ent200 >= 0.5)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_6.3pct"] = bool(acc > 0.063)
        result["smoke_pop_gt_0.6pct"] = bool(result["stack_pop_rate"] > 0.006)
        result["smoke_entropy_at_200_ge_0.5"] = bool(
            ent200 is not None and ent200 >= 0.5)
        result["smoke_entropy_at_200"] = ent200
    if theta == 0.0:
        # Forced-trigger build check: an episode must have fired
        # and the probe act loss must have dropped after it.
        traj = trigger.probe_traj
        first = traj.get(str(probe_start))
        after = None
        for k in sorted(traj, key=lambda v: int(v)):
            if int(k) > probe_start:
                after = traj[k]
                break
        result["forced_trigger_check"] = bool(
            trigger.episodes_fired >= 1 and first is not None
            and after is not None and after < first)
        result["forced_trigger_first_probe_act"] = first
        result["forced_trigger_after_probe_act"] = after
    if steps == 2000 and result["gate_bar"] == "PASS":
        _save_ckpt(model, seed)
        result["checkpoint"] = (
            f"checkpoints/comp70-gate{'-seed' + str(seed) if seed else ''}.pt"
            " (local only)")
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    return _write(RESULTS / f"torch-comp70-gate-rcopy{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--theta", type=float, default=THETA_DEFAULT)
    ap.add_argument("--probe-start", type=int, default=1200)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=1000)
    args = ap.parse_args()
    run_gate(args.steps, args.batch, args.lr, args.seed,
             theta=args.theta, probe_start=args.probe_start,
             resume=args.resume, ckpt_interval=args.ckpt_interval)
