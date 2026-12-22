"""Train + evaluate candidate 80 (DAgger Free-Running Supervision,
matrix 26).

68's gate trainer verbatim (same model, same teacher forcing, aux
action CE, entropy floor) PLUS the DAgger aggregation loop (Ross et
al. 2011): from step 600 onward, every 200 steps, roll out the
current controller free-running on a batch of rcopy rows, record
(controller input, gold action) pairs from ITS OWN induced states,
and append them to a FIFO replay buffer (cap 10k pairs per layer).
The aux action CE is then computed on a 50/50 mix of gold-trajectory
states (68's supervision) and buffer states (induced states, sampled
50/50 by phase so output-window states are not drowned by filler).

Buffer states train ONLY the controller MLP (inputs are detached
constants; gradients flow through layer.controller, not the stack).
The rollout is no-grad, free-running (teacher off), and runs after
the training step's logging so it never clobbers the step's own
diagnostics.

Mandatory diagnostics (spec): disagreement rate (fraction of induced
states where the controller argmax != gold) per 200-step window;
probe act loss per 200 steps (70's fixed probe batch, seed 777001);
buffer phase shares at end of training (output share >= 20%).

Gate bars (BOTH seeds): rcopy >= 90% AND pop >= 10% AND depth >=
2.0 AND probe act loss <= 0.30 AND gold split output pop >= 40%.
Disagreement must be NON-TRIVIAL (>5%) at step 600-800, or DAgger
is vacuous (KILLED on its own diagnosis).

Smoke: gate smoke, 200 steps, DAgger on with rollouts from step 0
(the smoke is 200 steps; the headline starts aggregation at 600).
Criteria: finite loss, rcopy > 6.3%, buffer non-empty after the
first rollout, disagreement HIGH (~50%+ — if ~0 the rollout is
recording gold states, not induced states: stop and fix).

Usage:
  python3 train_comp80.py --steps 200     (gate smoke)
  python3 train_comp80.py --steps 2000    (gate headline, seed 0)
  python3 train_comp80.py --steps 2000 --seed 1   (seed-1 gate)

Writes ../results/torch-comp80-gate-rcopy[-sN][-seedN].json.
Checkpoints (local only) live in ../checkpoints/comp80-gate[-seedN].pt,
saved only on a gate pass.
"""
import argparse
import json
import math
import time
from collections import deque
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
    path = CKPT / f"comp80-gate{'-seed' + str(seed) if seed else ''}.pt"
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



# DAgger (candidate 80, spec): fixed probe batch + FIFO buffer.
PROBE_BATCH = 64
PROBE_SEED = 777001  # fixed probe rows; never trained on (same as 70)
ROLLOUT_SEED = 777000  # rollout rows; distinct from train/eval seeds
BUFFER_CAP_PER_LAYER = 10000  # pairs; 20k total across both layers
BUFFER_SAMPLE = 1024  # buffer pairs per layer per step (512 output + 512 other)


def _probe_act_loss(model, stack_layers, tau, gold, batch=PROBE_BATCH):
    """Gold-action CE of the controller on the fixed probe batch
    (70's probe, verbatim). Eval-only: no grads, model restored
    to train mode. Mean CE over both stack layers."""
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
            cl = l.last_ctrl_logits  # (B,T,3)
            total += float(F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1)))
    if was_training:
        model.train()
    return total / len(stack_layers)


def _phase_of(t, T):
    """Phase index for a position: 0 input (0-15), 1 filler (16-48),
    2 output (49-63). Matches the gold schedule (pop starts 49)."""
    if t < 16:
        return 0
    if t < T - 15:
        return 1
    return 2


class _Buffer:
    """FIFO replay buffer of induced (controller input, gold action)
    pairs, one per stack layer. Chunks are appended per rollout;
    the oldest chunks drop when the cap is exceeded."""

    def __init__(self, cap=BUFFER_CAP_PER_LAYER):
        self.cap = cap
        self.chunks = deque()
        self.n = 0

    def append(self, inputs, gold, phase):
        """inputs (N,82) float, gold (N,) long, phase (N,) long."""
        self.chunks.append((inputs.detach().clone(),
                            gold.detach().clone(),
                            phase.detach().clone()))
        self.n += int(gold.shape[0])
        while self.n > self.cap and self.chunks:
            old = self.chunks.popleft()
            self.n -= int(old[1].shape[0])

    def __len__(self):
        return self.n

    def cat(self):
        """All pairs as three stacked tensors (or None if empty)."""
        if not self.chunks:
            return None
        ins = torch.cat([c[0] for c in self.chunks], dim=0)
        gd = torch.cat([c[1] for c in self.chunks], dim=0)
        ph = torch.cat([c[2] for c in self.chunks], dim=0)
        return ins, gd, ph

    def sample(self, n=BUFFER_SAMPLE, gen=None):
        """n pairs, 50/50 by phase: half output-window (phase 2),
        half other (phases 0+1). Returns (inputs, gold) or None."""
        cat = self.cat()
        if cat is None:
            return None
        ins, gd, ph = cat
        half = n // 2
        out_idx = (ph == 2).nonzero(as_tuple=True)[0]
        oth_idx = (ph != 2).nonzero(as_tuple=True)[0]
        def _pick(idx, k):
            if len(idx) == 0:
                return None
            if len(idx) >= k:
                return idx[torch.randperm(len(idx), generator=gen)[:k]]
            return idx[torch.randint(len(idx), (k,), generator=gen)]
        o = _pick(out_idx, half)
        t = _pick(oth_idx, n - half)
        parts = [p for p in (o, t) if p is not None]
        if not parts:
            return None
        idx = torch.cat(parts)
        return ins[idx], gd[idx]

    def phase_shares(self):
        """Fraction of buffered pairs in each phase (input/filler/output)."""
        cat = self.cat()
        if cat is None:
            return {"input": 0.0, "filler": 0.0, "output": 0.0}
        _, _, ph = cat
        n = float(ph.shape[0])
        return {"input": float((ph == 0).sum()) / n,
                "filler": float((ph == 1).sum()) / n,
                "output": float((ph == 2).sum()) / n}

    def state(self):
        """Checkpoint-able state: stacked tensors per layer."""
        cat = self.cat()
        if cat is None:
            return None
        ins, gd, ph = cat
        return {"inputs": ins, "gold": gd, "phase": ph}

    def restore(self, state):
        self.chunks.clear()
        self.n = 0
        if state is not None:
            self.append(state["inputs"], state["gold"], state["phase"])


def _rollout(model, stack_layers, step, batch, gold, buffers):
    """One free-running rollout (no grad): run the current controller
    on a fresh rcopy batch with teacher forcing OFF, capture each
    layer's controller inputs (its OWN induced states), and append
    (input, gold, phase) to that layer's buffer. Returns the mean
    disagreement rate (argmax action != gold) over both layers."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x, y, mask = get_batch("rcopy", batch, seed=ROLLOUT_SEED + step)
        for l in stack_layers:
            l.set_tau(0.1)
            l.teacher_gold = None
            l.teacher_p = 0.0
        _ = model(x, "rcopy")
        B, T = x.shape  # x is (B,T) token indices
        phase = torch.tensor([_phase_of(t, T) for t in range(T)],
                             dtype=torch.long)
        phase = phase.unsqueeze(0).expand(B, T).reshape(-1)
        gold_flat = gold.reshape(-1)
        disagreements = []
        for li, l in enumerate(stack_layers):
            inputs = l.last_ctrl_inputs.reshape(-1, l.last_ctrl_inputs.shape[-1])
            logits = l.last_ctrl_logits.reshape(-1, 3)
            pred = logits.argmax(dim=-1)
            disagreements.append(
                float((pred != gold_flat).float().mean()))
            buffers[li].append(inputs, gold_flat, phase)
    if was_training:
        model.train()
    return float(sum(disagreements) / len(disagreements))


def _train_gate(model, steps, batch, lr, seed, resume=False,
                ckpt_interval=500):
    """rcopy-only gate training (63 stage-1 protocol verbatim),
    plus 68's mechanisms: teacher forcing (p_tf 1.0 -> 0 over
    steps 0-600), aux action CE (w_act cosine 1.0 -> 0 over steps
    0-1200), entropy floor 0.5 * max(0, 0.5 - H) while tau > 0.5.
    Plus the entropy trajectory the spec mandates: layer-0 action
    entropy sampled every 200 steps.
    Plus 80's DAgger loop: from step 600 (step 0 in a 200-step
    smoke), every 200 steps a free-running rollout appends induced
    (controller input, gold action) pairs to the per-layer FIFO
    buffer, and the aux action CE is computed on a 50/50 mix of
    gold-trajectory states and buffer states (buffer sampled 50/50
    by phase)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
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
    # 80 DAgger state: one FIFO buffer per stack layer, disagreement
    # rate and probe act loss per 200-step window. Rollouts start at
    # step 600 in a headline (step 0 in a 200-step smoke, which
    # would otherwise never reach 600).
    buffers = [_Buffer(), _Buffer()]
    disagreement_traj = {}
    probe_traj = {}
    rollout_start = 0 if steps == 200 else 600
    buffer_used_steps = 0
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh.
    # tau / p_tf / w_act are pure functions of step, so continuing
    # the loop from step+1 rebuilds them; the cosine schedule is
    # rebuilt the same way (last_epoch set to S+1; the loaded lr
    # is already the post-step-S value).
    prefix = f"comp80-gate{'-seed' + str(seed) if seed else ''}"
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
            disagreement_traj = {k: float(v) for k, v in
                                 extra.get("disagreement_traj", {}).items()}
            probe_traj = {k: float(v) for k, v in
                          extra.get("probe_traj", {}).items()}
            buffer_used_steps = int(extra.get("buffer_used_steps", 0))
            for li in range(2):
                buffers[li].restore(extra.get(f"buffer_l{li}"))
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
        # (b) aux action CE, both stack layers: 68's gold-trajectory
        # term, mixed 50/50 with the DAgger buffer term (induced
        # states, sampled 50/50 by phase) once the buffer is live.
        # Buffer inputs are detached constants: the buffer term
        # trains ONLY the controller MLP, never the stack.
        l_act = torch.zeros((), dtype=logits.dtype)
        h_mean = torch.zeros((), dtype=logits.dtype)
        for l in stack_layers:
            cl = l.last_ctrl_logits  # (B,T,3), differentiable
            l_act = l_act + F.cross_entropy(
                (cl / tau).reshape(-1, 3), gold.reshape(-1))
            h_mean = h_mean + _ctrl_entropy(cl, tau)
        l_act = l_act / len(stack_layers)
        h_mean = h_mean / len(stack_layers)
        l_act_buf = None
        if step >= rollout_start and any(len(b) > 0 for b in buffers):
            buf_terms = []
            for li, l in enumerate(stack_layers):
                smp = buffers[li].sample()
                if smp is None:
                    continue
                ins, gd = smp
                buf_logits = l.controller(ins)[:, :3]
                buf_terms.append(F.cross_entropy(
                    buf_logits / tau, gd))
            if buf_terms:
                l_act_buf = sum(buf_terms) / len(buf_terms)
                l_act = 0.5 * l_act + 0.5 * l_act_buf
                buffer_used_steps += 1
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
                   "disagreement_traj": disagreement_traj,
                   "probe_traj": probe_traj,
                   "buffer_used_steps": buffer_used_steps,
                   "buffer_l0": buffers[0].state(),
                   "buffer_l1": buffers[1].state(),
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
            # 80 diagnostics, end of step (after logging: the probe
            # and rollout forwards must not clobber this step's own
            # diagnostics, and the next training step overwrites
            # last_ctrl_logits before it is read again).
            probe_traj[str(step)] = round(
                _probe_act_loss(model, stack_layers, tau, gold), 4)
            if step >= rollout_start:
                disagreement_traj[str(step)] = round(
                    _rollout(model, stack_layers, step, batch, gold,
                             buffers), 4)
                print(f"step {step} probe_act {probe_traj[str(step)]:.3f} "
                      f"disagree {disagreement_traj[str(step)]:.3f} "
                      f"buf {len(buffers[0])}+{len(buffers[1])}",
                      flush=True)
    entropy_traj[str(steps)] = round(stack_layers[0].last_action_entropy, 4)
    # Final probe (the gate bar reads probe_traj[str(steps)]): the loop
    # ends at steps-1, so the last in-loop probe is at steps-200.
    probe_traj[str(steps)] = round(
        _probe_act_loss(model, stack_layers, 0.1, gold), 4)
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
    dagger = {
        "disagreement_traj": disagreement_traj,
        "probe_traj": probe_traj,
        "buffer_size": [len(buffers[0]), len(buffers[1])],
        "buffer_phase_shares": [buffers[0].phase_shares(),
                                buffers[1].phase_shares()],
        "buffer_used_steps": buffer_used_steps,
    }
    return (task_losses, frozen_max, time.time() - t0, entropy_traj,
            stats, resumed_from, dagger)


def _write(path, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


def run_gate(steps, batch, lr, seed, resume=False, ckpt_interval=500):
    model = _fresh_model(seed)
    _set_trainable(model, "rcopy")
    (losses, frozen_max, secs, entropy_traj, stats,
     resumed_from, dagger) = _train_gate(model, steps, batch, lr, seed,
                                         resume=resume,
                                         ckpt_interval=ckpt_interval)
    result = {
        "model": "comp80", "candidate": 80, "stage": "gate",
        "dagger": "DAgger free-running supervision (Ross et al. 2011)",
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
    result.update(dagger)
    rcopy_pct = acc * 100
    probe_final = dagger["probe_traj"].get(str(steps))
    result["gate_bar"] = (
        "PASS" if (rcopy_pct >= 90.0 and result["stack_pop_rate"] * 100 >= 10.0
                   and result["mean_stack_depth"] >= 2.0
                   and probe_final is not None and probe_final <= 0.30
                   and result["gold_output_pop_rate"] >= 0.40) else "FAIL")
    result["gate_legs"] = {
        "rcopy_ge_90": bool(rcopy_pct >= 90.0),
        "pop_ge_10": bool(result["stack_pop_rate"] * 100 >= 10.0),
        "depth_ge_2": bool(result["mean_stack_depth"] >= 2.0),
        "probe_le_0.30": bool(probe_final is not None and probe_final <= 0.30),
        "gold_output_pop_ge_0.40": bool(result["gold_output_pop_rate"] >= 0.40),
    }
    # Disagreement must be non-trivial (>5%) at step 600-800, or
    # DAgger is vacuous (KILLED on its own diagnosis, per spec).
    dis68 = [dagger["disagreement_traj"].get(str(k)) for k in (600, 800)]
    dis68 = [v for v in dis68 if v is not None]
    result["disagreement_600_800"] = (
        float(sum(dis68) / len(dis68)) if dis68 else None)
    result["disagreement_nontrivial"] = bool(
        result["disagreement_600_800"] is not None
        and result["disagreement_600_800"] > 0.05)
    # Buffer phase shares: output share must be >= 20% (spec).
    shares = dagger["buffer_phase_shares"]
    result["buffer_output_share"] = float(
        sum(sh["output"] for sh in shares) / len(shares)) if shares else 0.0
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
        ent200 = entropy_traj.get("200")
        dis0 = dagger["disagreement_traj"].get("0")
        buf_total = sum(dagger["buffer_size"])
        ok = (math.isfinite(result["final_train_loss_rcopy"])
              and acc > 0.063 and result["stack_pop_rate"] > 0.006
              and buf_total > 0 and dis0 is not None and dis0 > 0.05)
        result["smoke_pass"] = bool(ok)
        result["smoke_rcopy_gt_6.3pct"] = bool(acc > 0.063)
        result["smoke_pop_gt_0.6pct"] = bool(result["stack_pop_rate"] > 0.006)
        result["smoke_entropy_at_200_ge_0.5"] = bool(
            ent200 is not None and ent200 >= 0.5)
        result["smoke_entropy_at_200"] = ent200
        result["smoke_buffer_nonempty"] = bool(buf_total > 0)
        result["smoke_buffer_size"] = buf_total
        result["smoke_disagreement_at_0"] = dis0
        result["smoke_disagreement_high"] = bool(
            dis0 is not None and dis0 > 0.05)
    if steps == 2000 and result["gate_bar"] == "PASS":
        _save_ckpt(model, seed)
        result["checkpoint"] = (
            f"checkpoints/comp80-gate{'-seed' + str(seed) if seed else ''}.pt"
            " (local only)")
    suffix = ""
    if steps != 2000:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    return _write(RESULTS / f"torch-comp80-gate-rcopy{suffix}.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run_gate(args.steps, args.batch, args.lr, args.seed,
             resume=args.resume, ckpt_interval=args.ckpt_interval)
