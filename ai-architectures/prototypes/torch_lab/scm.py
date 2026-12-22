"""Stack + Counter Machine layer (candidate 36).

The model gets the machinery of a pushdown automaton instead of
faking it with attention: an explicit LIFO stack of vectors plus
two scalar counters. At each step a tiny controller decides
push / pop / no-op, what to push, and whether to increment,
decrement, or reset each counter. Reading is peeking at the top
of the stack, not attending over the past.

Parity becomes "flip the counter each time you see a 1" — a single
scalar doing exactly the job. The counter is read through a
periodic feature (sin(pi*c1), cos(pi*c1)) so small drift does not
flip the answer: cos(pi*c1) = (-1)^c1 is the parity, sin(pi*c1)
is ~0 at integers and measures drift off integer.

Push/pop is a convex combination of three shifted stacks, so the
whole thing is differentiable:
  S <- a_push * pushed + a_pop * popped + a_noop * S
with (a_push, a_pop, a_noop) = softmax(controller logits / tau).
Tau anneals 1.0 -> 0.1 over training (set_tau); eval uses tau=0.1,
nearly hard. If the controller hedges (all three ~1/3), the stack
is a blurry queue — the action-entropy diagnostic kills it.

Ablations (eval-time, same weights — the honest test of whether
the trained model actually uses the machinery):
  ablate_stack: the stack read is replaced by zeros (counters kept).
  ablate_counters: counters are frozen at zero (stack kept).
If either barely moves parity, that piece was decoration.

Diagnostics (read after a forward pass):
  last_action_entropy — mean entropy of the push/pop/no-op
      softmax in nats (max ln 3 = 1.099). Dropping = committing.
  last_push_rate / last_pop_rate / last_noop_rate — mean action
      probabilities over the batch/sequence.
  last_mean_depth — mean soft stack depth at the end of the
      sequence (depth += a_push - a_pop, clamped >= 0).
  last_c1_traj — mean c1 per timestep (length T list) from the
      last forward pass: on a parity sequence this should flip
      by ~1 at each 1-token if the counter is really counting.
  last_final_c1 — mean |c1| at the end of the sequence.
  last_c2 — (B,T) differentiable c2 per step (added 2026-11-16 for
      candidate 38: the bottleneck head reads c2 alongside c1).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCMLayer(nn.Module):
    def __init__(self, d, max_depth=32, n_counters=2, push_dim=16, tau=1.0,
                 ctrl_hidden=32, lattice_dim=0):
        super().__init__()
        self.d = d
        self.max_depth = max_depth
        self.n_counters = n_counters
        self.push_dim = push_dim
        self.ctrl_hidden = ctrl_hidden
        self.tau = tau
        self.ablate_stack = False
        self.ablate_counters = False
        # Controller: [x_t, top-of-stack, counters] -> action logits
        # (push/pop/noop) + per-counter dc (tanh) + reset gate (sigmoid).
        # ctrl_hidden is 32 in 85 (candidate 99 scales it with d).
        self.controller = nn.Sequential(
            nn.Linear(d + push_dim + n_counters, ctrl_hidden), nn.Tanh(),
            nn.Linear(ctrl_hidden, 3 + n_counters * 2))
        # Candidate 101 (Matrix 31): lattice conditions the
        # controller — controller_lat(z_t) added to the first
        # controller layer's output, pre-Tanh, exactly equivalent
        # to concatenating z to the controller input. Drawn by
        # init_lattice(), AFTER all base construction, so the base
        # weights at the same seed are unchanged. lattice_dim=0
        # builds no extra params.
        self.lattice_dim = lattice_dim
        # Start slightly biased to no-op so the stack does not churn
        # before the controller has learned anything.
        with torch.no_grad():
            self.controller[2].bias[2] = 0.5
        self.push_proj = nn.Linear(d, push_dim, bias=False)
        # Read: top-of-stack + sin(pi*c1) + cos(pi*c1) + c2.
        self.read_proj = nn.Linear(push_dim + 3, d, bias=False)
        self.last_action_entropy = 0.0
        self.last_push_rate = 0.0
        self.last_pop_rate = 0.0
        self.last_noop_rate = 0.0
        self.last_mean_depth = 0.0
        self.last_actions = []  # (T,3) [push, pop, noop] batch-mean per step (66 diagnostic, no behavior change)
        self.last_c1_traj = []
        self.last_final_c1 = 0.0
        self.last_c1 = None  # (B,T) differentiable c1 per step, for aux loss
        self.last_c2 = None  # (B,T) differentiable c2 per step (candidate 38)
        self.last_top_read_traj = []  # (B, push_dim) top-of-stack per step (83 probe, no-grad diagnostic, no behavior change)
        self.last_ctrl_inputs = []  # (B, d+push_dim+n_counters) controller inputs per step (80 DAgger, detached diagnostic, no behavior change)
        # Candidate 68 (teacher-forced stack): the trainer may set
        # teacher_gold (LongTensor (B,T): 0=push, 1=pop, 2=noop) and
        # teacher_p (probability a position's stack update uses the
        # gold action instead of the controller's soft action).
        # When teacher_gold is None the layer behaves exactly as
        # before. last_ctrl_logits is the stacked (B,T,3) controller
        # logits (differentiable) for the aux action CE; the
        # entropy/push/pop diagnostics always describe the
        # CONTROLLER's own distribution, never the forced actions.
        # Candidate 79 (hard stack): the trainer may set hard_stack;
        # when True AND the teacher-forcing anneal has ended
        # (teacher_p == 0), the stack update uses the ARGMAX action
        # only (hard one-hot, detached — no straight-through; the
        # controller learns via the aux action CE). Before the anneal
        # ends, gold actions override as in 68 and soft acts apply
        # elsewhere. When hard_stack is False/absent the layer behaves
        # exactly as before.
        self.hard_stack = False
        self.teacher_gold = None
        self.teacher_p = 0.0
        self.last_ctrl_logits = None
        self.last_tf_rate = 0.0

    def init_lattice(self):
        """Draw the lattice tap projection (candidate 101)."""
        # bias=False: the tap must be pure conditioning — with a
        # bias, zeroing the lattice at eval would still add a
        # constant to the controller, so the lattice-zero ablation
        # would not reproduce the flag-off model.
        if self.lattice_dim and not hasattr(self, "controller_lat"):
            self.controller_lat = nn.Linear(self.lattice_dim,
                                            self.ctrl_hidden, bias=False)

    def set_tau(self, tau):
        self.tau = tau

    def set_ablate(self, stack=False, counters=False):
        self.ablate_stack = stack
        self.ablate_counters = counters

    def forward(self, x, lattice_z=None):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        self.last_top_read_traj = []
        self.last_ctrl_inputs = []
        S = torch.zeros(B, self.max_depth, self.push_dim,
                        device=device, dtype=dtype)
        counters = torch.zeros(B, self.n_counters, device=device, dtype=dtype)
        depth = torch.zeros(B, device=device, dtype=dtype)
        outs = []
        ent_sum, push_sum, pop_sum, noop_sum = 0.0, 0.0, 0.0, 0.0
        c1_traj = []
        actions_traj = []
        c1_steps = []
        c2_steps = []
        logits_steps = []
        tf_forced = 0
        tf_total = 0
        for t in range(T):
            xt = x[:, t]
            top = S[:, 0]
            ctrl_in = torch.cat([xt, top, counters], dim=-1)
            self.last_ctrl_inputs.append(ctrl_in.detach().clone())
            if lattice_z is not None and hasattr(self, "controller_lat"):
                # Candidate 101 tap: lattice conditions the
                # controller (pre-Tanh, concat-equivalent).
                h1 = torch.tanh(self.controller[0](ctrl_in)
                                + self.controller_lat(lattice_z[:, t]))
                ctrl = self.controller[2](h1)
            else:
                ctrl = self.controller(ctrl_in)
            logits_steps.append(ctrl[:, :3])
            acts = F.softmax(ctrl[:, :3] / self.tau, dim=-1)
            # Candidate 68: with probability teacher_p this position's
            # stack update uses the gold action (hard one-hot) instead
            # of the controller's soft action. The controller still
            # outputs its distribution (and gets gradients via the aux
            # action CE in the trainer); only the stack update is
            # replaced. Diagnostics below stay on `acts`.
            acts_eff = acts
            if self.teacher_gold is not None and self.teacher_p > 0.0:
                m = torch.rand(B, device=device) < self.teacher_p
                if bool(m.any()):
                    onehot = F.one_hot(self.teacher_gold[:, t],
                                       num_classes=3).to(dtype)
                    acts_eff = torch.where(m.unsqueeze(-1), onehot, acts)
                    tf_forced += int(m.sum())
                tf_total += B
            elif getattr(self, "hard_stack", False):
                # Candidate 79: hard execution — the argmax action
                # only, as a detached one-hot (no straight-through).
                # a_push/a_pop/a_noop below are then 0/1 fractions,
                # so pop rate / depth become clean counts.
                acts_eff = F.one_hot(
                    acts.argmax(dim=-1), num_classes=3).to(dtype)
            a_push, a_pop, a_noop = acts_eff[:, 0], acts_eff[:, 1], acts_eff[:, 2]
            dc = torch.tanh(ctrl[:, 3:3 + self.n_counters])
            reset = torch.sigmoid(ctrl[:, 3 + self.n_counters:])
            push_vec = self.push_proj(xt)
            # Soft push: shift down, insert at top. Soft pop: shift up.
            pushed = torch.cat([push_vec.unsqueeze(1), S[:, :-1]], dim=1)
            popped = torch.cat([S[:, 1:], torch.zeros_like(S[:, :1])], dim=1)
            S = (a_push.unsqueeze(-1).unsqueeze(-1) * pushed
                 + a_pop.unsqueeze(-1).unsqueeze(-1) * popped
                 + a_noop.unsqueeze(-1).unsqueeze(-1) * S)
            depth = (depth + a_push - a_pop).clamp(min=0.0)
            if self.ablate_counters:
                counters = torch.zeros_like(counters)
            else:
                counters = (1 - reset) * counters + dc
            top_read = torch.zeros_like(S[:, 0]) if self.ablate_stack else S[:, 0]
            self.last_top_read_traj.append(top_read.detach().clone())
            c1 = counters[:, 0]
            feats = torch.cat([
                top_read,
                torch.sin(math.pi * c1).unsqueeze(-1),
                torch.cos(math.pi * c1).unsqueeze(-1),
                counters[:, 1].unsqueeze(-1),
            ], dim=-1)
            outs.append(self.read_proj(feats))
            c1_steps.append(counters[:, 0])
            c2_steps.append(counters[:, 1])
            with torch.no_grad():
                ent_sum += float((-(acts * acts.clamp(min=1e-9).log()).sum(-1)).mean())
                push_sum += float(a_push.mean())
                pop_sum += float(a_pop.mean())
                noop_sum += float(a_noop.mean())
                c1_traj.append(float(c1.mean()))
                actions_traj.append((float(a_push.mean()),
                                     float(a_pop.mean()),
                                     float(a_noop.mean())))
        n = float(T)
        self.last_action_entropy = ent_sum / n
        self.last_push_rate = push_sum / n
        self.last_pop_rate = pop_sum / n
        self.last_noop_rate = noop_sum / n
        self.last_mean_depth = float(depth.mean().detach())
        self.last_c1_traj = c1_traj
        self.last_actions = actions_traj
        self.last_final_c1 = float(abs(c1_traj[-1])) if c1_traj else 0.0
        self.last_c1 = torch.stack(c1_steps, dim=1)  # (B,T), differentiable
        self.last_c2 = torch.stack(c2_steps, dim=1)  # (B,T), differentiable
        self.last_ctrl_logits = torch.stack(logits_steps, dim=1)
        self.last_ctrl_inputs = torch.stack(self.last_ctrl_inputs, dim=1)
        self.last_tf_rate = (tf_forced / tf_total) if tf_total else 0.0
        return torch.stack(outs, dim=1)

