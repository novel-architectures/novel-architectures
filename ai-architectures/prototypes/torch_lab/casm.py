"""Content-Addressed Stack Memory layer (candidate 39).

Candidate 36 proved exactly one real thing about the stack: it
reverses (rcopy 99.1% vs flat transformer 71.1%). But it cannot
retrieve by content: MQAR was 10.5%, because the stack's only read
is the top item, and the answer to a key-value query is almost
never sitting on top.

This layer keeps 36's stack EXACTLY as it is for writes — the same
soft push / pop / no-op controller, same depth, same tau anneal —
and changes ONLY the read. Each pushed item now carries a key
alongside its value (key = linear projection of the input token
embedding, value = the stack item as in 36). At read time the
controller emits a query (linear projection of the controller
input state) and the read is a soft match over the stack:
scores = softmax(q . k_i / sqrt(d_k)) over items currently in
the stack, read = weighted sum of values. Nothing is removed
(variant 1, soft read). Counters are dropped on purpose (36
showed counter and stack are separable; 38 showed the counter
does not emerge without supervision).

Occupancy: a soft presence vector O per slot is carried through
the same push/pop shifts as the stacks, so the read is restricted
to what is actually in the stack. The softmax weights are
multiplied by O and renormalised; an empty stack reads zero.
(Empty-slot keys are zero vectors, so without the occupancy mask
q . 0 = 0 would give them softmax weight — the mask is load-
bearing, not cosmetic.)

Ablations (eval-time, same weights — the honest test of whether
the trained model actually uses the addressing):
  ablate_content: the read is forced to top-only (36's read).
      If MQAR stays solved, the addressing was not doing the
      retrieving — kill the mechanism claim.
  ablate_stack: the stack read is replaced by zeros. If MQAR
      stays solved, the stack was decoration — kill it.

Diagnostics (read after a forward pass):
  last_action_entropy — mean entropy of the push/pop/no-op
      softmax in nats (max ln 3 = 1.099). Dropping = committing.
  last_push_rate / last_pop_rate / last_noop_rate — mean action
      probabilities over the batch/sequence.
  last_mean_depth — mean soft stack depth at the end of the
      sequence (depth += a_push - a_pop, clamped >= 0).
  last_key_spread — mean pairwise cosine similarity of the keys
      stored in the stack, over occupied slots (occupancy > 0.5),
      averaged over batch and timesteps. Collapse > 0.9 means
      the addressing is dead (the same failure that killed 35).
  last_read_entropy — mean entropy of the read weights in nats
      (max ln 32 = 3.47). Low = the read is picking one item;
      near-max = the read is a blur over the whole stack.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CASLayer(nn.Module):
    def __init__(self, d, max_depth=32, key_dim=16, push_dim=16, tau=1.0):
        super().__init__()
        self.d = d
        self.max_depth = max_depth
        self.key_dim = key_dim
        self.push_dim = push_dim
        self.tau = tau
        self.ablate_stack = False
        self.ablate_content = False
        # Controller: [x_t, top-of-stack value] -> action logits
        # (push/pop/noop). Identical to 36's controller minus the
        # counter inputs/outputs — the writes are unchanged.
        self.controller = nn.Sequential(
            nn.Linear(d + push_dim, 32), nn.Tanh(),
            nn.Linear(32, 3))
        # Start slightly biased to no-op so the stack does not churn
        # before the controller has learned anything.
        with torch.no_grad():
            self.controller[2].bias[2] = 0.5
        self.push_proj = nn.Linear(d, push_dim, bias=False)
        # The read head (the only change vs 36): key per pushed item
        # and a query from the controller input state.
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.query_proj = nn.Linear(d + push_dim, key_dim, bias=False)
        self.read_proj = nn.Linear(push_dim, d, bias=False)
        self.last_action_entropy = 0.0
        self.last_push_rate = 0.0
        self.last_pop_rate = 0.0
        self.last_noop_rate = 0.0
        self.last_mean_depth = 0.0
        self.last_key_spread = 0.0
        self.last_read_entropy = 0.0

    def set_tau(self, tau):
        self.tau = tau

    def set_ablate(self, stack=False, content=False):
        self.ablate_stack = stack
        self.ablate_content = content

    def _key_spread(self, K, O):
        """Mean pairwise cosine similarity of keys in occupied
        slots (occupancy > 0.5), averaged over the batch. Returns
        None when fewer than 2 slots are occupied anywhere."""
        occ = O > 0.5  # (B, D)
        if int(occ.sum(dim=1).min()) < 2:
            return None
        Kn = K / K.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.einsum("bik,bjk->bij", Kn, Kn)  # (B, D, D)
        pair = occ.unsqueeze(1) & occ.unsqueeze(2)
        idx = torch.arange(K.size(1), device=K.device)
        pair = pair & (idx.unsqueeze(0) < idx.unsqueeze(1)).unsqueeze(0)
        n = pair.sum(dim=(1, 2)).clamp(min=1)
        return float((sim * pair).sum(dim=(1, 2)).div(n).mean().detach())

    def forward(self, x):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        S_val = torch.zeros(B, self.max_depth, self.push_dim,
                            device=device, dtype=dtype)
        S_key = torch.zeros(B, self.max_depth, self.key_dim,
                            device=device, dtype=dtype)
        O = torch.zeros(B, self.max_depth, device=device, dtype=dtype)
        depth = torch.zeros(B, device=device, dtype=dtype)
        outs = []
        ent_sum, push_sum, pop_sum, noop_sum = 0.0, 0.0, 0.0, 0.0
        read_ent_sum = 0.0
        spread_vals = []
        for t in range(T):
            xt = x[:, t]
            top = S_val[:, 0]
            ctrl_in = torch.cat([xt, top], dim=-1)
            ctrl = self.controller(ctrl_in)
            acts = F.softmax(ctrl / self.tau, dim=-1)
            a_push, a_pop, a_noop = acts[:, 0], acts[:, 1], acts[:, 2]
            push_vec = self.push_proj(xt)
            push_key = self.key_proj(xt)
            # Soft push: shift down, insert at top. Soft pop: shift up.
            # The same shifts apply to values, keys, and occupancy,
            # so the read always sees exactly what is in the stack.
            pushed_val = torch.cat([push_vec.unsqueeze(1), S_val[:, :-1]], dim=1)
            popped_val = torch.cat([S_val[:, 1:], torch.zeros_like(S_val[:, :1])], dim=1)
            pushed_key = torch.cat([push_key.unsqueeze(1), S_key[:, :-1]], dim=1)
            popped_key = torch.cat([S_key[:, 1:], torch.zeros_like(S_key[:, :1])], dim=1)
            pushed_occ = torch.cat([torch.ones_like(O[:, :1]), O[:, :-1]], dim=1)
            popped_occ = torch.cat([O[:, 1:], torch.zeros_like(O[:, :1])], dim=1)
            w_push = a_push.unsqueeze(-1)
            w_pop = a_pop.unsqueeze(-1)
            w_noop = a_noop.unsqueeze(-1)
            S_val = (w_push.unsqueeze(-1) * pushed_val
                     + w_pop.unsqueeze(-1) * popped_val
                     + w_noop.unsqueeze(-1) * S_val)
            S_key = (w_push.unsqueeze(-1) * pushed_key
                     + w_pop.unsqueeze(-1) * popped_key
                     + w_noop.unsqueeze(-1) * S_key)
            O = (w_push * pushed_occ + w_pop * popped_occ + w_noop * O)
            depth = (depth + a_push - a_pop).clamp(min=0.0)
            # --- content-addressed read (variant 1, soft read) ---
            if self.ablate_stack:
                read = torch.zeros(B, self.push_dim, device=device, dtype=dtype)
            elif self.ablate_content:
                # 36's read: top of stack only.
                read = S_val[:, 0]
            else:
                q = self.query_proj(ctrl_in) / math.sqrt(self.key_dim)
                scores = torch.einsum("bk,bdk->bd", q, S_key)
                weights = torch.softmax(scores, dim=-1) * O
                mass = weights.sum(dim=-1, keepdim=True)
                weights = weights / mass.clamp(min=1e-6)
                weights = weights * (mass > 1e-6).float()
                read = torch.einsum("bd,bdv->bv", weights, S_val)
                with torch.no_grad():
                    ent = -(weights.clamp(min=1e-9) * weights.clamp(min=1e-9).log()).sum(-1)
                    read_ent_sum += float(ent.mean())
            outs.append(self.read_proj(read))
            with torch.no_grad():
                ent_sum += float((-(acts * acts.clamp(min=1e-9).log()).sum(-1)).mean())
                push_sum += float(a_push.mean())
                pop_sum += float(a_pop.mean())
                noop_sum += float(a_noop.mean())
                sp = self._key_spread(S_key, O)
                if sp is not None:
                    spread_vals.append(sp)
        n = float(T)
        self.last_action_entropy = ent_sum / n
        self.last_push_rate = push_sum / n
        self.last_pop_rate = pop_sum / n
        self.last_noop_rate = noop_sum / n
        self.last_mean_depth = float(depth.mean().detach())
        self.last_read_entropy = read_ent_sum / n
        self.last_key_spread = (sum(spread_vals) / len(spread_vals)
                                if spread_vals else 0.0)
        return torch.stack(outs, dim=1)
