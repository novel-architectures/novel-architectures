"""Hard Top-1 Read layer — candidate 75.

52/53's sparse Hopfield read (load58.TwoHopReadLayer, hop 1)
unchanged for the ranking; the READ emits the single argmax
value instead of the weighted mean of the top-k values, trained
with a straight-through estimator: forward uses the hard argmax
value, backward routes gradient through the soft softmax weights
(value_hard + (value_soft - value_soft.detach())). No residual
soft mean is mixed back in (67's residual by another name is
explicitly excluded): the head sees ONLY the selected value.
The straight-through gradient uses the SAME scores as the
forward selection, softmax(scores / tau) with tau = 1 (the
temperature the soft read already uses — no anneal).

New parameters: zero. The selection is a function of the
existing scores.

Hard selection applies at hop 1 only (hops=1 in the trainer).
last_top1 is the argmax of the soft weights in both modes, so
the hit-rate diagnostic measures the ranking identically for
hard and soft; accuracy measures the conversion.
last_hard_agreement: fraction of positions where the soft read's
top weight is already > 0.5 (the soft read nearly one-hot, so
hard and soft should agree there).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HardReadLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=8,
                 max_pos=256, beta_init=1.0, beta_fixed=None,
                 alpha_init=0.5, hops=1, hard=True):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.hops = hops
        self.hard = hard
        self.eval_hops = None  # eval-time override: 1 = answer from hop 1
        self.ablate_read = False
        # hop_proj is kept (unused at hops=1) so the parameter
        # draw order — and therefore the seed-0 init — is identical
        # to the 58 hops=1 control this candidate is measured
        # against. Zero new parameters: nothing here is new.
        self.hop_proj = nn.Linear(val_dim, key_dim, bias=False)
        if val_dim == key_dim:
            with torch.no_grad():
                self.hop_proj.weight.copy_(torch.eye(key_dim))
        self.dense = False
        # ONE key projection, shared by write key and query (tied).
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.value_proj = nn.Linear(d, val_dim, bias=False)
        self.pos_emb = nn.Embedding(max_pos, val_dim)
        self.read_proj = nn.Linear(val_dim, d, bias=False)
        # beta > 0 via softplus parametrisation; init ~ beta_init.
        raw = math.log(math.exp(beta_init) - 1.0) if beta_init > 0 else -5.0
        self.beta_raw = nn.Parameter(torch.tensor(float(raw)))
        self.beta_fixed = beta_fixed
        # alpha >= 0 via softplus; init ~ alpha_init.
        a_raw = (math.log(math.exp(alpha_init) - 1.0)
                 if alpha_init > 0 else -5.0)
        self.alpha_raw = nn.Parameter(torch.tensor(float(a_raw)))
        self.last_support = 0.0
        self.last_read_entropy = 0.0
        self.last_hard_agreement = 0.0
        self.last_top1 = None
        self.last_top1_hop1 = None
        self.last_top1_hop2 = None
        self.last_key_spread = 0.0
        self.last_beta = beta_init
        self.last_alpha = alpha_init
        self.last_beta_eff_mean = beta_init
        self._scores = []
        self._scores_hop1 = []
        self._scores_hop2 = []

    @property
    def beta(self):
        if self.beta_fixed is not None:
            return float(self.beta_fixed)
        return float(F.softplus(self.beta_raw).detach())

    @property
    def alpha(self):
        return float(F.softplus(self.alpha_raw).detach())

    def set_ablate(self, read=False):
        self.ablate_read = read

    def set_hard(self, hard=True):
        self.hard = hard

    def set_dense(self, dense=False):
        self.dense = dense

    def set_top_k(self, k):
        self.top_k = k

    def set_eval_hops(self, h):
        self.eval_hops = h

    def _key_spread(self, X):
        """Mean pairwise cosine similarity of stored keys. Returns
        0.0 when fewer than 2 patterns are stored."""
        B, N, _ = X.shape
        if N < 2:
            return 0.0
        Xn = X / X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.einsum("bik,bjk->bij", Xn, Xn)
        idx = torch.arange(N, device=X.device)
        pair = (idx.unsqueeze(0) < idx.unsqueeze(1)).unsqueeze(0)
        # Per-batch pair count, then mean over batch (lsh.py's
        # definition): dividing a batch-summed similarity by a
        # single-batch pair count inflates the result by B.
        n = pair.sum(dim=(1, 2)).clamp(min=1)
        return float((sim * pair).sum(dim=(1, 2)).div(n).mean().detach())

    def forward(self, x):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        beta = (self.beta_fixed if self.beta_fixed is not None
                else F.softplus(self.beta_raw))
        alpha = F.softplus(self.alpha_raw)
        X = torch.zeros(B, 0, self.key_dim, device=device, dtype=dtype)
        V = torch.zeros(B, 0, self.val_dim, device=device, dtype=dtype)
        pos = torch.arange(T, device=device)
        outs = []
        top1s = []
        top1s_h1 = []
        top1s_h2 = []
        eff_hops = self.eval_hops if self.eval_hops is not None else self.hops
        ent_sum, support_sum, beta_eff_sum = 0.0, 0.0, 0.0
        agree_sum = 0.0
        scores_list = []
        scores_list_h1 = []
        scores_list_h2 = []
        prev_xt = torch.zeros(B, self.d, device=device, dtype=dtype)
        for t in range(T):
            xt = x[:, t]
            # Write key binds the PREVIOUS token's state (the key
            # token) to the current token's value — see the
            # correction note in the module docstring.
            k_t = self.key_proj(prev_xt)
            q_t = self.key_proj(xt)
            v_t = self.value_proj(xt) + self.pos_emb(pos[t])
            X = torch.cat([X, k_t.unsqueeze(1)], dim=1)
            V = torch.cat([V, v_t.unsqueeze(1)], dim=1)
            # --- Load-adaptive temperature: sharpen with log-load.
            # N = t+1 patterns stored; at N=1 beta_eff == beta.
            N = X.shape[1]
            beta_eff = beta * (1.0 + alpha * math.log2(N))
            # --- Sparse Hopfield read: top-k + renormalise ---
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
                top1s.append(torch.zeros(B, dtype=torch.long, device=device))
                top1s_h1.append(torch.zeros(B, dtype=torch.long, device=device))
                top1s_h2.append(torch.zeros(B, dtype=torch.long, device=device))
                scores_list.append(None)
                scores_list_h1.append(None)
                scores_list_h2.append(None)
            else:
                scores = torch.einsum("bnk,bk->bn", X, q_t) * beta_eff
                scores_list.append(scores)
                scores_list_h1.append(scores)
                if self.dense or N <= self.top_k:
                    weights = torch.softmax(scores, dim=-1)
                else:
                    top_vals, top_idx = torch.topk(scores, self.top_k, dim=-1)
                    top_w = torch.softmax(top_vals, dim=-1)
                    weights = torch.zeros_like(scores)
                    weights.scatter_(1, top_idx, top_w)
                with torch.no_grad():
                    top1s.append(weights.argmax(dim=-1))
                    top1s_h1.append(weights.argmax(dim=-1))
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float((weights > 0).float().sum(-1).mean())
                    beta_eff_sum += float(beta_eff.detach())
                    agree_sum += float(
                        (weights.max(dim=-1).values > 0.5).float().mean())
                read_soft = torch.einsum("bn,bnv->bv", weights, V)
                if self.hard:
                    # Hard top-1 read with a straight-through
                    # estimator: forward the argmax value, backward
                    # the soft mean's gradient. The head sees ONLY
                    # the selected value — no soft mean mixed back.
                    # value_hard is DETACHED: backward is soft-only
                    # (spec gloss "forward hard, backward soft") —
                    # the literal formula without the detach would
                    # leak an extra full-strength gradient into the
                    # selected value.
                    top1 = weights.argmax(dim=-1)  # (B,)
                    read_hard = V[torch.arange(B, device=device), top1]
                    read = (read_hard.detach()
                            + (read_soft - read_soft.detach()))
                else:
                    read = read_soft
                scores_list_h2.append(None)
                with torch.no_grad():
                    top1s_h2.append(top1s_h1[-1])
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
        self.last_hard_agreement = agree_sum / n
        self.last_top1 = torch.stack(top1s, dim=1)
        self.last_top1_hop1 = torch.stack(top1s_h1, dim=1)
        self.last_top1_hop2 = torch.stack(top1s_h2, dim=1)
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        self.last_alpha = float(alpha.detach())
        self.last_beta_eff_mean = beta_eff_sum / n
        self._scores = scores_list
        self._scores_hop1 = scores_list_h1
        self._scores_hop2 = scores_list_h2
        return torch.stack(outs, dim=1)
