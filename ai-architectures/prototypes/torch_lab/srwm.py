"""Self-Referential Weight Matrix layer (candidate 34).

One weight matrix W is both the model and its memory. Per step, the
input produces k, v, q and a learning rate beta via learned
projections; W is updated with the delta rule
    W <- W + beta * outer(v - W k, k)
with k normalized to unit norm and beta sigmoid-gated to [0, 0.5];
the output is read from the updated W: o = W q. W is reset to its
trained value at the start of each sequence — the self-modification
is per-sequence, not permanent across sequences.

Stability recipe from Irie et al. 2022: bounded beta, normalized
keys, small initial beta (bias -2.0 -> beta ~ 0.06).

Diagnostics (read after a forward pass):
  last_mean_beta — mean beta over the batch/sequence; ~0 means the
      self-modification never switched on (see the beta=0 ablation).
  last_mean_dW / last_max_dW — mean / max Frobenius norm of the
      per-step update; growth without bound means divergence.
"""
import math

import torch
import torch.nn as nn


class SRWMLayer(nn.Module):
    def __init__(self, d, beta_max=0.5, freeze_beta=False):
        super().__init__()
        self.d = d
        self.beta_max = beta_max
        self.freeze_beta = freeze_beta
        self.W = nn.Parameter(torch.randn(d, d) * (1.0 / math.sqrt(d)))
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.b_proj = nn.Linear(d, 1)
        # Start with a nearly-closed write gate: beta ~ 0.5*sigmoid(-2)
        # = 0.06, same spirit as DeltaLayer's beta init (the 2e-3 run
        # diverged with default init there; do not repeat it here).
        nn.init.zeros_(self.b_proj.weight)
        nn.init.constant_(self.b_proj.bias, -2.0)
        self.last_mean_beta = 0.0
        self.last_mean_dW = 0.0
        self.last_max_dW = 0.0

    def forward(self, x):
        B, T, _ = x.shape
        k = self.k_proj(x)                                  # (B,T,d)
        v = self.v_proj(x)
        q = self.q_proj(x) / math.sqrt(self.d)
        if self.freeze_beta:
            beta = torch.zeros(B, T, device=x.device, dtype=x.dtype)
        else:
            beta = self.beta_max * torch.sigmoid(
                self.b_proj(x)).squeeze(-1)                 # (B,T)
        # Unit-norm keys: the stability trick from the 2022 paper.
        k = torch.nn.functional.normalize(k, dim=-1)
        # Per-sequence copy of W (broadcast add keeps the gradient
        # path to the trained W); each batch element then rewrites
        # its own copy as it reads the sequence.
        W = self.W.unsqueeze(0) + torch.zeros(
            B, self.d, self.d, device=x.device, dtype=x.dtype)
        outs = []
        dW_norms = []
        for t in range(T):
            kt = k[:, t]                                    # (B,d)
            vt = v[:, t]
            qt = q[:, t]
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)     # (B,1,1)
            err = vt - torch.einsum("bij,bj->bi", W, kt)    # (B,d)
            dW = bt * torch.einsum("bi,bj->bij", kt, err)   # (B,d,d)
            W = W + dW
            o = torch.einsum("bij,bj->bi", W, qt)
            outs.append(o)
            dW_norms.append(dW.norm(dim=(1, 2)))
        dW_norms = torch.stack(dW_norms, dim=1)             # (B,T)
        self.last_mean_beta = float(beta.mean().detach())
        self.last_mean_dW = float(dW_norms.mean().detach())
        self.last_max_dW = float(dW_norms.max().detach())
        return torch.stack(outs, dim=1)
