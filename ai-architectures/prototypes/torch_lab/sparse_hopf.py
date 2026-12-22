"""Sparse Hopfield layer — candidate 47.

Keeps candidate 43's dense Hopfield read exactly — same stored
key-value patterns, same tied query/key projection, same
previous-token write binding, no eviction, no buckets — and changes
only the normalisation: instead of a dense softmax over the whole
store, the read takes the top-k energy scores (k=4) and renormalises
the softmax over those k alone. Everything else gets zero weight.
No attractor iteration: 43 showed T=1 and T=4 are byte-identical,
so the iteration is decoration and this layer does one step.

The bet: at 64 pairs the dense softmax spreads its vote across
dozens of near keys and returns a blur. Cutting the support to the
top-k BEFORE renormalising stops the blur from forming. At 8 pairs
the top-4 is nearly the whole store anyway, so nothing is lost
there; at 64 pairs the read stops listening to the ~60 keys that
are not contenders.

Design notes:
- Store / write: identical to hopfield.py. Write at step t binds
  the PREVIOUS token's state (the key token) to the current token's
  value — key = key_proj(x_{t-1}), value = value_proj(x_t). The
  query and key share ONE tied projection, so the query for a key
  token IS that token's stored key vector by construction.
- Read: query q = key_proj(x_t); scores = beta * X^T q. If the
  store holds N <= k patterns, the read is the dense softmax
  (nothing to sparsify). Otherwise: top-k scores, softmax over
  those k, scatter into a zero weight vector. Read value =
  V^T weights_sparse, projected back to d.
- Dense ablation (eval-time, same weights): set_dense(True) makes
  the read a full-store softmax — exactly 43's read. If sparse
  does not beat dense by >=5 pts on MQAR at 64 pairs, sparsity is
  decoration and the mechanism claim dies even if the headline
  passes (the spec's mandatory mechanism test, mirroring 43's
  iteration test). 45 is the reason this test exists: hard top-k
  on untrained keys collapsed the same way, so 47 has to show the
  sparsity itself earns the gap, on learned keys.
- Gradients flow only through the support (the top-k selection is
  a hard mask; the softmax inside the support is differentiable).
  Keys are therefore trained end-to-end with the sparse read in
  the loop — the difference from 45, whose kNN selected on raw
  trunk hidden states with no key-learning pressure.
- Values carry a small learned positional embedding (as in 43),
  since the energy itself has no notion of order. rcopy is
  expected weak by design; do not gate on it.

Ablations (eval-time, same weights):
  ablate_read: the sparse read is replaced by zeros. If MQAR stays
      solved, the memory was decoration — kill the mechanism.
  dense: the read is a full-store softmax (43's read). Sparse must
      beat dense by >=5 pts at 64 pairs or sparsity is decoration.

Diagnostics (read after a forward pass):
  last_support — mean number of nonzero read weights (should sit
      at k once the store exceeds k; drifting to the full store
      means there is no sparsity).
  last_read_entropy — mean entropy of the (sparse) read weights.
  last_top1 — (B, T) tensor of the argmax pattern index per read
      step, for the hit-rate diagnostic in train_shopf.py (the
      true key for a query is the stored pattern whose key token
      equals the query token).
  last_key_spread — mean pairwise cosine similarity of stored keys
      (same definition as 39/42/43). > 0.9 = collapse.
  last_beta — the layer's beta value.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseHopfieldLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=4,
                 max_pos=256, beta_init=1.0, beta_fixed=None):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.ablate_read = False
        self.dense = False
        # ONE key projection, shared by write key and query (tied):
        # the query for a key token is literally that token's stored
        # key vector. See the correction note in the module docstring.
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.value_proj = nn.Linear(d, val_dim, bias=False)
        self.pos_emb = nn.Embedding(max_pos, val_dim)
        self.read_proj = nn.Linear(val_dim, d, bias=False)
        # beta > 0 via softplus parametrisation; init ~ beta_init.
        raw = math.log(math.exp(beta_init) - 1.0) if beta_init > 0 else -5.0
        self.beta_raw = nn.Parameter(torch.tensor(float(raw)))
        self.beta_fixed = beta_fixed
        self.last_support = 0.0
        self.last_read_entropy = 0.0
        self.last_top1 = None
        self.last_key_spread = 0.0
        self.last_beta = beta_init

    @property
    def beta(self):
        if self.beta_fixed is not None:
            return float(self.beta_fixed)
        return float(F.softplus(self.beta_raw).detach())

    def set_ablate(self, read=False):
        self.ablate_read = read

    def set_dense(self, dense=False):
        self.dense = dense

    def set_top_k(self, k):
        self.top_k = k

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
        X = torch.zeros(B, 0, self.key_dim, device=device, dtype=dtype)
        V = torch.zeros(B, 0, self.val_dim, device=device, dtype=dtype)
        pos = torch.arange(T, device=device)
        outs = []
        top1s = []
        ent_sum, support_sum = 0.0, 0.0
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
            # --- Sparse Hopfield read: top-k + renormalise ---
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
                top1s.append(torch.zeros(B, dtype=torch.long, device=device))
            else:
                scores = torch.einsum("bnk,bk->bn", X, q_t) * beta
                N = X.shape[1]
                if self.dense or N <= self.top_k:
                    weights = torch.softmax(scores, dim=-1)
                else:
                    top_vals, top_idx = torch.topk(scores, self.top_k, dim=-1)
                    top_w = torch.softmax(top_vals, dim=-1)
                    weights = torch.zeros_like(scores)
                    weights.scatter_(1, top_idx, top_w)
                with torch.no_grad():
                    top1s.append(weights.argmax(dim=-1))
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float((weights > 0).float().sum(-1).mean())
                read = torch.einsum("bn,bnv->bv", weights, V)
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
        self.last_top1 = torch.stack(top1s, dim=1)
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        return torch.stack(outs, dim=1)
