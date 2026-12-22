"""Residual Value-Refinement Read layer — candidate 67.

64 kept exactly, added as a ZERO-INIT residual onto the hop-1
weighted mean: read = hop-1 mean + refine_out(refined top-k values).
At init refine_out is all zeros, so this model IS 52 — the refinement
can only add conversion on top of a working read, and the keys keep
the exact gradient path 52 trains through (main loss, through the mean).
refine_out is a Linear(val_dim, val_dim, bias=False), zero-initialised.

52/53's sparse Hopfield read (load58.TwoHopReadLayer, hop 1)
unchanged for the ranking; the refinement operates ONLY on the
frozen top-k VALUE set — never on keys, scores or the store — so
it cannot re-rank. Two sub-steps over the set of eight values
(val_dim 16 each):

1. Value self-attention (one layer, permutation-equivariant, no
   positional encoding): the eight values attend to each other.
2. Query-conditioned pooling (Set-Transformer PMA-style): a seed
   vector combined with the query picks which refined value(s)
   to trust. The answer head reads the pooled value exactly as
   52's head reads hop 1's weighted mean.

Design rules enforced in code:
- The refinement function signature takes (values, query) only.
  Keys, scores and the store are not passed to it.
- No rank positions: no positional encoding over the k slots.
  Permutation-equivariance is checked at eval (shuffle test):
  reversing the eight values before refinement must not change
  the output (accuracy delta <= 1 pt).
- Hop-1 hit rate == final hit rate by construction: last_top1 is
  always the argmax of the hop-1 weights, in both modes. The
  trainer verifies the equality at eval; any difference is a
  build bug.

Ablations (eval-time, same weights):
  refine off: hop-1 weighted mean straight to read_proj (the
      in-matrix no-refinement control path).
  pool "mean": uniform mean over the refined values instead of
      query-conditioned pooling.
  shuffle on: reverse the value set before refinement.
  ablate_read: the sparse read is replaced by zeros.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualReadLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=8,
                 max_pos=512, beta_init=1.0, beta_fixed=None,
                 alpha_init=0.5, refine=True, pool="query",
                 n_heads=2, residual=True):
        super().__init__()
        self.residual = residual
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.refine = refine
        self.pool = pool
        self.ablate_read = False
        self.dense = False
        self.shuffle_values = False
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
        # --- Refinement block (the ONLY new parameters) ---
        # Value self-attention over the top-k set.
        self.refine_attn = nn.MultiheadAttention(
            val_dim, num_heads=n_heads, batch_first=True)
        self.refine_ln = nn.LayerNorm(val_dim)
        # Query-conditioned pooling: seed + projected query.
        self.pool_proj = nn.Linear(key_dim, val_dim, bias=True)
        self.pool_seed = nn.Parameter(torch.zeros(val_dim))
        # 67: zero-init output projection for the residual branch.
        # At init the branch contributes exactly 0, so the model IS 52.
        self.refine_out = nn.Linear(val_dim, val_dim, bias=False)
        nn.init.zeros_(self.refine_out.weight)
        self.last_refine_mag_ratio = 0.0
        self.last_support = 0.0
        self.last_read_entropy = 0.0
        self.last_top1 = None
        self.last_top1_hop1 = None
        self.last_key_spread = 0.0
        self.last_beta = beta_init
        self.last_alpha = alpha_init
        self.last_beta_eff_mean = beta_init
        self._scores = []
        self._scores_hop1 = []

    @property
    def beta(self):
        if self.beta_fixed is not None:
            return float(self.beta_fixed)
        return float(F.softplus(self.beta_raw).detach())

    @property
    def alpha(self):
        return float(F.softplus(self.alpha_raw).detach())

    def n_refine_params(self):
        return (sum(p.numel() for p in self.refine_attn.parameters())
                + sum(p.numel() for p in self.refine_ln.parameters())
                + sum(p.numel() for p in self.pool_proj.parameters())
                + self.pool_seed.numel()
                + sum(p.numel() for p in self.refine_out.parameters()))

    def set_ablate(self, read=False):
        self.ablate_read = read

    def set_dense(self, dense=False):
        self.dense = dense

    def set_top_k(self, k):
        self.top_k = k

    def set_refine(self, on=True):
        self.refine = on

    def set_residual(self, on=True):
        self.residual = on

    def set_pool(self, mode):
        assert mode in ("query", "mean")
        self.pool = mode

    def set_shuffle(self, on=False):
        self.shuffle_values = on

    def _key_spread(self, X):
        B, N, _ = X.shape
        if N < 2:
            return 0.0
        Xn = X / X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.einsum("bik,bjk->bij", Xn, Xn)
        idx = torch.arange(N, device=X.device)
        pair = (idx.unsqueeze(0) < idx.unsqueeze(1)).unsqueeze(0)
        n = pair.sum(dim=(1, 2)).clamp(min=1)
        return float((sim * pair).sum(dim=(1, 2)).div(n).mean().detach())

    def _refine_values(self, values, query):
        """Refine the top-k value set. Signature takes (values,
        query) ONLY — no keys, no scores, no store. values:
        (B, k, val_dim), query: (B, key_dim). Returns (B, val_dim).
        Permutation-equivariant by construction (self-attention
        with no positional encoding + attention pooling)."""
        if self.shuffle_values:
            # Fixed reversal permutation: a genuine permutation,
            # deterministic, works for any k.
            values = values.flip(dims=[1])
        attn_out, _ = self.refine_attn(values, values, values,
                                       need_weights=False)
        refined = self.refine_ln(values + attn_out)
        if self.pool == "mean":
            return refined.mean(dim=1)
        pool_q = self.pool_seed + self.pool_proj(query)  # (B, val_dim)
        scores = torch.einsum("bkv,bv->bk", refined, pool_q)
        scores = scores / math.sqrt(self.val_dim)
        w = torch.softmax(scores, dim=-1)
        return torch.einsum("bk,bkv->bv", w, refined)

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
        ent_sum, support_sum, beta_eff_sum = 0.0, 0.0, 0.0
        mag_sum = 0.0
        scores_list = []
        prev_xt = torch.zeros(B, self.d, device=device, dtype=dtype)
        for t in range(T):
            xt = x[:, t]
            k_t = self.key_proj(prev_xt)
            q_t = self.key_proj(xt)
            v_t = self.value_proj(xt) + self.pos_emb(pos[t])
            X = torch.cat([X, k_t.unsqueeze(1)], dim=1)
            V = torch.cat([V, v_t.unsqueeze(1)], dim=1)
            N = X.shape[1]
            beta_eff = beta * (1.0 + alpha * math.log2(N))
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
                top1s.append(torch.zeros(B, dtype=torch.long, device=device))
                scores_list.append(None)
            else:
                scores = torch.einsum("bnk,bk->bn", X, q_t) * beta_eff
                scores_list.append(scores)
                if self.dense or N <= self.top_k:
                    weights = torch.softmax(scores, dim=-1)
                    top_values = V
                else:
                    top_vals, top_idx = torch.topk(scores, self.top_k, dim=-1)
                    top_w = torch.softmax(top_vals, dim=-1)
                    weights = torch.zeros_like(scores)
                    weights.scatter_(1, top_idx, top_w)
                    # Frozen top-k VALUE set (gathered values only).
                    top_values = torch.gather(
                        V, 1,
                        top_idx.unsqueeze(-1).expand(-1, -1, self.val_dim))
                with torch.no_grad():
                    top1s.append(weights.argmax(dim=-1))
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float((weights > 0).float().sum(-1).mean())
                    beta_eff_sum += float(beta_eff.detach())
                # Hop-1 read: weighted mean of the top-k values.
                read_hop1 = torch.einsum("bn,bnv->bv", weights, V)
                if self.refine and self.residual:
                    refined = self._refine_values(top_values, q_t)
                    # 67: refinement as a zero-init residual onto
                    # the hop-1 mean. Keys keep 52's gradient path.
                    branch = self.refine_out(refined)
                    read = read_hop1 + branch
                    with torch.no_grad():
                        mag_sum += float(
                            (branch.norm(dim=-1)
                             / read_hop1.norm(dim=-1).clamp(min=1e-9)
                             ).mean())
                else:
                    # Residual off (branch zeroed) or refine off:
                    # the hop-1 mean straight to the head — the
                    # matrix-19 control path. (64's replace-the-mean
                    # behaviour is NOT reproduced here; its kill is
                    # already recorded at 21.0% smoke MQAR.)
                    read = read_hop1
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_refine_mag_ratio = (
            mag_sum / n if (self.refine and self.residual) else 0.0)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
        self.last_top1 = torch.stack(top1s, dim=1)
        self.last_top1_hop1 = self.last_top1
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        self.last_alpha = float(alpha.detach())
        self.last_beta_eff_mean = beta_eff_sum / n
        self._scores = scores_list
        self._scores_hop1 = scores_list
        return torch.stack(outs, dim=1)
