"""Two-Hop Value-Refined Read layer — candidate 58.

52/53's sparse Hopfield read (load48.py) unchanged for hop 1; hop 2
re-reads the same store with the same tied Q/K/V projections after
the MemN2N query update q2 = q1 + hop_proj(o1) (hop_proj init =
identity when key_dim == val_dim, so the plain sum is the starting
point; it is a learned refinement of the update, reported as such).
Per-hop top-1 and scores are stashed for the readout-vs-ranking
diagnostic. Original candidate-48 header follows.
Load-Adaptive Contrastive Read layer — candidate 48.

Keeps candidate 47's sparse Hopfield read exactly — same stored
key-value patterns, same tied query/key projection, same
previous-token write binding, no eviction, no buckets, top-k=8
sparse renormalisation — and attacks the keys directly, because
47 settled where the load collapse lives: top-1 hit rate falls
95.5% at 8 pairs to 58.6% at 64, so at load the read does not even
rank the true key first. Neither iteration (43) nor sparsity (47)
touches the keys. Two changes, in order:

Variant 1 — load-scaled temperature (task loss only, pure
architecture). beta_eff(t) = beta * (1 + alpha * log2 N), N the
store size at read time, alpha a learned scalar (softplus, init
0.5). At N=1 nothing changes; at N=64 the temperature is ~4x
sharper. Honest expectation, stated in the spec: temperature is
monotone in the scores, so it cannot change the ranking — it can
only help where the true key is already in the top-k but loses
the vote. If variant 1 passes, the fix was pure architecture.

Variant 2 — contrastive key loss (the real attack). The trainer
adds a cross-entropy over the read scores with the positive index
= the stored pattern whose key token equals the query token
(self-supervised from the input sequence, no labels). This layer
stashes the scaled scores per step (self._scores) so the trainer
can build that loss from the input tokens. If variant 2 passes
while variant 1 (lambda=0) fails the sweep bar, the separation
came from the loss — and the verdict is a WEAKENED PASS (same
honesty as 36), not a clean one.

Design notes:
- Store / write: identical to 47. Write at step t binds the
  PREVIOUS token's state (the key token) to the current token's
  value — key = key_proj(x_{t-1}), value = value_proj(x_t). The
  query and key share ONE tied projection.
- Read: query q = key_proj(x_t); scores = beta_eff * X^T q. If the
  store holds N <= k patterns, the read is the dense softmax.
  Otherwise: top-k scores, softmax over those k, zero elsewhere.
  One step only — no attractor iteration (43's verdict).
- Scores are stashed per step as self._scores (list of (B, N)
  tensors, graph intact when training) for the trainer's
  contrastive loss and margin diagnostic. Toy scale only: T~200,
  N~200, B=64 is ~5MB per layer.
- Values carry a small learned positional embedding (as in 43/47),
  since the energy itself has no notion of order. rcopy is
  expected weak by design; do not gate on it.

Ablations (eval-time, same weights):
  ablate_read: the sparse read is replaced by zeros. If MQAR stays
      solved, the memory was decoration — kill the mechanism.
  dense: the read is a full-store softmax (43's read).

Diagnostics (read after a forward pass):
  last_support / last_read_entropy / last_top1 / last_key_spread /
  last_beta — as in 47.
  last_alpha — the learned load-scaling coefficient.
  last_beta_eff_mean — mean effective temperature over the sequence.
  _scores — per-step scaled scores, for the trainer.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoHopReadLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=8,
                 max_pos=256, beta_init=1.0, beta_fixed=None,
                 alpha_init=0.5, hops=2):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.hops = hops
        self.eval_hops = None  # eval-time override: 1 = answer from hop 1
        self.ablate_read = False
        # Query-update projection for hop 2 (val_dim -> key_dim).
        # Identity init when dims match: q2 = q1 + o1 at init, per spec.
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
        # Candidate 77 adapter hook: None by default, in which case
        # forward() is bit-identical to the unmodified layer. When
        # set to a 4-tuple (Ak, Bk, Av, Bv) of per-row tensors
        # (B, key_dim, 4) / (B, 4, d), the low-rank deltas
        # dW_k = Ak @ Bk and dW_v = Av @ Bv are added to the key and
        # value projections (tied key proj: write keys and queries
        # both get the delta). The tensors are plain attributes, not
        # parameters — the 77 trainer owns their optimisation.
        self.adapter = None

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

    def set_dense(self, dense=False):
        self.dense = dense

    def set_top_k(self, k):
        self.top_k = k

    def set_eval_hops(self, h):
        self.eval_hops = h

    def set_adapter(self, adapter):
        """Candidate 77: adapter is None or a 4-tuple (Ak, Bk, Av, Bv)
        of per-row tensors (B, key_dim, 4) / (B, 4, d)."""
        self.adapter = adapter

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
            if self.adapter is not None:
                # Candidate 77: per-row low-rank deltas on the tied
                # key projection (write keys + queries) and the value
                # projection. dW = A @ B with A (B, 16, 4) zero-init,
                # B (B, 4, 64) small-random — so dW = 0 at K=0.
                Ak, Bk, Av, Bv = self.adapter
                dk_prev = torch.einsum(
                    "br,blr->bl",
                    torch.einsum("bd,brd->br", prev_xt, Bk), Ak)
                dq = torch.einsum(
                    "br,blr->bl",
                    torch.einsum("bd,brd->br", xt, Bk), Ak)
                dv = torch.einsum(
                    "br,blr->bl",
                    torch.einsum("bd,brd->br", xt, Bv), Av)
                k_t = k_t + dk_prev
                q_t = q_t + dq
                v_t = v_t + dv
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
                    # fp16 autocast: softmax upcasts top_w to fp32 while
                    # weights is fp16 — scatter_ needs matching dtypes.
                    weights.scatter_(1, top_idx, top_w.to(weights.dtype))
                with torch.no_grad():
                    top1s.append(weights.argmax(dim=-1))
                    top1s_h1.append(weights.argmax(dim=-1))
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float((weights > 0).float().sum(-1).mean())
                    beta_eff_sum += float(beta_eff.detach())
                read = torch.einsum("bn,bnv->bv", weights, V)
                if eff_hops == 2:
                    # Hop 2: MemN2N query update, re-score same store.
                    q2 = q_t + self.hop_proj(read)
                    scores2 = torch.einsum("bnk,bk->bn", X, q2) * beta_eff
                    scores_list_h2.append(scores2)
                    if self.dense or N <= self.top_k:
                        weights2 = torch.softmax(scores2, dim=-1)
                    else:
                        top_vals2, top_idx2 = torch.topk(scores2, self.top_k, dim=-1)
                        top_w2 = torch.softmax(top_vals2, dim=-1)
                        weights2 = torch.zeros_like(scores2)
                        weights2.scatter_(1, top_idx2, top_w2.to(weights2.dtype))
                    with torch.no_grad():
                        top1s_h2.append(weights2.argmax(dim=-1))
                    read = torch.einsum("bn,bnv->bv", weights2, V)
                    top1s[-1] = top1s_h2[-1]
                    scores_list[-1] = scores2
                else:
                    scores_list_h2.append(None)
                    with torch.no_grad():
                        top1s_h2.append(top1s_h1[-1])
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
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
