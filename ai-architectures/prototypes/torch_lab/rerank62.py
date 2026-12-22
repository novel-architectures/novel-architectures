"""Two-Stage Re-ranked Read layer — candidate 62.

Stage 1 is candidate 47/48/52/53's sparse Hopfield read exactly —
same stored key-value patterns, same tied query/key projection,
same previous-token write binding, no eviction, no buckets, top-k=8
sparse selection, load-scaled temperature beta_eff — and stage 2
is the new variable: a small learned re-ranker.

Stage 2 scores each of the k stage-1 candidates with a 2-layer MLP
on the full triple (query, key_i, value_i) — the value content is
the new signal, the thing a dot product never sees. The final read
is a softmax over the k re-ranked scores, weighted sum of the k
values. If the 128-pair ceiling is a ranking ceiling rather than a
packing ceiling, the re-ranker should lift the 128-pair sweep well
past 53a's 40.4% while stage-1 recall@8 stays high. If the sweep
stays ~40% while recall@8 is high, the re-ranker could not separate
the near-ties either, and the ceiling is in the keys themselves,
not the scorer.

Design notes (same discipline as 48/52/53):
- Store / write: identical to 47/48. Write at step t binds the
  PREVIOUS token's state (the key token) to the current token's
  value — key = key_proj(x_{t-1}), value = value_proj(x_t) +
  pos_emb. The query and key share ONE tied projection.
- Stage 1: scores = beta_eff * X^T q, beta_eff = beta * (1 +
  alpha * log2 N). Top-k by score (k=8, or the whole store when
  N <= k). The stage-1 scores are stashed per step as
  self._scores so the trainer's contrastive loss (62b) works
  unchanged, and the top-k store indices as self._topk so the
  trainer can measure recall@k.
- Stage 2: MLP(d_in = key_dim + key_dim + val_dim, hidden 64,
  scalar out) on (q_t, k_i, v_i) per candidate; softmax over the
  k; read = sum_i w_i * V_i. No second hop, no attention over the
  store in stage 2 — this is a candidate re-scorer, not 58's
  two-hop value refinement (different mechanism, different
  falsifier).
- Value-leakage guard: the re-ranker sees the value, and the
  value contains the answer token's identity in MQAR. The
  stage-2-off ablation (same weights, stage 2 replaced by a plain
  top-1 dot-product read) and the read-zero ablation guard this;
  the spec requires the re-ranker to be evaluated on held-out
  pairs, not the training store. If the ablation matches the
  headline, the re-ranker is decoration and the candidate is
  KILLED as a mechanism even if the numbers pass.
- Recall@8 gate: if the true key is not in the top 8, no second
  stage can recover it. The smoke test measures recall@8 first,
  before any headline is burned. If recall@8 at 128 pairs is
  below 90%, stage 1 is the bottleneck and the headline verdict
  is read as a stage-1 failure, not a re-ranker failure.

Ablations (eval-time, same weights):
  ablate_read: the re-ranked read is replaced by zeros. If MQAR
      stays solved, the memory was decoration — kill the mechanism.
  rerank_off: stage 2 replaced by a plain top-1 dot-product read
      over the same store. 62a must beat this by >= 5 pts at 128
      pairs or the re-ranker is decoration.

Diagnostics (read after a forward pass):
  last_support / last_read_entropy / last_top1 / last_key_spread /
  last_beta / last_alpha / last_beta_eff_mean — as in 48, except
  read entropy is over the k re-ranked weights and top1 is the
  stage-2 argmax mapped back to a store index.
  last_topk — (B, T, k) top-k store indices per step.
  _scores — per-step stage-1 scores, for the trainer.
  _topk — per-step top-k store indices, for recall@k.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RerankedReadLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, top_k=8,
                 max_pos=512, beta_init=1.0, beta_fixed=None,
                 alpha_init=0.5, rerank_hidden=64):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.ablate_read = False
        self.rerank_off = False
        # ONE key projection, shared by write key and query (tied).
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.value_proj = nn.Linear(d, val_dim, bias=False)
        self.pos_emb = nn.Embedding(max_pos, val_dim)
        self.read_proj = nn.Linear(val_dim, d, bias=False)
        # Stage-2 re-ranker: MLP on (query, key_i, value_i).
        self.reranker = nn.Sequential(
            nn.Linear(key_dim + key_dim + val_dim, rerank_hidden),
            nn.GELU(),
            nn.Linear(rerank_hidden, 1),
        )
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
        self.last_topk = None
        self.last_key_spread = 0.0
        self.last_beta = beta_init
        self.last_alpha = alpha_init
        self.last_beta_eff_mean = beta_init
        self._scores = []
        self._topk = []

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

    def set_rerank_off(self, off=False):
        self.rerank_off = off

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
        topks = []
        ent_sum, support_sum, beta_eff_sum = 0.0, 0.0, 0.0
        scores_list = []
        topk_list = []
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
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
                top1s.append(torch.zeros(B, dtype=torch.long, device=device))
                topks.append(torch.zeros(B, self.top_k, dtype=torch.long, device=device))
                scores_list.append(None)
                topk_list.append(None)
            else:
                scores = torch.einsum("bnk,bk->bn", X, q_t) * beta_eff
                scores_list.append(scores)
                k = min(self.top_k, N)
                top_vals, top_idx = torch.topk(scores, k, dim=-1)
                topk_list.append(top_idx)
                # --- Stage 2: re-rank the k candidates ---
                # Gather (q, k_i, v_i) triples for the top-k.
                q_exp = q_t.unsqueeze(1).expand(B, k, self.key_dim)
                k_cand = torch.gather(
                    X, 1, top_idx.unsqueeze(-1).expand(B, k, self.key_dim))
                v_cand = torch.gather(
                    V, 1, top_idx.unsqueeze(-1).expand(B, k, self.val_dim))
                if self.rerank_off:
                    # Plain top-1 dot-product read over the same
                    # store: one-hot on the stage-1 top-1.
                    weights = torch.zeros(B, k, device=device, dtype=dtype)
                    weights[:, 0] = 1.0
                else:
                    triple = torch.cat([q_exp, k_cand, v_cand], dim=-1)
                    r_scores = self.reranker(triple).squeeze(-1)  # (B, k)
                    weights = torch.softmax(r_scores, dim=-1)
                with torch.no_grad():
                    best = weights.argmax(dim=-1)  # (B,) index into top-k
                    top1s.append(top_idx.gather(1, best.unsqueeze(1)).squeeze(1))
                    # Pad to top_k with -1 so the per-step entries
                    # stack (early steps hold fewer than k patterns;
                    # -1 never matches a true store index in recall@k).
                    if k < self.top_k:
                        pad = torch.full((B, self.top_k - k), -1,
                                         dtype=torch.long, device=device)
                        topks.append(torch.cat([top_idx, pad], dim=1))
                    else:
                        topks.append(top_idx)
                    ent = -(weights.clamp(min=1e-9)
                            * weights.clamp(min=1e-9).log()).sum(-1)
                    ent_sum += float(ent.mean())
                    support_sum += float(k)
                    beta_eff_sum += float(beta_eff.detach())
                read = torch.einsum("bk,bkv->bv", weights, v_cand)
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_support = support_sum / n
        self.last_read_entropy = ent_sum / n
        self.last_top1 = torch.stack(top1s, dim=1)
        self.last_topk = torch.stack(topks, dim=1)
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        self.last_alpha = float(alpha.detach())
        self.last_beta_eff_mean = beta_eff_sum / n
        self._scores = scores_list
        self._topk = topk_list
        return torch.stack(outs, dim=1)
