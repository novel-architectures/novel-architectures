"""Candidate 45 — In-Context kNN Memory (exact nearest-neighbour vote).

The kNN read sits after the flat-transformer trunk (2 causal attention
layers), before the output head. At each position t the key is a learned
linear projection of the trunk hidden state h_t (LayerNormed), and the
value is the NEXT token x_{t+1}. At a query position q the model takes
the k=4 nearest stored items by L2 distance (causal: t < q only), forms a
discrete vote p_knn(v) ∝ Σ exp(-d_i / tau) over retrieved items whose
stored token is v, and interpolates with the trunk distribution:
p = (1-lambda) * p_trunk + lambda * p_knn, lambda = sigmoid(learned
scalar, init 0.0 -> 0.5).

CORRECTION (same structural problem as 37/42, already in the spec):
the write key binds the state at position t — which has seen tokens up
to t — to the value x_{t+1}, the token that FOLLOWS it. A write keyed on
the state after the value token could never match the query key by
construction. Query and key share ONE tied projection.

The read is hard top-k + discrete vote, not a softmax over everything
stored: irrelevant items are never selected and never mixed into a
vector, so there is nothing for 60 items to saturate. If the pair sweep
still collapses, it is not dilution — the falsifier says so either way.

Forward returns log(p) as "logits": masked_ce applies log_softmax
internally, and log_softmax(log p) = log p for a normalized p, so the
cross-entropy is exactly the NLL of the interpolated distribution.
masked_acc uses argmax, which is the same on log p as on p.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KNNRead(nn.Module):
    """Exact top-k L2 retrieval + discrete token vote over the current
    sequence. One tied key projection; values are the next tokens."""

    def __init__(self, d, vocab, k=4, tau=1.0):
        super().__init__()
        self.d = d
        self.vocab = vocab
        self.k = k
        self.tau = tau
        self.key_proj = nn.Linear(d, d, bias=False)
        self.key_ln = nn.LayerNorm(d)
        # lambda = sigmoid(logit_lambda); init 0.0 -> lambda = 0.5.
        self.logit_lambda = nn.Parameter(torch.zeros(1))
        self._ablate_lambda0 = False
        # Diagnostics (detached floats, updated every forward).
        self.last_hit_rate = 0.0
        self.last_lambda = 0.5
        self.last_vote_entropy = 0.0
        self.last_nn_dist = 0.0
        self.last_kth_dist = 0.0
        self.last_key_spread = 0.0
        self.last_topk_vals = None  # (B, T, k) detached LongTensor

    def set_ablate(self, lambda0=False):
        self._ablate_lambda0 = lambda0

    @property
    def lam(self):
        if self._ablate_lambda0:
            return 0.0
        return float(torch.sigmoid(self.logit_lambda).item())

    def _key_spread(self, keys):
        """Mean pairwise cosine similarity of keys (per-batch counts —
        the 43 bug was dividing a batch-summed similarity by a
        single-batch pair count). Subsampled to <=512 vectors so the
        matrix stays small at long T."""
        with torch.no_grad():
            flat = keys.reshape(-1, keys.size(-1)).detach()
            n = flat.size(0)
            if n > 512:
                step = n // 512
                flat = flat[::step][:512]
                n = flat.size(0)
            if n < 2:
                return 0.0
            normed = F.normalize(flat, dim=-1)
            sim = normed @ normed.T
            iu = torch.triu_indices(n, n, offset=1, device=sim.device)
            return float(sim[iu[0], iu[1]].mean().item())

    def forward(self, h, x, p_trunk):
        """h: (B,T,d) trunk hidden states (post final LayerNorm).
        x: (B,T) input tokens. p_trunk: (B,T,V) trunk distribution.
        Returns log((1-lambda) p_trunk + lambda p_knn)."""
        B, T, d = h.shape
        V = p_trunk.size(-1)
        keys = self.key_ln(self.key_proj(h))  # (B,T,d)
        # Pairwise squared L2 distances: dist2[q,t] = ||k_q - k_t||^2.
        sq = (keys ** 2).sum(-1)  # (B,T)
        dist2 = sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * (keys @ keys.transpose(1, 2))
        dist2 = dist2.clamp(min=0.0)
        # Causal mask: stored position t must be strictly before the
        # query position q (t < q), and t <= T-2 so x_{t+1} exists.
        q_idx = torch.arange(T, device=h.device)
        valid = (q_idx.unsqueeze(0) < q_idx.unsqueeze(1))  # (T,T) [q,t]
        dist2 = dist2.masked_fill(~valid.unsqueeze(0), float("inf"))
        dist = dist2.sqrt()
        # Top-k nearest stored items per query position.
        topk_dist, topk_idx = torch.topk(dist, k=min(self.k, T), dim=-1,
                                         largest=False)  # (B,T,k)
        # Stored token for item t is x_{t+1}; gather at the top-k indices
        # + 1. (src has a trailing 0 so index T is valid; t = T-1 is
        # masked to inf distance, so its weight is 0 anyway.)
        src = torch.zeros(B, T + 1, dtype=torch.long, device=x.device)
        src[:, :T] = x
        topk_vals = src.gather(1, (topk_idx + 1).reshape(B, -1)).reshape(B, T, -1)
        topk_vals = topk_vals.clamp(max=V - 1)
        weights = torch.exp(-topk_dist / self.tau)  # (B,T,k); inf -> 0
        weights = torch.where(torch.isfinite(topk_dist), weights,
                              torch.zeros_like(weights))
        # Discrete vote: scatter-add weights by stored token.
        p_knn = torch.zeros(B, T, V, device=h.device, dtype=h.dtype)
        p_knn.scatter_add_(2, topk_vals, weights)
        row_sum = p_knn.sum(-1, keepdim=True)
        # Positions with no valid stored item (q=0): uniform vote.
        p_knn = torch.where(row_sum > 0, p_knn / row_sum.clamp(min=1e-12),
                            torch.full_like(p_knn, 1.0 / V))
        lam = 0.0 if self._ablate_lambda0 else torch.sigmoid(self.logit_lambda)
        p = (1.0 - lam) * p_trunk + lam * p_knn
        # Diagnostics (detached).
        with torch.no_grad():
            self.last_lambda = float(lam.item()) if torch.is_tensor(lam) else float(lam)
            # Vote entropy over positions with a valid store (q >= 1;
            # q = 0 falls back to uniform, which would inflate the mean).
            ent = -(p_knn.clamp(min=1e-12) * p_knn.clamp(min=1e-12).log()).sum(-1)
            self.last_vote_entropy = float(ent[:, 1:].mean().item()) if T > 1 else 0.0
            d0 = topk_dist[:, :, 0]
            m0 = torch.isfinite(d0)
            self.last_nn_dist = float(d0[m0].mean().item()) if m0.any() else 0.0
            dk = topk_dist[:, :, -1]
            mk = torch.isfinite(dk)
            self.last_kth_dist = float(dk[mk].mean().item()) if mk.any() else 0.0
            self.last_key_spread = self._key_spread(keys)
            self.last_topk_vals = topk_vals.detach()
        return torch.log(p.clamp(min=1e-12))


class KNNModel(nn.Module):
    """Flat-transformer trunk (2 causal attention layers, token embedding
    only — no positional encoding) + KNNRead after the trunk."""

    def __init__(self, vocab, d=64, k=4, tau=1.0):
        super().__init__()
        from models import Block, CausalAttention
        self.vocab = vocab
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Block(d, CausalAttention(d)),
                                     Block(d, CausalAttention(d))])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.read = KNNRead(d, vocab, k=k, tau=tau)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        h = self.ln(h)
        p_trunk = torch.softmax(self.head(h), dim=-1)
        return self.read(h, x, p_trunk)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
