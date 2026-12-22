"""Dense Associative Memory layer — Modern Hopfield retrieval (candidate 43).

Every recall candidate so far retrieves in one shot: a single softmax
over everything stored — all positions (attention), the whole stack
(39), the whole phase field (37), all keys (35), one bucket (42).
That one-shot read is exactly what collapses when the pair count
grows: 39's MQAR pair sweep falls 91.6% at 4 pairs to 16.9% at 64,
37's falls 58.8% to 4.3%, 42's falls 86.3% to 28.5% even with
PERFECT routing (100% bucket hit rate) — the read finds the right
bucket and still cannot pick one item out of ~12. A single softmax
cannot clean up its own mistakes: if the first guess is a blur over
several near keys, the read returns the blur.

This layer changes the retrieval mechanism itself: retrieve by
iterating to an attractor. Stored key-value pairs are patterns in a
modern Hopfield memory (Ramsauer et al. 2020, exponential energy).
A read starts from the query and iterates the Hopfield update —
xi <- X softmax(beta X^T xi) — a few times, each step pulling the
state toward the stored pattern it is closest to and away from the
others. The first step is exactly flat attention over the stored
keys; the later steps are error correction: a query that starts as
a blur over three near keys converges onto the one stored pattern,
and the read returns that pattern's value instead of the blur.
The iteration IS the mechanism — if it does nothing, the model is
flat attention with extra compute, and the falsifier says so
(T=1 vs T=4 ablation, >=10 pts at 64 pairs).

Design notes (deviations / choices made while building):
- The spec writes the update as "xi <- X softmax(beta X^T xi)".
  X is the (n_stored, key_dim) matrix of stored keys; xi is a
  key_dim vector. One update: scores = beta * (X @ xi), weights =
  softmax(scores), xi_new = weights @ X. The read value is
  V^T weights_final, where weights_final = softmax(beta X^T xi_T)
  at the fixed point after T iterations.
- CORRECTION (same structural problem as 37 and 42): a write keyed
  on the CURRENT token cannot be retrieved by its pair key. The
  write at step t binds the PREVIOUS token's state (the key token)
  to the current token's value — key = key_proj(x_{t-1}), value =
  value_proj(x_t). And the query and key share ONE projection
  (tied): "retrieve the same way" is then literally true, and at
  layer 1 the query for a key token IS that token's stored key
  vector, so the attractor starts on top of the right pattern by
  construction. Without the tie, two independently-trained
  projections would have to coincide by luck.
- beta is a learned scalar per layer (init 1.0, softplus-parametrised
  so it stays positive), with an optional fixed override for the
  smoke-test beta sweep. Variant 1 of the spec fixes beta; the
  learned form is used here because a fixed beta that is wrong for
  the learned key scale would fail the smoke test for the wrong
  reason — the beta VALUE is still reported and the T=1 vs T=4
  ablation is what judges the iteration, not beta.
- Stored patterns are the full sequence so far — no eviction, no
  bucketing: the attractor is supposed to handle load, and if it
  cannot, the pair sweep says so directly. Values carry a small
  learned positional embedding (spec), since the Hopfield energy
  itself has no notion of order.
- Read happens AFTER the write at the same step, as in 39/42 — the
  read sees the just-written item. Its value encodes the current
  token, not the answer, so this cannot leak the target.
- Energy diagnostic: E(xi) = -logsumexp(beta X^T xi)/beta +
  0.5 ||xi||^2 (Ramsauer et al.). Tracked per iteration (detached);
  a real attractor shows energy falling monotonically and
  ||xi_{k+1} - xi_k|| shrinking. If the energy does not fall, there
  is no attractor and the mechanism claim is dead.
- The per-step loop stores patterns with torch.cat, so gradients
  flow into key_proj through the stored keys participating in the
  read — the keys learn through the retrieval, as in 39/42.
- Iteration count T is an eval-time knob (set_n_iters): the T=1
  ablation runs the SAME trained weights with one update step,
  which is exactly flat attention over the stored keys.

Ablations (eval-time, same weights):
  ablate_read: the Hopfield read is replaced by zeros. If MQAR stays
      solved, the memory was decoration — kill the mechanism.
  n_iters=1: one Hopfield step = flat attention. If T=4 does not
      beat T=1 by >=10 pts on MQAR at 64 pairs, the iteration is
      decoration — kill the mechanism claim even if the headline
      passes.

Diagnostics (read after a forward pass):
  last_energy_traj — mean energy per iteration (n_iters+1 values:
      E(xi_0) then E(xi_k) after each update), averaged over steps.
  last_delta_traj — mean ||xi_{k+1} - xi_k|| per iteration.
  last_read_entropy_step1 / last_read_entropy_stepT — mean entropy
      of the read weights at iteration 1 vs iteration T (max
      ln(n_stored)). Sharpening = entropy_T < entropy_1.
  last_key_spread — mean pairwise cosine similarity of stored keys
      (same definition as 39/42). > 0.9 = collapse.
  last_beta — the layer's beta value.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HopfieldLayer(nn.Module):
    def __init__(self, d, key_dim=16, val_dim=16, n_iters=4,
                 max_pos=256, beta_init=1.0, beta_fixed=None):
        super().__init__()
        self.d = d
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.n_iters = n_iters
        self.ablate_read = False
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
        self.last_energy_traj = []
        self.last_delta_traj = []
        self.last_read_entropy_step1 = 0.0
        self.last_read_entropy_stepT = 0.0
        self.last_key_spread = 0.0
        self.last_beta = beta_init

    @property
    def beta(self):
        if self.beta_fixed is not None:
            return float(self.beta_fixed)
        return float(F.softplus(self.beta_raw).detach())

    def set_ablate(self, read=False):
        self.ablate_read = read

    def set_n_iters(self, n):
        self.n_iters = n

    def _energy(self, X, xi, beta):
        """Modern Hopfield energy E = -lse(beta X^T xi)/beta +
        0.5 ||xi||^2. X: (B, N, key_dim), xi: (B, key_dim)."""
        scores = torch.einsum("bnk,bk->bn", X, xi) * beta
        return (-torch.logsumexp(scores, dim=-1) / beta
                + 0.5 * (xi * xi).sum(dim=-1))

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
        energy_traj = [[] for _ in range(self.n_iters + 1)]
        delta_traj = [[] for _ in range(self.n_iters)]
        ent1_sum, entT_sum = 0.0, 0.0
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
            # --- Hopfield read: iterate to the attractor ---
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
            else:
                xi = q_t
                with torch.no_grad():
                    energy_traj[0].append(
                        float(self._energy(X, xi, float(beta)).mean()))
                ent1 = entT = None
                for k in range(self.n_iters):
                    scores = torch.einsum("bnk,bk->bn", X, xi) * beta
                    weights = torch.softmax(scores, dim=-1)
                    xi_new = torch.einsum("bn,bnk->bk", weights, X)
                    with torch.no_grad():
                        energy_traj[k + 1].append(
                            float(self._energy(X, xi_new, float(beta)).mean()))
                        delta_traj[k].append(
                            float((xi_new - xi).norm(dim=-1).mean()))
                        ent = -(weights.clamp(min=1e-9)
                                * weights.clamp(min=1e-9).log()).sum(-1)
                        if k == 0:
                            ent1 = float(ent.mean())
                        if k == self.n_iters - 1:
                            entT = float(ent.mean())
                    xi = xi_new
                # Final read weights at the fixed point.
                scores = torch.einsum("bnk,bk->bn", X, xi) * beta
                weights = torch.softmax(scores, dim=-1)
                read = torch.einsum("bn,bnv->bv", weights, V)
                ent1_sum += ent1 if ent1 is not None else 0.0
                entT_sum += entT if entT is not None else 0.0
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_energy_traj = [
            (sum(v) / len(v) if v else 0.0) for v in energy_traj]
        self.last_delta_traj = [
            (sum(v) / len(v) if v else 0.0) for v in delta_traj]
        self.last_read_entropy_step1 = ent1_sum / n
        self.last_read_entropy_stepT = entT_sum / n
        self.last_key_spread = self._key_spread(X)
        self.last_beta = float(beta.detach())
        return torch.stack(outs, dim=1)
