"""Sorted-Key Memory layer (candidate 35).

Every candidate so far retrieves by comparing the query to everything
(attention over the whole past, or a matrix that smears all keys
together). This one stops scanning. Each token gets a learned scalar
sort key; tokens are stored in a buffer kept sorted by key, and recall
is a differentiable binary search — compare the query key to the
middle slot's key, go left or right, repeat for ~log2(N) steps — then
a soft window read around the found slot (slot +/- 1 neighbour).

Insert is exact by construction: the buffer is stored in insertion
order and sorted (torch.sort) on every read, so there is no lossy
soft-insert step to debug — the falsifier's insert-fidelity question
collapses to "does the search land on the right slot", which the
MQAR probe answers directly. What can still fail: the learned keys
collapse to near-identical values (then the buffer is effectively
unsorted and the search is decoration — the key-spread diagnostic
kills it), or the search never learns to bisect (then MQAR dies and
the flat-softmax ablation matches it).

Read is causal: at step t the model reads the buffer, then inserts
x_t, so a token never reads itself.

Eviction (buffer full, N slots): drop the slot whose key is farthest
from the current query key (variant: oldest, --evict oldest).

Diagnostics (read after a forward pass):
  last_key_std — std of the learned sort keys over the batch/sequence;
      ~0 means the keys collapsed and the search is decoration.
  last_mean_search_err — mean |found position - true slot| on MQAR
      probe batches is computed by the trainer, not here.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SKMLayer(nn.Module):
    def __init__(self, d, dv=32, n_slots=64, tau=0.5, evict="farthest",
                 flat=False):
        super().__init__()
        self.d = d
        self.dv = dv
        self.n_slots = n_slots
        self.tau = tau
        self.evict = evict
        self.flat = flat
        self.w_k = nn.Linear(d, 1, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.last_key_std = 0.0
        self.last_mean_buffer = 0.0

    def set_tau(self, tau):
        self.tau = tau

    def _sorted(self, keys, vals):
        """Sort buffer by key. keys (B,n), vals (B,n,dv) -> sorted pair."""
        order = torch.argsort(keys, dim=1)
        return (torch.gather(keys, 1, order),
                torch.gather(vals, 1, order.unsqueeze(-1).expand(-1, -1, self.dv)))

    def _read(self, keys, vals, k_q):
        """Differentiable binary search + soft window read.

        keys/vals are the buffer in insertion order; k_q (B,) is the
        query key. Returns (B, dv) read-outs.
        """
        B, n = keys.shape
        device, dtype = keys.device, keys.dtype
        skeys, svals = self._sorted(keys, vals)
        if self.flat:
            # Ablation: flat softmax over the buffer, same slots, no
            # ordering. If this matches SKM, the sorting added nothing.
            score = (k_q.unsqueeze(1) * skeys) / self.tau
            w = F.softmax(score, dim=1)
            return torch.einsum("bn,bnd->bd", w, svals)
        # Soft interval [lo, hi] over sorted positions, in slot units.
        lo = torch.zeros(B, device=device, dtype=dtype)
        hi = torch.full((B,), float(n - 1), device=device, dtype=dtype)
        n_steps = max(1, int(math.ceil(math.log2(max(n, 2)))))
        idx = torch.arange(n, device=device, dtype=dtype)
        for _ in range(n_steps):
            mid = (lo + hi) / 2.0
            i0 = mid.floor().clamp(0, n - 1).long()
            i1 = (i0 + 1).clamp(0, n - 1)
            frac = (mid - i0.float()).unsqueeze(1)  # (B,1)
            k_mid = (torch.gather(skeys, 1, i0.unsqueeze(1)) * (1 - frac)
                     + torch.gather(skeys, 1, i1.unsqueeze(1)) * frac).squeeze(1)
            go_right = torch.sigmoid((k_q - k_mid) / self.tau)
            lo = go_right * mid + (1 - go_right) * lo
            hi = go_right * hi + (1 - go_right) * mid
        pos = (lo + hi) / 2.0  # (B,)
        # Soft window: gaussian centred on the found slot, sigma ~ 1
        # slot, so the slot and its immediate neighbours are read.
        dist2 = (idx.unsqueeze(0) - pos.unsqueeze(1)) ** 2
        w = F.softmax(-dist2 / 2.0, dim=1)
        return torch.einsum("bn,bnd->bd", w, svals)

    def forward(self, x):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        k_all = self.w_k(x).squeeze(-1)          # (B,T) sort keys
        v_all = self.v_proj(x)                   # (B,T,dv)
        keys = torch.zeros(B, 0, device=device, dtype=dtype)
        vals = torch.zeros(B, 0, self.dv, device=device, dtype=dtype)
        outs = []
        for t in range(T):
            k_q = k_all[:, t]
            if keys.shape[1] == 0:
                outs.append(torch.zeros(B, self.dv, device=device, dtype=dtype))
            else:
                outs.append(self._read(keys, vals, k_q))
            # Insert x_t, evicting if the buffer is full.
            if keys.shape[1] >= self.n_slots:
                if self.evict == "oldest":
                    drop = torch.zeros(B, dtype=torch.long, device=device)
                else:  # farthest from the current query key
                    drop = torch.argmax((keys - k_q.unsqueeze(1)).abs(), dim=1)
                keep = torch.ones(B, keys.shape[1], dtype=torch.bool, device=device)
                keep.scatter_(1, drop.unsqueeze(1), False)
                keys = keys[keep].view(B, -1)
                vals = vals[keep].view(B, -1, self.dv)
            keys = torch.cat([keys, k_all[:, t:t + 1]], dim=1)
            vals = torch.cat([vals, v_all[:, t:t + 1, :]], dim=1)
        out = torch.stack(outs, dim=1)           # (B,T,dv)
        self.last_key_std = float(k_all.std().detach())
        self.last_mean_buffer = float(keys.shape[1])
        return self.o_proj(out)
