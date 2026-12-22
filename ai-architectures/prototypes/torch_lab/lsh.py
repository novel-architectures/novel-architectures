"""Locality-Sensitive Hash Memory layer (candidate 42).

Every recall candidate so far retrieves the same way: a softmax
over EVERYTHING stored — all positions (attention), the whole stack
(39), the whole phase field (37), all keys (35). That is exactly
what collapses when the pair count grows: 39's MQAR pair sweep
falls 91.6% at 4 pairs to 16.9% at 64, 37's falls 58.8% to 4.3%.
The softmax saturates, the keys collapse late (39's MQAR run: late
key spread 0.0), and the read stops discriminating.

This layer changes the retrieval mechanism itself: hash the key
into a bucket, and retrieve only from that bucket. Each key is
projected through 4 fixed random hyperplanes into a bucket id
(4 bits, 16 buckets); a write appends (key, value + positional
embedding) to that bucket; a read hashes the query the same way
and attends only over the bucket's contents. The retrieval set is
bounded — about pairs/buckets items — no matter how long the
sequence gets, so the softmax inside a bucket stays sharp at
exactly the pair counts where every previous candidate collapsed.

Variant 1 (this file): FIXED hash — the hyperplanes are frozen
random normals, the hash is a pure function of the key, nothing
to learn, so a failure is a mechanism failure, not a training
failure. Variant 2 (learned hash) only if variant 1 passes smoke
but fails the headline on collisions.

Design notes (deviations / choices made while building):
- The spec writes W_h as "(d -> 4 bits)" and "bucket id = bits of
  sign(W_h . key)". W_h is applied to the KEY vector (key_dim),
  not the trunk state: W_h is (4, key_dim), bucket = sum of the
  sign bits. The query is hashed with the same W_h (query and key
  share the key space).
- CORRECTION (found in the smoke test, same structural problem as
  37): a write keyed on the CURRENT token cannot be retrieved by
  its pair key. At layer 1 the write at the value position keys on
  emb(value) while the query keys on emb(key) — two independent
  random tokens, so the hash can never align (smoke hit rate
  5.6%, i.e. random 1/16, read entropy 0.22 nats confident on the
  wrong item). The fix, exactly 37's: the write at step t binds
  the PREVIOUS token's state (the key token) to the current token's
  value — key = key_proj(x_{t-1}), value = value_proj(x_t). And
  the query and key share ONE projection (tied): "hash the query
  the same way" is then literally true, and at layer 1 the hit
  rate is 100% by construction (write key and query are the same
  vector). Without the tie, two independently-trained projections
  would have to coincide by luck. Layer 2's hit rate is not
  guaranteed by construction (its inputs carry history), so the
  hit-rate diagnostic is judged on the best layer — the retrieval
  layer — with per-layer rates reported alongside.
- The hash is computed on DETACHED keys/queries: bucket assignment
  is a hard routing decision with no gradient, as the spec intends
  ("nothing to learn"). Gradients still flow into key_proj through
  the stored keys participating in the read softmax, and into
  value_proj / pos_emb through the read values.
- Writes happen at EVERY step (spec-literal "at each step, append").
  That makes the spec's "mean load 4 at 64 pairs" optimistic: an
  MQAR-64 sequence is 193 tokens, so mean load is ~12 per bucket
  against capacity 8 — FIFO eviction of older items WILL happen at
  64 pairs. The eviction count diagnostic reports it; if evictions
  kill the 64-pair sweep, that is a finding about the mechanism,
  not a bug to hide. At 8 pairs (the hit-rate gate) mean load is
  ~1.6, so no eviction pressure there.
- Read happens AFTER the write at the same step, as in 39 — the
  read sees the just-written item. Its value encodes the current
  token, not the answer, so this cannot leak the target.
- FIFO eviction inside a bucket is a shift + insert (differentiable
  w.r.t. the values, like 39's soft shifts); only the bucket choice
  is hard.
- Values carry a small learned positional embedding (spec), since
  the hash itself has no notion of order.

Ablations (eval-time, same weights):
  ablate_read: the bucket read is replaced by zeros. If MQAR stays
      solved, the hash read was decoration — kill the mechanism.

Diagnostics (read after a forward pass):
  last_occupancy_hist — writes per bucket over the forward (16,).
  last_max_bucket_share — largest bucket's share of all writes.
      > 0.5 means the hash collapsed (the mechanism is dead).
      NOTE: on the copy task this number is confounded — the delay
      filler is one token repeated 32/65 positions, so its bucket
      alone is ~49% of writes. Judge occupancy on MQAR (uniform
      tokens) or on the embedding hash-spread probe in train_lsh.py
      (hash_spread_share_layer1), which hashes each vocabulary key
      once and is task-independent.
  last_evictions — fraction of writes that evicted an item (bucket
      already at capacity).
  last_read_entropy — mean entropy of the read weights in nats
      (max ln 8 = 2.08). Low = the read picks one item.
  last_key_spread — mean pairwise cosine similarity of stored keys
      over occupied slots (same definition as 39). > 0.9 = collapse.
  last_write_buckets / last_read_buckets — (B, T) detached bucket
      ids per step; train_lsh.py uses them for the bucket hit-rate
      diagnostic (read bucket == target item's write bucket).
  last_mean_load — mean items per bucket at end of sequence.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSHLayer(nn.Module):
    def __init__(self, d, n_buckets=16, capacity=8, key_dim=16,
                 val_dim=16, n_bits=4, max_pos=256):
        super().__init__()
        self.d = d
        self.n_buckets = n_buckets
        self.capacity = capacity
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.n_bits = n_bits
        self.ablate_read = False
        # ONE key projection, shared by write key and query (tied):
        # "hash the query the same way" is literally true only if
        # the query is the same function of the same state as the
        # key. Two independent projections would have to coincide
        # by luck (see the correction note in the module docstring).
        self.key_proj = nn.Linear(d, key_dim, bias=False)
        self.value_proj = nn.Linear(d, val_dim, bias=False)
        self.pos_emb = nn.Embedding(max_pos, val_dim)
        self.read_proj = nn.Linear(val_dim, d, bias=False)
        # Fixed random hyperplanes, frozen: W_h (n_bits, key_dim).
        W_h = torch.randn(n_bits, key_dim) / math.sqrt(key_dim)
        self.register_buffer("W_h", W_h)
        self.last_occupancy_hist = [0.0] * n_buckets
        self.last_max_bucket_share = 0.0
        self.last_evictions = 0.0
        self.last_read_entropy = 0.0
        self.last_key_spread = 0.0
        self.last_mean_load = 0.0
        self.last_write_buckets = None
        self.last_read_buckets = None

    def set_ablate(self, read=False):
        self.ablate_read = read

    def _hash(self, k):
        """bucket id (B,) from a key/query vector (B, key_dim)."""
        bits = (k @ self.W_h.T) > 0  # (B, n_bits)
        shifts = torch.arange(self.n_bits, device=k.device)
        return (bits.long() * (1 << shifts)).sum(dim=-1)

    def _key_spread(self, K, O):
        """Mean pairwise cosine similarity of keys in occupied slots,
        over the flattened bucket x capacity slots. Returns 0.0 when
        fewer than 2 slots are occupied anywhere."""
        B = K.size(0)
        Kf = K.reshape(B, -1, self.key_dim)
        Of = O.reshape(B, -1)
        occ = Of > 0.5
        if int(occ.sum(dim=1).min()) < 2:
            return 0.0
        Kn = Kf / Kf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        sim = torch.einsum("bik,bjk->bij", Kn, Kn)
        pair = occ.unsqueeze(1) & occ.unsqueeze(2)
        idx = torch.arange(Kf.size(1), device=Kf.device)
        pair = pair & (idx.unsqueeze(0) < idx.unsqueeze(1)).unsqueeze(0)
        n = pair.sum(dim=(1, 2)).clamp(min=1)
        return float((sim * pair).sum(dim=(1, 2)).div(n).mean().detach())

    def forward(self, x):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        K = torch.zeros(B, self.n_buckets, self.capacity, self.key_dim,
                        device=device, dtype=dtype)
        V = torch.zeros(B, self.n_buckets, self.capacity, self.val_dim,
                        device=device, dtype=dtype)
        O = torch.zeros(B, self.n_buckets, self.capacity,
                        device=device, dtype=dtype)
        idx = torch.arange(B, device=device)
        pos = torch.arange(T, device=device)
        outs = []
        read_ent_sum = 0.0
        evict_count = 0
        write_hist = torch.zeros(self.n_buckets, device=device, dtype=dtype)
        write_buckets = []
        read_buckets = []
        prev_xt = torch.zeros(B, self.d, device=device, dtype=dtype)
        for t in range(T):
            xt = x[:, t]
            # Write key binds the PREVIOUS token's state (the key
            # token) to the current token's value — see the
            # correction note in the module docstring. At t=0 the
            # previous state is zero, so the first write lands in
            # bucket 0 (W_h . 0 = 0, all bits False).
            k_t = self.key_proj(prev_xt)
            q_t = self.key_proj(xt)
            v_t = self.value_proj(xt) + self.pos_emb(pos[t])
            b_w = self._hash(k_t.detach())
            b_r = self._hash(q_t.detach())
            write_buckets.append(b_w.detach())
            read_buckets.append(b_r.detach())
            with torch.no_grad():
                write_hist += torch.bincount(
                    b_w, minlength=self.n_buckets).float()
                evict_count += int(
                    (O[idx, b_w].sum(dim=-1) >= self.capacity).sum())
            # --- FIFO write into bucket b_w: shift down, insert at 0 ---
            K_new = K.clone()
            K_new[idx, b_w, 1:, :] = K[idx, b_w, :-1, :]
            K_new[idx, b_w, 0, :] = k_t
            V_new = V.clone()
            V_new[idx, b_w, 1:, :] = V[idx, b_w, :-1, :]
            V_new[idx, b_w, 0, :] = v_t
            O_new = O.clone()
            O_new[idx, b_w, 1:] = O[idx, b_w, :-1]
            O_new[idx, b_w, 0] = 1.0
            K, V, O = K_new, V_new, O_new
            # --- bucketed read ---
            if self.ablate_read:
                read = torch.zeros(B, self.val_dim, device=device, dtype=dtype)
            else:
                Kb = K[idx, b_r]       # (B, cap, key_dim)
                Vb = V[idx, b_r]       # (B, cap, val_dim)
                Ob = O[idx, b_r]       # (B, cap)
                scores = torch.einsum("bk,bck->bc", q_t / math.sqrt(self.key_dim), Kb)
                scores = scores.masked_fill(Ob < 0.5, -1e9)
                weights = torch.softmax(scores, dim=-1) * Ob
                mass = weights.sum(dim=-1, keepdim=True)
                weights = weights / mass.clamp(min=1e-6)
                weights = weights * (mass > 1e-6).float()
                read = torch.einsum("bc,bcv->bv", weights, Vb)
                with torch.no_grad():
                    ent = -(weights.clamp(min=1e-9) * weights.clamp(min=1e-9).log()).sum(-1)
                    read_ent_sum += float(ent.mean())
            outs.append(self.read_proj(read))
            prev_xt = xt
        n = float(T)
        self.last_read_entropy = read_ent_sum / n
        self.last_evictions = evict_count / (B * T)
        hist = write_hist.detach().float()
        self.last_occupancy_hist = [float(v) for v in hist]
        total = hist.sum().clamp(min=1.0)
        self.last_max_bucket_share = float(hist.max() / total)
        self.last_key_spread = self._key_spread(K, O)
        self.last_mean_load = float(O.sum(dim=(1, 2)).mean().detach())
        self.last_write_buckets = torch.stack(write_buckets, dim=1)
        self.last_read_buckets = torch.stack(read_buckets, dim=1)
        return torch.stack(outs, dim=1)
