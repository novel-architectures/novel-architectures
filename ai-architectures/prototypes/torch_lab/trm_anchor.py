"""Candidate 78 — Anchor Shared TTT State (matrix 25).

trm_ttt exactly ([TRMLayer, TTT] — ONE TTT layer, models.py:1546),
with the TTT layer's fast-weight state W shared: the TTT layer writes
W once per forward (its chunk update rule, unchanged) and BOTH layers
read it through learned low-rank read maps.

Builder's resolutions (spec inconsistencies, recorded not hidden):
1. The spec writes R_l as a d x d map (64x64, "~2k params" from
   2 x 2 x 64 x 8), but W is dk x dv = 32x32, and the spec's own
   formula is "(R_l W) applied to the layer's query" — a 64x64 R_l
   cannot left-multiply a 32x32 W. The maps are therefore 32x32,
   low-rank rank 8, R_l = I + U_l V_l (U 32x8, V 8x32: 512 params
   per map, 1024 total). Total params 99,905 + 1,024 + 1 (gate) =
   100,930 <= ~102k — the re-barred ceiling holds with room.
2. Identity init ("at init the model IS trm_ttt") cannot hold for
   the second reader as literally written: the TRM read term is
   nonzero at init whenever W is nonzero. So the TRM read passes
   through a zero-initialised scalar gate g (1 param): at init g=0
   and the model IS trm_ttt exactly (the TTT read through R_1=I is
   also exact). The gate value is reported as a diagnostic.
3. The TRM layer has no query projection of its own, and a new one
   (64x32 = 2,048 params) would break the ceiling — so the TRM read
   reuses the TTT layer's q_proj on the TRM layer's input, and the
   TTT layer's o_proj for the read output. The read maps are the
   only new parameters, as the spec demands.

Single writer, enforced by construction: only AnchorTTTLayer's
forward updates W (per chunk, counted in last_write_count); the TRM
layer only reads last_W (its last_write_count stays 0). The trainer
asserts this.
"""
import math

import torch
import torch.nn as nn

from models import Block, CausalAttention, SequenceModel, TTTFastWeightLayer

RANK = 8
DK = 32
DV = 32


class AnchorTTTLayer(TTTFastWeightLayer):
    """TTT layer with a learned low-rank read map R_1 = I + U_1 V_1
    on the shared fast weight W. Write rule unchanged (chunk
    gradient + slow consolidation); the per-chunk read is
    q @ (R_1 W). The final W is exposed as last_W for the second
    reader. At init U=0 so R_1 = I and the layer IS the parent."""

    def __init__(self, d, dk=DK, dv=DV, chunk=16, rank=RANK,
                 causal_ttt=False):
        super().__init__(d, dk=dk, dv=dv, chunk=chunk,
                         causal_ttt=causal_ttt)
        self.rank = rank
        self.map_U = nn.Parameter(torch.zeros(dk, rank))
        self.map_V = nn.Parameter(torch.randn(rank, dk) * 0.02)
        self.last_W = None
        self.last_write_count = 0

    def read_map(self):
        return (torch.eye(self.dk, device=self.map_U.device,
                          dtype=self.map_U.dtype)
                + self.map_U @ self.map_V)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        lr = torch.exp(self.log_lr)
        R = self.read_map()
        W = torch.zeros(B, self.dk, self.dv, device=x.device,
                        dtype=x.dtype)
        slow = torch.zeros(B, self.dk, self.dv, device=x.device,
                           dtype=x.dtype)
        outs = []
        writes = 0
        for start in range(0, T, self.chunk):
            end = min(start + self.chunk, T)
            kc = k[:, start:end]
            vc = v[:, start:end]
            qc = q[:, start:end]
            if self.causal_ttt:
                # Causal read (101 leak fix, same as the parent):
                # read R @ W from the previous chunk only.
                RW = torch.einsum("kl,bld->bkd", R, W)
                o = torch.einsum("bck,bkd->bcd", qc, RW)
                outs.append(o)
            resid = torch.einsum("bck,bkd->bcd", kc, W) - vc
            grad = (2.0 / (kc.size(1) * self.dv)) * torch.einsum(
                "bck,bcd->bkd", kc, resid)
            W = W - lr * grad
            writes += 1
            slow = 0.9 * slow + 0.1 * W
            W = 0.5 * W + 0.5 * slow
            if not self.causal_ttt:
                # Read through the layer's own map: q @ (R_1 W).
                RW = torch.einsum("kl,bld->bkd", R, W)
                o = torch.einsum("bck,bkd->bcd", qc, RW)
                outs.append(o)
        self.last_W = W
        self.last_write_count = writes
        o = torch.cat(outs, dim=1)
        return self.o_proj(o)


class AnchorTRMLayer(nn.Module):
    """TRM recursion (as TRMLayer) + one read of the shared TTT state
    W through R_2 = I + U_2 V_2 (rank 8), added residually after the
    recursion and gated by a zero-init scalar. The read reuses the
    TTT layer's q_proj / o_proj (see module docstring). This layer
    NEVER writes W: it has no write code and last_write_count = 0."""

    def __init__(self, d, r_train=3, rank=RANK):
        super().__init__()
        self.d = d
        self.block = Block(d, CausalAttention(d))
        self.r_train = r_train
        self.r_eval = None
        self.map_U = nn.Parameter(torch.zeros(DK, rank))
        self.map_V = nn.Parameter(torch.randn(rank, DK) * 0.02)
        self.read_gate = nn.Parameter(torch.tensor(0.0))
        self.last_z_delta = 0.0
        self.last_write_count = 0  # read-only by construction

    def read_map(self):
        return (torch.eye(DK, device=self.map_U.device,
                          dtype=self.map_U.dtype)
                + self.map_U @ self.map_V)

    def forward(self, x, shared_W=None, ttt_mixer=None):
        R = self.r_eval if self.r_eval is not None else self.r_train
        z = torch.zeros_like(x)
        prev = None
        for _ in range(R):
            prev = z
            z = self.block(z + x)
        self.last_z_delta = float((z - prev).abs().mean().detach()) \
            if prev is not None else 0.0
        if shared_W is not None and ttt_mixer is not None:
            # Second reader: query from this layer's input through
            # the TTT layer's query projection, read (R_2 W), out
            # through the TTT layer's o_proj, gated (0 at init).
            q2 = ttt_mixer.q_proj(x) / math.sqrt(DK)
            R2 = self.read_map()
            R2W = torch.einsum("kl,bld->bkd", R2, shared_W)
            read = torch.einsum("bck,bkd->bcd", q2, R2W)
            z = z + self.read_gate * ttt_mixer.o_proj(read)
        return z


class AnchorModel(SequenceModel):
    """trm_ttt stack with the shared state threaded from layer 1 to
    layer 2 (SequenceModel's forward passes one tensor; the shared
    W rides alongside it here)."""

    def forward(self, x):
        h = self.emb(x)
        h = self.layers[0](h)  # Block(AnchorTTTLayer)
        ttt_mixer = self.layers[0].mixer
        h = self.layers[1](h, shared_W=ttt_mixer.last_W,
                           ttt_mixer=ttt_mixer)
        return self.head(self.ln(h))


def build_trm_anchor(vocab, d=64, chunk=16):
    ttt = Block(d, AnchorTTTLayer(d, chunk=chunk))
    trm = AnchorTRMLayer(d, r_train=3)
    return AnchorModel(vocab, d, [ttt, trm], "trm_anchor")
