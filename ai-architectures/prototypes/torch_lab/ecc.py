"""Emergent Counter via Length Curriculum + Readout Bottleneck (candidate 38).

Same machinery as candidate 36 (two SCM layers in Block form), but the
output head reads ONLY the counter state of the last layer —
[sin(pi*c1), cos(pi*c1), c2] — with no token embedding, no residual
stream and no stack read in the path to the answer. The bottleneck
removes the shortcut 36's residual stream provided, so the gradient
has nowhere else to go: either the counter emerges or parity stays
at chance.

Head-delay correction (found while building, 2026-11-16):
batch_parity puts the label at the final position but the parity is
over all tokens BEFORE it. A counter head reading the state at the
readout position has already absorbed the final token — a random bit
the head cannot see — so an un-delayed bottleneck head is capped at
chance (~50%) no matter how well the counter counts. Candidate 36's
100% only worked because its head also saw the residual stream,
which carries the final token's embedding and lets the head flip the
answer back. The bottleneck removes that correction path, so the
head reads the counter state one step delayed: logits at position t
use the counter after tokens 0..t-1. Strictly causal, still
counter-state-only, and the counter still has to count. The smoke
test runs both delays to show the trap is real (delay 0 should sit
at chance).

head_mode="residual" restores the candidate-36 readout (head on the
final residual stream) — the bottleneck ablation from the spec. With
the residual head, head_delay is ignored.
"""
import math

import torch
import torch.nn as nn

from models import Block
from scm import SCMLayer


class ECCModel(nn.Module):
    def __init__(self, vocab, d=64, max_depth=32, push_dim=16, tau=1.0,
                 head_delay=1, head_mode="bottleneck"):
        super().__init__()
        self.head_delay = head_delay
        self.head_mode = head_mode
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            Block(d, SCMLayer(d, max_depth=max_depth, push_dim=push_dim, tau=tau)),
            Block(d, SCMLayer(d, max_depth=max_depth, push_dim=push_dim, tau=tau)),
        ])
        self.ln = nn.LayerNorm(d)
        if head_mode == "bottleneck":
            self.head = nn.Linear(3, vocab)
        else:  # residual: the candidate-36 readout, for the ablation
            self.head = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        if self.head_mode == "residual":
            return self.head(self.ln(h))
        last = self.layers[-1].mixer
        c1 = last.last_c1  # (B, T), differentiable
        c2 = last.last_c2  # (B, T), differentiable
        if self.head_delay > 0:
            pad = torch.zeros_like(c1[:, :self.head_delay])
            c1 = torch.cat([pad, c1[:, :-self.head_delay]], dim=1)
            pad2 = torch.zeros_like(c2[:, :self.head_delay])
            c2 = torch.cat([pad2, c2[:, :-self.head_delay]], dim=1)
        feats = torch.stack([torch.sin(math.pi * c1),
                             torch.cos(math.pi * c1), c2], dim=-1)
        return self.head(feats)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
