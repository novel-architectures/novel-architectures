"""Candidate 72 — Anti-Diagonal Reversal Attention (matrix 23).

The reversal column alone: one Block from models.py (the flat
transformer's block, d=64) whose mixer is AntiDiagAttention — manual
multi-head causal attention with one addition: a learned bias table
B[s] on the attention logits, where s = i + j is the SUM of the key
and query positions. In batch_reversed_copy the input occupies
positions 0-15, the filler 16-47, the cue 48, and the output targets
are y[48..63] = rev, so output position j must emit seq[63-j]: the
correct input position is i = 63 - j, i.e. i + j = 63. A bias table
that peaks at s = 63 makes the read attend to exactly the input
position that is the reverse of the output position.

B has 127 scalars (s in 0..126 for T=64), zero-initialised — at init
this column IS a plain one-block transformer, and the reversal bias
can only be learned, never assumed. No gold schedule anywhere: no
teacher forcing, no aux action loss, no entropy floor, no probe, no
trigger, no controller at all. Task loss alone shapes B.

BUILD NOTE (spec correction): the spec says the model could solve
reversal "through absolute position embeddings" instead of the bias.
That alternative does not exist in this harness — SequenceModel has
NO positional embedding at all (token embedding only); the only
position signal the base model sees is the causal mask shape. So B
is the model's only absolute-position signal, which strengthens the
mechanism diagnostic: if the gate passes with mass >= 50% on the
anti-diagonal, the bias is doing the reversal, because there is no
other absolute-position device in the model to do it instead.

The mixer is manual (not nn.MultiheadAttention) because the bias
must be added to the logits and the attention weights read out for
the diagnostic — MultiheadAttention with need_weights=False exposes
neither.
"""
import math

import torch
import torch.nn as nn

from models import Block


class AntiDiagAttention(nn.Module):
    """Multi-head causal attention + learned pair-sum bias B[q+k].

    B is shared across heads (one table, 127 scalars, zero-init).
    last_attn_weights holds the mean-over-heads weights of the last
    forward call (detached), shape (B, T, T), for the diagnostic.
    """

    def __init__(self, d, n_heads=4, t_max=64):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.bias_table = nn.Parameter(torch.zeros(2 * t_max - 1))
        self.t_max = t_max
        self.last_attn_weights = None

    def forward(self, x):
        B, T, _ = x.shape
        H, dh = self.n_heads, self.d_head
        q = self.q_proj(x).view(B, T, H, dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        # Pair-sum bias: S[q, k] = q + k, B[S] added to every head.
        idx = torch.arange(T, device=x.device)
        s = idx[:, None] + idx[None, :]
        scores = scores + self.bias_table[s][None, None, :, :]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                     device=x.device), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        self.last_attn_weights = w.mean(dim=1).detach()
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, self.d)
        return self.o_proj(out)


class Rev72Model(nn.Module):
    """One Block + 16-way rcopy head. No positional embedding (same
    as the flat transformer in this harness)."""

    def __init__(self, vocab=16, d=64):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.block = Block(d, AntiDiagAttention(d))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.emb(x)
        h = self.block(h)
        return self.head(self.ln(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def bias_table(self):
        return self.block.mixer.bias_table.detach()
