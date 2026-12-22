"""Candidate 73 — Rule-Gated Answer Transform TRM (TRM-RGT).

trm_attn exactly ([TRMLayer r=3, attn Block], ~108k params) with the
read-out changed: at each query position the model computes the answer
distribution p = softmax(head(z)) as before, and also p_shift — p
rolled by +1 over vocab entries 0..61 (mod 62, so 61 -> 0; entries
62/63, the flip/separator tokens, are never answers and are left
unchanged). A gate g_t = sigmoid(w.z_t + b) — one linear head on the
final latent (65 new parameters: 64 weights + 1 bias, bias init -2.0
so the gate starts at ~0.12, mostly identity) — mixes them:
answer = (1-g_t).p + g_t.p_shift. Loss is the ordinary task CE on the
mixed distribution at the masked positions. No aux loss, no gold
labels, no change-point detection, no surprise, no disagreement, no
reset: part-1 answers supervise g -> 0 and part-2 answers supervise
g -> 1, through the task loss alone.

The gate and the roll apply at the read-out only — the TRM recursion
itself is untouched, total iterations stay 3 = control's R, so a win
cannot be a compute win. (The mix is computed for all positions, as
the harness scores logits everywhere, but the loss only ever sees
masked positions, so the gate only ever learns from answer error.)

forward() returns log(answer distribution) — the trainer scores it
with masked NLL, which is CE on the mixed distribution. argmax of
the log-mixed distribution is the model's answer, same as argmax of
the logits in the stock harness.

gate_force (None | 0.0 | 1.0): eval-only override for the falsifier's
gate-forced ablations — g forced to 0 must drop part-2 accuracy by
>= 30 pts, g forced to 1 must drop part-1 by >= 30 pts, on the same
trained weights, no retraining.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Block, CausalAttention, TRMLayer, _base


class TRMRGTModel(nn.Module):
    def __init__(self, vocab=64, d=64):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.emb, self.head = _base(vocab, d)
        self.layers = nn.ModuleList(
            [TRMLayer(d, r_train=3), Block(d, CausalAttention(d))])
        self.ln = nn.LayerNorm(d)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.gate_force = None
        self.last_gate = None

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        z = self.ln(h)
        logits = self.head(z)
        p = F.softmax(logits, dim=-1)
        p_shift = p.clone()
        # roll entries 0..61 by +1 (mod 62); 62/63 copied unchanged.
        p_shift[..., :62] = torch.roll(p[..., :62], shifts=1, dims=-1)
        if self.gate_force is None:
            g = torch.sigmoid(self.gate(z))  # (B, T, 1)
        else:
            g = torch.full((x.size(0), x.size(1), 1), self.gate_force,
                           dtype=z.dtype, device=z.device)
        mixed = (1 - g) * p + g * p_shift
        self.last_gate = g.detach()
        return torch.log(mixed.clamp(min=1e-12))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
