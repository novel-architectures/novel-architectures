"""Candidate 69 — Surprise-Gated Latent Reset TRM (TRM-SGR).

trm_attn exactly (SequenceModel [TRMLayer(r=3), attn Block], ~108k)
plus: the TRM layer is replaced by SGRTRMLayer, and an aux head
Linear(d, vocab) (4,160 params) reads the latent. Total ~112k.

SGRTRMLayer.forward(x, tokens): (1) one recursion iteration
(r_pre = 1): z1 = block(z0 + x); (2) surprise s_t = CE(aux_head
(z1_{t-1}), tokens_t) per target position t = 1..T-1 — the aux
head's next-token prediction error on the latent after one
iteration, detached for the reset decision; (3) c = argmax of s_t
over the query region (target positions >= query_start =
2*n_pairs+1, set by the trainer; 17 for the standard switch/MQAR
layout — the separator sits before it and is excluded); (4)
z_j <- 0 for all j > c, per batch row; (5) two more iterations
(r_post = 2). Total 3 block applications = trm_attn's R, no
compute confound. The reset touches only the recurrent latent z
— the input x and the attention block still carry the stored
pairs (retrieval survives the flip; the rule does not).

Diagnostics (read after a forward pass):
  last_change_point — (B,) LongTensor of detected c per row.
  last_surprise_margin — mean over batch of (max s over the query
      region - median s over the region).
  last_z_delta — mean |z_final - z_prev| (as in TRMLayer).
  last_aux_loss — differentiable mean next-token CE of the aux
      head over all positions (the trainer adds 0.1 * it).
  last_surprise — (B, T-1) detached per-position surprise.

Ablation hook: set no_reset = True and the layer runs exactly 3
iterations like TRMLayer (reset skipped, same weights) — the
spec's mandatory reset-disabled ablation.

Construction order is trm_attn's: the SGR layer's block, then the
attn block, then emb/head, with the aux head created LAST, so
every shared weight draws the same init as trm_attn at the same
seed. The aux head is created by SGRModel and assigned to the
layer after construction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Block, CausalAttention, _base


class SGRTRMLayer(nn.Module):
    def __init__(self, d, r_train=3):
        super().__init__()
        self.d = d
        self.block = Block(d, CausalAttention(d))
        self.r_train = r_train
        self.r_eval = None
        self.last_z_delta = 0.0
        self.aux_head = None  # Linear(d, vocab), assigned by SGRModel
        self.no_reset = False
        self.query_start = 17  # 2*n_pairs+1; trainer sets per task
        self.last_change_point = None
        self.last_surprise_margin = 0.0
        self.last_aux_loss = None
        self.last_surprise = None

    def forward(self, x, tokens=None):
        R = self.r_eval if self.r_eval is not None else self.r_train
        assert R == 3, "TRM-SGR holds total compute at R=3 (1 + reset + 2)"
        B, T, _ = x.shape
        z = torch.zeros_like(x)
        # (1) r_pre = 1 iteration.
        z1 = self.block(z + x)
        # (2) surprise from the aux head on z1 (next-token CE,
        # target-indexed: s_t predicts tokens_t from z1_{t-1}).
        c = None
        if tokens is not None and self.aux_head is not None:
            aux_logits = self.aux_head(z1[:, :-1])  # (B, T-1, vocab)
            s = F.cross_entropy(
                aux_logits.reshape(-1, aux_logits.size(-1)),
                tokens[:, 1:].reshape(-1), reduction="none"
            ).reshape(B, T - 1)  # s[:, t-1] predicts tokens[:, t]
            self.last_aux_loss = s.mean()
            self.last_surprise = s.detach()
            # (3) change point: argmax over the query region
            # (target positions >= query_start).
            qs = max(1, self.query_start)
            region = s[:, qs - 1:]  # s index t-1 for target t
            with torch.no_grad():
                c = region.argmax(dim=-1) + qs  # (B,) target positions
                med = region.median(dim=-1).values
                self.last_surprise_margin = float(
                    (region.max(dim=-1).values - med).mean())
            self.last_change_point = c.detach().clone()
            # (4) reset the latent past c (detached decision).
            if not self.no_reset:
                j = torch.arange(T, device=x.device).unsqueeze(0)  # (1,T)
                keep = (j <= c.unsqueeze(1)).to(z1.dtype).unsqueeze(-1)
                z = z1 * keep
            else:
                z = z1
        else:
            self.last_aux_loss = None
            self.last_surprise = None
            self.last_change_point = None
            self.last_surprise_margin = 0.0
            z = z1
        # (5) r_post = 2 iterations.
        prev = z
        for _ in range(2):
            prev = z
            z = self.block(z + x)
        self.last_z_delta = float((z - prev).abs().mean().detach())
        return z


class SGRModel(nn.Module):
    """trm_attn with the SGR layer: [SGRTRMLayer(r=3), attn Block],
    same emb/head/ln, plus the aux head (created last so shared
    inits match trm_attn at the same seed)."""

    def __init__(self, vocab, d=64):
        super().__init__()
        self.kind = "trm_sgr"
        self.sgr = SGRTRMLayer(d, r_train=3)
        self.attn = Block(d, CausalAttention(d))
        self.emb, self.head = _base(vocab, d)
        self.ln = nn.LayerNorm(d)
        self.aux_head = nn.Linear(d, vocab)
        self.sgr.aux_head = self.aux_head

    def forward(self, x):
        h = self.emb(x)
        h = self.sgr(h, tokens=x)
        h = self.attn(h)
        return self.head(self.ln(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
