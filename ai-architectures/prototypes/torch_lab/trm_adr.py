"""Candidate 71 — Answer-Disagreement-Gated Latent Reset TRM (TRM-ADR).

trm_attn exactly (SequenceModel [TRMLayer(r=3), attn Block], ~108k)
with the TRM layer replaced by ADRTRMLayer. No new parameters:
the detector reads answer distributions through the model's
existing output head applied to the intermediate latents.

ADRTRMLayer.forward(x, mask=None): (1) z1 = block(z0 + x), one
iteration; record p1 = softmax(head(z1)) at the query positions
(mask == 1 — computed from the batch, never hard-coded);
(2) z2 = block(z1 + x), second iteration; record p2 =
softmax(head(z2)) at the same positions; D_t = 0.5 * sum_v
|p1 - p2| (total variation over the full vocab) per query
position; c = argmax of D_t over the query positions;
(3) z_j <- 0 for all j > c, per batch row; (4) one more
iteration (r_post = 1). Total 3 block applications = trm_attn's
R, no compute confound. The reset touches only the recurrent
latent z — the input x and the attention block still carry the
stored pairs (retrieval survives the flip; the rule does not).
The detector computation is detached: it never changes the
backward graph, so with no_reset=True the model trains EXACTLY
as trm_attn (the probe-only mode).

Diagnostics (read after a forward pass):
  last_change_point — (B,) LongTensor of detected c per row
      (sequence positions, e.g. 22 for the standard switch layout).
  last_disagreement — (B, n_query) detached D_t per query position,
      in increasing-position order.
  last_query_positions — (B, n_query) LongTensor of the query
      positions D_t is aligned to.
  last_disagreement_margin — mean over batch of (D at c - mean D
      at the other query positions).
  last_answer_entropy — mean entropy of p2 at the query positions.
  last_z_delta — mean |z_final - z_prev| (as in TRMLayer).

Ablation hook: set no_reset = True and the layer runs exactly 3
iterations like TRMLayer (reset skipped, same weights) — the
spec's mandatory reset-disabled ablation. Probe hook: the same
flag is the probe-only mode (train as trm_attn, detector logs only).

Construction order is trm_attn's: ADRModel builds the ADR layer's
block and the attn block FIRST (like build_model's [trm(), attn()]
argument, evaluated before SequenceModel.__init__), then emb/head,
then ln — so every shared weight draws the same init as trm_attn
at the same seed. The layer's head is the model's own head,
assigned after construction (same tensor, no new parameters, no
extra RNG draws).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Block, CausalAttention, _base


class ADRTRMLayer(nn.Module):
    def __init__(self, d, r_train=3):
        super().__init__()
        self.d = d
        self.block = Block(d, CausalAttention(d))
        self.r_train = r_train
        self.r_eval = None
        self.last_z_delta = 0.0
        self.head = None  # the model's main output head, assigned by ADRModel
        self.no_reset = False
        self.last_change_point = None
        self.last_disagreement = None
        self.last_query_positions = None
        self.last_disagreement_margin = 0.0
        self.last_answer_entropy = 0.0
        self.last_answer_entropy_per_pos = None

    def forward(self, x, mask=None):
        R = self.r_eval if self.r_eval is not None else self.r_train
        assert R == 3, "TRM-ADR holds total compute at R=3 (2 + reset + 1)"
        B, T, _ = x.shape
        z = torch.zeros_like(x)
        # (1) r_pre = 2 iterations.
        z1 = self.block(z + x)
        z2 = self.block(z1 + x)
        # (2) answer disagreement at the query positions.
        c = None
        if mask is not None and self.head is not None:
            with torch.no_grad():
                # Query positions per row (rows share the layout in
                # this run's tasks, but read them per row anyway).
                rows = []
                max_nq = 0
                for b in range(B):
                    qp = (mask[b] > 0).nonzero(as_tuple=True)[0]
                    rows.append(qp)
                    max_nq = max(max_nq, qp.numel())
                # Pad rows to a common count with the last position
                # (padding entries get D = -inf so they never win).
                qidx = torch.zeros(B, max_nq, dtype=torch.long,
                                   device=x.device)
                valid = torch.zeros(B, max_nq, dtype=torch.bool,
                                    device=x.device)
                for b, qp in enumerate(rows):
                    qidx[b, :qp.numel()] = qp
                    valid[b, :qp.numel()] = True
                p1 = F.softmax(self.head(z1), dim=-1)
                p2 = F.softmax(self.head(z2), dim=-1)
                p1q = p1.gather(1, qidx.unsqueeze(-1).expand(
                    -1, -1, p1.size(-1)))
                p2q = p2.gather(1, qidx.unsqueeze(-1).expand(
                    -1, -1, p2.size(-1)))
                d = 0.5 * (p1q - p2q).abs().sum(-1)  # (B, nq)
                d = d.masked_fill(~valid, float("-inf"))
                self.last_disagreement = d.detach().clone()
                self.last_query_positions = qidx.detach().clone()
                c_idx = d.argmax(dim=-1)  # (B,) index into qidx
                c = qidx.gather(1, c_idx.unsqueeze(1)).squeeze(1)
                self.last_change_point = c.detach().clone()
                d_valid = d.masked_fill(~valid, 0.0)
                n_valid = valid.sum(dim=-1).clamp(min=1)
                d_at_c = d.gather(1, c_idx.unsqueeze(1)).squeeze(1)
                d_else = (d_valid.sum(dim=-1) - d_at_c) / (n_valid - 1).clamp(min=1)
                self.last_disagreement_margin = float(
                    (d_at_c - d_else).mean())
                ent = -(p2q.clamp(min=1e-9) * p2q.clamp(min=1e-9).log()).sum(-1)
                ent = ent.masked_fill(~valid, 0.0)
                self.last_answer_entropy_per_pos = ent.detach().clone()
                self.last_answer_entropy = float(
                    (ent.sum(dim=-1) / n_valid).mean())
            # (3) reset the latent past c (detached decision).
            if not self.no_reset:
                j = torch.arange(T, device=x.device).unsqueeze(0)  # (1,T)
                keep = (j <= c.unsqueeze(1)).to(z2.dtype).unsqueeze(-1)
                z = z2 * keep
            else:
                z = z2
        else:
            self.last_change_point = None
            self.last_disagreement = None
            self.last_query_positions = None
            self.last_disagreement_margin = 0.0
            self.last_answer_entropy = 0.0
            self.last_answer_entropy_per_pos = None
            z = z2
        # (4) r_post = 1 iteration.
        prev = z
        z = self.block(z + x)
        self.last_z_delta = float((z - prev).abs().mean().detach())
        return z


class ADRModel(nn.Module):
    """trm_attn with the ADR layer: [ADRTRMLayer(r=3), attn Block],
    same emb/head/ln, no new parameters. Init order matches
    trm_attn exactly (emb/head, then blocks, then ln)."""

    def __init__(self, vocab, d=64):
        super().__init__()
        self.kind = "trm_adr"
        # Construction order mirrors build_model("trm_attn") exactly:
        # build_model evaluates [trm(), attn()] BEFORE
        # SequenceModel.__init__ creates emb/head, so the blocks draw
        # first, then emb/head, then ln. Same order here.
        self.adr = ADRTRMLayer(d, r_train=3)
        self.attn = Block(d, CausalAttention(d))
        self.emb, self.head = _base(vocab, d)
        self.ln = nn.LayerNorm(d)
        self.adr.head = self.head

    def forward(self, x, mask=None):
        h = self.emb(x)
        h = self.adr(h, mask=mask)
        h = self.attn(h)
        return self.head(self.ln(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
