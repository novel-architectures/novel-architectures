"""Candidate 57 — Per-Slot Read RMC (candidate 51 + content-addressed read).

46/51's RMCLayer unchanged EXCEPT the read: `h_t + mean(slots)` becomes
a per-slot content-addressed attention (q = W_q h_t over slot keys/
values) when read="perslot"; read="mean" reproduces 51 exactly.
Original candidate-46 header follows:
Candidate 46 — Relational Memory Core (slots that talk to each other).

A fixed matrix of N=8 memory slots x d=64, updated every step by
multi-head dot-product attention BETWEEN the slots themselves (plus
the current input), then a gated (LSTM-style) write of the whole
matrix — Santoro et al., arXiv:1806.01822. The build is one causal
attention layer (input encoding, as in the flat transformer) plus one
RMC layer as the memory. At each position t the RMC takes the trunk
hidden state h_t and the previous slot matrix M_{t-1}, runs 2-head
attention over the N+1 rows [M_{t-1}; h_t], applies a row-wise MLP,
and writes back through per-slot input/forget gates
(M_t = f * M_{t-1} + i * candidate). The layer output at t is
h_t + mean_slots(M_t) — the trunk signal is preserved, so a dead
memory degrades to the transformer rather than to nothing.

Standalone file (same pattern as knn.py / hopfield.py): RMCLayer is
NOT added to models.py, to avoid clobbering a shared file Cosmo may
edit.

Structural note (same class as the 37/42 previous-token binding
fix, checked while building): the write at step t binds the trunk
hidden state h_t — which has seen tokens up to t — into the slots.
A query at a later position q reads slots written from positions
< q, and the trunk is causal, so no answer can leak into a slot
before its query arrives. The input row's attention output is
discarded after attention (it served as context, not as a slot),
so the query position's own hidden state never becomes a stored
item it could trivially match.

No-interaction ablation: with the flag set, each slot attends only
to itself and the input row — slots update independently, a gated
slot memory with no relational step. If the ablated model matches
the full model on 2-hop, the interaction did nothing.

Candidate 51 (Slot-Diversity RMC) adds an optional diversity
penalty to this exact layer: L_div = mean pairwise cos^2 between
slots, added to the loss as div_lambda * L_div (see train_rmc_div.py).
div_lambda defaults to 0.0, in which case the layer is bit-identical
to candidate 46 (the penalty is not even computed). The penalty is
the mechanism as specified — it breaks the symmetry trap by charging
the optimiser for aligned slots on every step — not a crutch for a
different mechanism.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMCLayer(nn.Module):
    """Relational Memory Core layer. Sequential over T; input h is
    (B, T, d) trunk hidden states. Returns (B, T, d) =
    h_t + mean_slots(M_t) at each position."""

    def __init__(self, d, n_slots=8, n_heads=2, div_lambda=0.0,
                 read="perslot"):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_slots = n_slots
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        # Candidate 57: the read. "mean" = 46/51 (h + mean slots);
        # "perslot" = per-slot content-addressed read (one head over
        # 8 slots: q from h_t, K/V from slots). ~3d^2 new params.
        self.read = read
        self.rq_proj = nn.Linear(d, d, bias=False)
        self.rk_proj = nn.Linear(d, d, bias=False)
        self.rv_proj = nn.Linear(d, d, bias=False)
        self._ablate_read = False
        # Candidate 51: explicit slot-diversity penalty weight. 0.0 =
        # candidate 46 exactly (penalty not computed, no graph change).
        self.div_lambda = div_lambda
        # Learned initial slot matrix (small random).
        self.M0 = nn.Parameter(torch.randn(n_slots, d) * 0.1)
        # SPEC CORRECTION (smoke run 1, same class as the 37/42
        # structural fixes): the spec's construction gives slots no
        # identity of their own — Q/K/V are shared row-wise
        # projections, so with near-uniform attention at init every
        # slot's candidate is the same mean of the rows, and
        # M_t = f*M_{t-1} + i*cand washes the distinct learned M0
        # out (0.5^25 by the end of an MQAR sequence). Smoke 1:
        # slot cosine 0.94 -> 0.986, slots collapsed. The fix is a
        # learned per-slot identity embedding, added to the slot rows
        # (not the input row, not the stored M itself) before the
        # Q/K/V projections, so each slot's query/key/value stays
        # distinct even when the stored contents are similar and
        # slots can specialise instead of converging. This is the
        # standard slot-identity device (cf. Slot Attention's
        # per-slot initialisation); it changes no falsifier, only
        # gives the mechanism the symmetry-breaking it needs.
        self.slot_id = nn.Parameter(torch.randn(n_slots, d) * 0.5)
        # Shared row-wise Q/K/V projections (the paper's construction).
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        # Row-wise MLP (d -> 4d -> d, GELU) on the attention output.
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        # Per-slot (per-element) input / forget gates on the MLP output.
        # Biases init at 0 -> gates start at 0.5 (open); the spec's
        # gate-bias nudge is applied only if the smoke shows gates ~0.
        self.gate_i = nn.Linear(d, d)
        self.gate_f = nn.Linear(d, d)
        self._no_interaction = False
        # Diagnostics (detached floats, updated every forward).
        self.last_slot_attn_entropy = 0.0
        self.last_slot_cosine = 0.0
        self.last_input_gate = 0.0
        self.last_forget_gate = 0.0
        self.last_slot_norm = 0.0
        # Candidate 51: mean pairwise cos^2 over steps, as a TENSOR
        # (gradient flows through M into the write path) when
        # div_lambda > 0; plain 0.0 otherwise.
        self.last_div_loss = 0.0
        self.last_attn = None  # (B, H, N+1, N+1) detached, last step
        # Candidate 57: mean per-query read-attention entropy over
        # slots, in nats (uniform over 8 slots = ln 8 = 2.079 nats
        # = 3 bits) and in bits. ~3 bits = a mean in disguise.
        self.last_read_entropy = 0.0
        self.last_read_entropy_bits = 0.0

    def set_ablate(self, no_interaction=False, read=False):
        self._no_interaction = no_interaction
        self._ablate_read = read

    def _no_interaction_mask(self, device):
        """(N+1, N+1) bool mask: True = blocked. Slot row i may attend
        only to itself and the input row (index N). The input row is
        left unmasked — its output is discarded anyway."""
        N = self.n_slots
        mask = torch.zeros(N + 1, N + 1, dtype=torch.bool, device=device)
        idx = torch.arange(N, device=device)
        mask[idx[:, None], idx[None, :]] = True       # block slot-slot
        mask[idx, idx] = False                        # ...except self
        return mask

    def forward(self, h):
        B, T, d = h.shape
        N, H, dh = self.n_slots, self.n_heads, self.head_dim
        M = self.M0.unsqueeze(0).expand(B, N, d).contiguous()
        out = torch.empty_like(h)
        ent_sum, cos_sum, gi_sum, gf_sum, norm_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        read_ent_sum = 0.0
        # Candidate 51: running sum of the per-step diversity penalty
        # (tensor — gradient flows). Only built when div_lambda > 0.
        div_sum = None
        iu = torch.triu_indices(N, N, offset=1, device=h.device) \
            if self.div_lambda > 0 else None
        noint_mask = self._no_interaction_mask(h.device) if self._no_interaction else None
        id_rows = torch.cat([self.slot_id,
                             torch.zeros(1, d, device=h.device,
                                         dtype=h.dtype)], dim=0)  # (N+1, d)
        for t in range(T):
            rows = torch.cat([M, h[:, t:t + 1, :]], dim=1)  # (B, N+1, d)
            # Per-slot identity (spec correction, see __init__): slot
            # rows carry their identity into Q/K/V; the input row
            # gets zeros. M itself is untouched.
            rows = rows + id_rows.unsqueeze(0)
            Q = self.q_proj(rows).view(B, N + 1, H, dh).transpose(1, 2)
            K = self.k_proj(rows).view(B, N + 1, H, dh).transpose(1, 2)
            V = self.v_proj(rows).view(B, N + 1, H, dh).transpose(1, 2)
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(dh)
            if noint_mask is not None:
                scores = scores.masked_fill(noint_mask, float("-inf"))
            attn = torch.softmax(scores, dim=-1)  # (B, H, N+1, N+1)
            self.last_attn = attn.detach()
            att_out = (attn @ V).transpose(1, 2).reshape(B, N + 1, d)
            mlp_out = self.mlp(att_out)            # (B, N+1, d)
            cand = mlp_out[:, :N, :]               # slot rows only
            i_gate = torch.sigmoid(self.gate_i(cand))
            f_gate = torch.sigmoid(self.gate_f(cand))
            M = f_gate * M + i_gate * cand
            if self._ablate_read:
                out[:, t, :] = h[:, t, :]
            elif self.read == "perslot":
                # Candidate 57: per-slot content-addressed read.
                q = self.rq_proj(h[:, t, :])              # (B, d)
                K = self.rk_proj(M)                        # (B, N, d)
                V = self.rv_proj(M)                        # (B, N, d)
                rscores = torch.einsum("bd,bnd->bn", q, K) / math.sqrt(d)
                rw = torch.softmax(rscores, dim=-1)       # (B, N)
                out[:, t, :] = h[:, t, :] + torch.einsum("bn,bnd->bd", rw, V)
                with torch.no_grad():
                    rent = -(rw.clamp(min=1e-12)
                             * rw.clamp(min=1e-12).log()).sum(-1)
                    read_ent_sum += float(rent.mean().item())
            else:
                out[:, t, :] = h[:, t, :] + M.mean(dim=1)
            if self.div_lambda > 0:
                # L_div_step = mean cos^2 over the N(N-1)/2 slot
                # pairs. Squared form penalises alignment AND
                # anti-alignment, pushing slots toward orthogonality.
                normed = F.normalize(M, dim=-1)
                sim = normed @ normed.transpose(1, 2)
                div_step = (sim[:, iu[0], iu[1]] ** 2).mean()
                div_sum = div_step if div_sum is None else div_sum + div_step
            with torch.no_grad():
                # Slot-attention entropy: slot rows attending over the
                # N+1 rows, averaged over heads and slots. Max is
                # log(N+1) ~= 2.20 (uniform); ~0 means a slot attends
                # only to itself.
                slot_attn = attn[:, :, :N, :]      # (B, H, N, N+1)
                ent = -(slot_attn.clamp(min=1e-12)
                        * slot_attn.clamp(min=1e-12).log()).sum(-1)
                ent_sum += float(ent.mean().item())
                # Mean pairwise cosine between slots (diversity guard).
                normed = F.normalize(M.detach(), dim=-1)
                sim = normed @ normed.transpose(1, 2)
                iu = torch.triu_indices(N, N, offset=1, device=sim.device)
                cos_sum += float(sim[:, iu[0], iu[1]].mean().item())
                gi_sum += float(i_gate.mean().item())
                gf_sum += float(f_gate.mean().item())
                # Mean slot norm: guards the "diversity without
                # content" failure — if norms collapse while cosine
                # falls, the penalty is destroying content, not
                # diversifying it.
                norm_sum += float(M.detach().norm(dim=-1).mean().item())
        n = float(T)
        self.last_slot_attn_entropy = ent_sum / n
        self.last_slot_cosine = cos_sum / n
        self.last_input_gate = gi_sum / n
        self.last_forget_gate = gf_sum / n
        self.last_slot_norm = norm_sum / n
        self.last_div_loss = (div_sum / n) if div_sum is not None else 0.0
        self.last_read_entropy = read_ent_sum / n
        self.last_read_entropy_bits = self.last_read_entropy / math.log(2)
        return out


class RMCModel(nn.Module):
    """Flat-transformer trunk (1 causal attention layer) + RMCLayer,
    then LayerNorm + output head."""

    def __init__(self, vocab, d=64, n_slots=8, n_heads=2, div_lambda=0.0,
                 read="perslot"):
        super().__init__()
        from models import Block, CausalAttention
        self.vocab = vocab
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Block(d, CausalAttention(d))])
        self.rmc = RMCLayer(d, n_slots=n_slots, n_heads=n_heads,
                            div_lambda=div_lambda, read=read)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        h = self.rmc(h)
        return self.head(self.ln(h))

    def set_ablate(self, no_interaction=False, read=False):
        self.rmc.set_ablate(no_interaction=no_interaction, read=read)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
