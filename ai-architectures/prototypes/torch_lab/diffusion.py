"""Candidate 33 — Test-Time Diffusion (masked discrete diffusion LM).

Wraps a small bidirectional transformer as the denoiser (same d=64,
2 layers as the flat transformer baseline, so the comparison is about
the objective + inference procedure, not size).

Design notes (deviations from the flat transformer in models.py,
deliberate and documented):
- Attention is BIDIRECTIONAL (no causal mask): the denoiser must see
  the whole partially-filled sequence at once — that is the point of
  diffusion. The flat transformer's causal mask would make masked
  positions unable to see later context.
- LEARNED positional embeddings are added: with bidirectional
  attention and no causal mask, positions are otherwise invisible
  (the flat transformer gets order from the causal mask alone).
- A mask token is added to the vocab (id = vocab). Predictions are
  over the real vocab only.
- Timestep embedding: sinusoidal embedding of the diffusion step
  (0..T-1), projected to d and added to the token embeddings.
- Self-conditioning: the previous step's logits are projected back
  to d and added, so each step sees what it guessed before.

Training objective (MDLM, Sahoo et al. 2024): per sequence sample a
masking rate r ~ Uniform(0, 1), mask that fraction of positions,
cross-entropy on masked positions only. One forward pass per step —
same training cost as the flat transformer.

Inference (conditional generation): context positions are given and
never masked; answer positions start as MASK. Each step predicts all
masked answer positions, unmasks the top-k most confident
(k = ceil(remaining / steps_left)). Variant (b): tokens the model
later becomes unsure about (max-prob < 0.5) may be re-masked, capped
at 25% of the remaining budget per step. Diagnostics (per-step mean
confidence, re-mask rate, steps to full unmask) are logged in the
result JSON — a diffusion run that does not converge is a failure
even if accuracy looks fine on one seed.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiAttention(nn.Module):
    """Full (non-causal) multi-head self-attention."""

    def __init__(self, d, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)

    def forward(self, x):
        out, _ = self.attn(x, x, x, need_weights=False)
        return out


class BiBlock(nn.Module):
    def __init__(self, d, mixer):
        super().__init__()
        self.mixer = mixer
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.mixer(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


def sinusoidal_timestep(t, dim):
    """t: (B,) long step index. Returns (B, dim) sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class MaskedDiffusion(nn.Module):
    """Masked diffusion denoiser.

    vocab: real vocab size. Mask token id is vocab. Head outputs
    logits over the real vocab only.
    """

    def __init__(self, vocab, d=64, n_layers=2, max_len=256, n_heads=4):
        super().__init__()
        self.vocab = vocab
        self.mask_id = vocab
        self.d = d
        self.emb = nn.Embedding(vocab + 1, d)
        self.pos = nn.Embedding(max_len, d)
        self.time_proj = nn.Linear(d, d)
        # Self-conditioning: previous step's logits -> d.
        self.prev_proj = nn.Linear(vocab, d)
        self.layers = nn.ModuleList([BiBlock(d, BiAttention(d, n_heads)) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x, t, prev_logits=None):
        """x: (B, T) token ids incl. mask id. t: (B,) step index.
        prev_logits: (B, T, vocab) from the previous step, or None.
        Returns logits (B, T, vocab)."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.emb(x) + self.pos(pos)
        h = h + self.time_proj(sinusoidal_timestep(t, self.d)).unsqueeze(1)
        if prev_logits is not None:
            h = h + self.prev_proj(prev_logits)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def mask_random(seq, g, min_mask=1):
    """Mask a random fraction r ~ U(0,1) of positions per sequence.
    Returns (masked_seq, mask) with mask float (B, T), 1 = masked."""
    B, T = seq.shape
    r = torch.rand(B, 1, generator=g, device=seq.device)
    u = torch.rand(B, T, generator=g, device=seq.device)
    mask = (u < r).float()
    # guarantee at least min_mask masked positions per row
    for i in range(B):
        if mask[i].sum() < min_mask:
            idx = torch.randperm(T, generator=g, device=seq.device)[:min_mask]
            mask[i, idx] = 1.0
    return mask


@torch.no_grad()
def generate(model, seq, answer_mask, T=16, remask=False, remask_thresh=0.5,
             remask_cap=0.25, device="cpu"):
    """Conditional generation.

    seq: (B, L) full sequence with TRUE tokens at answer positions
      (used only as the target for scoring, never shown to the model).
    answer_mask: (B, L) float, 1 = position to generate.
    Returns (pred, diag) where pred is (B, L) with generated tokens at
    answer positions, and diag holds per-step confidence, re-mask rate
    and steps-to-full-unmask.
    """
    model.eval()
    B, L = seq.shape
    ans = answer_mask.bool()
    cur = seq.clone()
    cur[ans] = model.mask_id
    prev_logits = None
    # positions already unmasked (answer positions only)
    unmasked = torch.zeros_like(ans)
    step_conf, step_remask = [], []
    steps_to_full = T
    for step in range(T):
        t = torch.full((B,), step, dtype=torch.long, device=device)
        logits = model(cur, t, prev_logits)
        prev_logits = logits.detach()
        probs = F.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)  # (B, L)
        still = ans & (~unmasked)
        n_still = int(still.sum().item())
        if n_still == 0:
            steps_to_full = step
            break
        steps_left = T - step
        # unmask k positions PER ROW (k from the largest per-row
        # remaining count, so every row finishes in ~steps_left steps)
        per_row = still.sum(dim=1)
        k = max(1, math.ceil(int(per_row.max().item()) / steps_left))
        # pick the k most confident still-masked positions per row
        conf_masked = torch.where(still, conf, torch.full_like(conf, -1.0))
        topk = torch.topk(conf_masked, k=min(k, L), dim=1)
        rows = torch.arange(B, device=device).unsqueeze(1)
        chosen = torch.zeros_like(ans)
        chosen[rows, topk.indices] = True
        chosen = chosen & still
        step_conf.append(float(conf[chosen].mean().item()) if chosen.any() else 0.0)
        # write predictions at chosen positions
        cur = torch.where(chosen, pred, cur)
        unmasked = unmasked | chosen
        # variant (b): re-mask previously-unmasked answer tokens the
        # model has become unsure about (confidence fell below thresh)
        n_remasked = 0
        if remask and step < T - 1:
            was = ans & unmasked & (~chosen)
            unsure = was & (conf < remask_thresh)
            cap = max(1, int(remask_cap * max(1, int(still.sum().item()))))
            idx = unsure.nonzero(as_tuple=False)
            if len(idx) > cap:
                # re-mask only the least confident ones, up to cap
                vals = conf[unsure]
                keep = torch.topk(-vals, k=cap).indices
                sel = idx[keep]
                unsure = torch.zeros_like(ans)
                unsure[sel[:, 0], sel[:, 1]] = True
            n_remasked = int(unsure.sum().item())
            cur = torch.where(unsure, torch.full_like(cur, model.mask_id), cur)
            unmasked = unmasked & (~unsure)
        step_remask.append(n_remasked / max(1, int(ans.sum().item())))
        if not (ans & (~unmasked)).any():
            steps_to_full = step + 1
            break
    else:
        steps_to_full = T
    diag = {
        "steps_to_full_unmask": steps_to_full,
        "per_step_confidence": [round(c, 3) for c in step_conf],
        "per_step_remask_rate": [round(r, 3) for r in step_remask],
        "final_remask_rate": step_remask[-1] if step_remask else 0.0,
        "converged": bool(not (ans & (~unmasked)).any()),
    }
    return cur, diag
