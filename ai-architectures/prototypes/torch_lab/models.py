"""Tiny torch sequence models for the architecture burn.

All models share an interface: SequenceModel(vocab, d=64) with
forward(x) -> logits (B, T, vocab). Parameter counts are kept close
across models (same d, same depth) so comparisons are about the
mixing mechanism, not size.

Models:
  transformer   — 2 layers causal MHSA + MLP (the baseline).
  deltanet      — 2 layers gated delta-rule linear attention
                  (Gated DeltaNet in miniature: learned per-step decay
                  + delta-rule write). Sequential loop over T.
  hybrid31      — 4 layers: Delta, Delta, Delta, Attention (Qwen3-Next
                  3:1 rhythm, shrunk to toy scale).
  surprise_delta — NOVEL candidate 1: delta-rule state whose write
                  strength is driven by the model's own surprise
                  (prediction error on the current token), not by a
                  learned input gate. Surprising tokens get written
                  hard; predictable filler barely touches the state.
  ttt_fastweight — NOVEL candidate 2: a linear fast-weight memory
                  updated by differentiable gradient steps on a
                  reconstruction loss, one step per chunk of tokens,
                  consolidated into a slow delta-rule state every
                  chunk. Two-timescale memory.
  skip_lm       — NOVEL candidate 3 (char-LM only): per-token router
                  skips the second mixer layer for predictable tokens,
                  saving compute. Reports fraction of tokens skipped.

Delta rule used throughout (per step t, state S is dk x dv):
  S <- alpha * S + beta * (v - S^T k) k^T ;  o = S^T q
with alpha, beta in (0, 1) per step. This is the delta rule from
DeltaNet / Gated DeltaNet.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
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


class CausalAttention(nn.Module):
    def __init__(self, d, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.d = d

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return out


class DeltaLayer(nn.Module):
    """Gated delta-rule linear attention, sequential over T.

    q, k in R^dk (dk=32), v in R^dv (dv=32). State S is (dk, dv).
    Per step: alpha = sigmoid(a(x)), beta = sigmoid(b(x)).
    """

    def __init__(self, d, dk=32, dv=32):
        super().__init__()
        self.dk, self.dv = dk, dv
        self.q_proj = nn.Linear(d, dk, bias=False)
        self.k_proj = nn.Linear(d, dk, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.a_proj = nn.Linear(d, 1)
        self.b_proj = nn.Linear(d, 1)
        self.o_proj = nn.Linear(dv, d, bias=False)
        # Start with a nearly-closed write gate and a slow decay:
        # beta ~ sigmoid(-2) = 0.12, alpha ~ sigmoid(+2) = 0.88.
        # The 2e-3 run diverged (NaN) with default init; this is the fix.
        nn.init.zeros_(self.b_proj.weight)
        nn.init.constant_(self.b_proj.bias, -2.0)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, 2.0)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)  # (B,T)
        beta = torch.sigmoid(self.b_proj(x)).squeeze(-1)
        S = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            kt = k[:, t]          # (B, dk)
            vt = v[:, t]          # (B, dv)
            qt = q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            # delta rule: S <- alpha*S + beta*(v - S^T k) k^T
            err = vt - torch.einsum("bdk,bk->bd", S, kt)  # (B, dv)
            S = at * S + bt * torch.einsum("bk,bd->bkd", kt, err)
            o = torch.einsum("bkd,bk->bd", S, qt)
            outs.append(o)
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class SurpriseDeltaLayer(DeltaLayer):
    """Delta layer where the write gate comes from surprise.

    surprise_t = detached squared error of a tiny predictor that tries
    to predict the current input embedding from the previous output.
    beta_t = sigmoid(w * surprise_t + b), w and b learned scalars.
    Decay alpha is a learned per-step gate as in DeltaLayer.
    """

    def __init__(self, d, dk=32, dv=32):
        super().__init__(d, dk, dv)
        self.predictor = nn.Linear(dv, d, bias=False)
        self.w_surprise = nn.Parameter(torch.tensor(1.0))
        self.b_surprise = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)
        S = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        prev_o = torch.zeros(B, self.dv, device=x.device, dtype=x.dtype)
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            # surprise: how badly did the previous state predict this input?
            pred = self.predictor(prev_o)                    # (B, d)
            surprise = ((pred - x[:, t]).detach() ** 2).mean(dim=1)  # (B,)
            beta = torch.sigmoid(self.w_surprise * surprise + self.b_surprise)
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta.unsqueeze(-1).unsqueeze(-1)
            err = vt - torch.einsum("bdk,bk->bd", S, kt)
            S = at * S + bt * torch.einsum("bk,bd->bkd", kt, err)
            o = torch.einsum("bkd,bk->bd", S, qt)
            outs.append(o)
            prev_o = o
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class RLTLayer(nn.Module):
    """Recurrent Looped Transformer layer (candidate 12, phase 3).

    The encoder (a preceding causal attention Block) produces a
    per-token representation e_t. This decoder layer runs
    sequentially: at step t its input is e_t merged with the
    decoder's own final hidden state from step t-1, through a
    learned scalar feedback scale g (init 0.1, as in the paper):
        u_t = e_t + g * h_{t-1}
        h_t = u_t + MLP(LN(u_t))
    The recurrent path therefore grows with sequence length (after
    t tokens it has crossed t decoder steps) while per-token cost
    stays fixed. The paper also uses a sliding-window cache in the
    decoder; v1 drops it (noted omission) — the feedback wire is
    the mechanism being tested, not the cache.
    self.last_feedback_scale records g after a forward pass: if
    training drives it to ~0 the model has turned feedback off.
    """

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.feedback_scale = nn.Parameter(torch.tensor(0.1))
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.last_feedback_scale = 0.1

    def forward(self, x):
        B, T, _ = x.shape
        g = self.feedback_scale
        self.last_feedback_scale = float(g.detach())
        h = torch.zeros(B, self.d, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            u = x[:, t] + g * h
            h = u + self.mlp(self.ln(u))
            outs.append(h)
        return torch.stack(outs, dim=1)


class TRMLayer(nn.Module):
    """Tiny Recursive Model layer (candidate 13, phase 3).

    One shared transformer Block, applied over and over to its own
    latent state. z starts at zeros; each recursion step runs the
    block on (z + x), where x is the fixed input, and the block
    output becomes the new z. After R steps the output is z_R.
    R = r_train during training; at eval time r_eval can override
    it (the test-time compute dial: more steps than training).
    Deep supervision (loss on intermediate y's) is NOT implemented
    — train.py only scores final logits; noted omission.
    self.last_z_delta records the mean |z_R - z_{R-1}|: shrinking
    means the recursion converges, growing/oscillating means it
    does not settle.
    """

    def __init__(self, d, r_train=3):
        super().__init__()
        self.d = d
        self.block = Block(d, CausalAttention(d))
        self.r_train = r_train
        self.r_eval = None
        self.last_z_delta = 0.0

    def forward(self, x):
        R = self.r_eval if self.r_eval is not None else self.r_train
        z = torch.zeros_like(x)
        prev = None
        for _ in range(R):
            prev = z
            z = self.block(z + x)
        self.last_z_delta = float((z - prev).abs().mean().detach()) if prev is not None else 0.0
        return z

class ACTTRMLayer(nn.Module):
    """Adaptive Computation Time in TRM (candidate 55, phase 11).

    Graves (arXiv:1603.08983) transplanted into TRMLayer: the same
    shared Block(d, CausalAttention(d)) recursed on (z + x), but the
    step count is per-position, not fixed. At step t each position
    computes a halt probability h_t = sigmoid(halt(z_t)); the output
    is the remainder-weighted sum of visited states (Graves: weights
    p_t for t < N, remainder R = 1 - sum_{t<N} p_t at the stopping
    step N), and the ponder cost is N + R per position. A position
    stops once its cumulative halt mass reaches 1 - eps (eps=0.01);
    positions still running at N_max=8 are forced to stop with the
    remainder weight. The halt bias starts at -1.0 (sigmoid ~0.27)
    so the model does not halt at step 1 before the block is trained
    — the MoR (28) collapse lesson.

    Diagnostics (same pattern as TRMLayer): last_mean_ponder,
    last_halt_frac_step1 (fraction of positions with N == 1 — the
    MoR-collapse guard), last_ponder_map (B, T) per-position ponder
    for the trainer's pre/post-switch split, last_z_delta (mean
    |z_last - z_prev| over the final two visited states), and
    last_ponder_tensor (differentiable mean ponder, for the
    tau * mean-ponder loss term in train.py).

    Ablation hook: set fixed_r = 3 and the layer runs exactly 3
    steps like TRMLayer (halting disabled, same weights) — the
    spec's mandatory fixed-R=3 ablation.
    """

    def __init__(self, d, r_train=3, n_max=8, eps=0.01):
        super().__init__()
        self.d = d
        self.block = Block(d, CausalAttention(d))
        self.r_train = r_train
        self.n_max = n_max
        self.eps = eps
        self.halt = nn.Linear(d, 1)
        with torch.no_grad():
            self.halt.bias.fill_(-1.0)
        self.fixed_r = None
        self.last_mean_ponder = 0.0
        self.last_halt_frac_step1 = 0.0
        self.last_ponder_map = None
        self.last_ponder_tensor = None
        self.last_z_delta = 0.0

    def forward(self, x):
        if self.fixed_r is not None:
            z = torch.zeros_like(x)
            prev = None
            for _ in range(self.fixed_r):
                prev = z
                z = self.block(z + x)
            self.last_z_delta = float((z - prev).abs().mean().detach()) if prev is not None else 0.0
            self.last_mean_ponder = float(self.fixed_r)
            self.last_halt_frac_step1 = 0.0
            self.last_ponder_map = torch.full(x.shape[:2], float(self.fixed_r),
                                              device=x.device)
            self.last_ponder = torch.full(x.shape[:2], float(self.fixed_r),
                                          device=x.device)
            self.last_ponder_tensor = torch.tensor(float(self.fixed_r), device=x.device)
            return z
        B, T, _ = x.shape
        device = x.device
        z = torch.zeros_like(x)
        state_sum = torch.zeros_like(x)
        halt_sum = torch.zeros(B, T, device=device)   # weights used so far
        running = torch.ones(B, T, dtype=torch.bool, device=device)
        n_steps = torch.zeros(B, T, device=device)    # steps taken (N)
        remainder = torch.zeros(B, T, device=device)  # R at the stop step
        prev_z = None
        last_z = None
        halted_at_1 = torch.zeros(B, T, dtype=torch.bool, device=device)
        for t in range(self.n_max):
            prev_z = last_z
            z = self.block(z + x)
            last_z = z
            h = torch.sigmoid(self.halt(z)).squeeze(-1)  # (B, T)
            h = torch.where(running, h, torch.zeros_like(h))
            forced = (t == self.n_max - 1)
            will_stop = running & (forced | ((halt_sum + h) >= (1.0 - self.eps)))
            # Graves weights: p_t while running, remainder R = 1 - cum
            # at the stopping step (forced stop also takes the remainder).
            w = torch.where(will_stop, (1.0 - halt_sum).clamp(min=0.0), h)
            state_sum = state_sum + w.unsqueeze(-1) * z
            halt_sum = halt_sum + w
            n_steps = n_steps + running.float()
            stopped_now = will_stop
            remainder = torch.where(stopped_now, w, remainder)
            if t == 0:
                halted_at_1 = stopped_now
            running = running & (~will_stop)
            if not running.any():
                break
        # Positions that never stopped (cannot happen: forced stop at
        # n_max) would keep remainder 0; guard anyway.
        remainder = torch.where(remainder == 0, (1.0 - halt_sum).clamp(min=0.0), remainder)
        ponder = n_steps + remainder
        self.last_ponder_map = ponder.detach()
        self.last_ponder = ponder
        self.last_ponder_tensor = ponder.mean()
        self.last_mean_ponder = float(ponder.mean().detach())
        self.last_halt_frac_step1 = float(halted_at_1.float().mean().detach())
        if prev_z is not None and last_z is not None:
            self.last_z_delta = float((last_z - prev_z).abs().mean().detach())
        return state_sum



class NSALayer(nn.Module):
    """Native Sparse Attention layer (candidate 17, phase 4).

    Three gated branches per head, all causal:
    (1) compression — past tokens grouped into blocks of 8, each
    block summarised by mean-pooled K/V through a small MLP, the
    query attends to the summaries (coarse global view);
    (2) selection — the top-2 blocks by compression score are
    opened up and the query attends to their 16 individual tokens
    (fine precision); (3) sliding window — the last 16 tokens,
    attended directly (local context). Learned per-head gates
    (softmax over 3 logits) combine the branches.
    No public code exists (DeepSeek internal); this is a
    from-paper reimplementation of the algorithmic idea, not
    NSA's hardware-aligned kernels. self.last_gates records the
    per-head branch weights: if the window gate goes to ~1 the
    model has voted compression/selection useless at this scale.
    """

    def __init__(self, d, n_heads=4, block=8, topk_blocks=2, window=16):
        super().__init__()
        self.d, self.H, self.hd = d, n_heads, d // n_heads
        self.block, self.topk, self.window = block, topk_blocks, window
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.sum_k = nn.Linear(d, d, bias=False)
        self.sum_v = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_logits = nn.Parameter(torch.zeros(n_heads, 3))
        self.last_gates = None

    def forward(self, x):
        B, T, _ = x.shape
        H, hd, blk = self.H, self.hd, self.block
        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2) / math.sqrt(hd)
        k = self.k_proj(x).view(B, T, H, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
        t_idx = torch.arange(T, device=x.device)
        # --- branch 1: compression over blocks ---
        nB = (T + blk - 1) // blk
        pad = nB * blk - T
        kp = F.pad(k, (0, 0, 0, pad)) if pad else k          # (B,H,nB*blk,hd)
        vp = F.pad(v, (0, 0, 0, pad)) if pad else v
        kb = kp.view(B, H, nB, blk, hd).mean(dim=3)          # (B,H,nB,hd)
        vb = vp.view(B, H, nB, blk, hd).mean(dim=3)
        # summary projections applied in d-space then re-split
        kb_full = kb.transpose(1, 2).reshape(B, nB, self.d)
        vb_full = vb.transpose(1, 2).reshape(B, nB, self.d)
        ks = self.sum_k(kb_full).view(B, nB, H, hd).transpose(1, 2)
        vs = self.sum_v(vb_full).view(B, nB, H, hd).transpose(1, 2)
        comp_scores = torch.einsum("bhtd,bhnd->bhtn", q, ks)  # (B,H,T,nB)
        block_end = (torch.arange(nB, device=x.device) + 1) * blk - 1
        comp_mask = block_end.unsqueeze(0) <= t_idx.unsqueeze(1)  # (T,nB)
        # Use a large negative, not -inf: for early queries no block
        # has ended yet, and softmax over all -inf is NaN. Rows with
        # no valid block are zeroed out after the softmax instead.
        neg = -1e9
        comp_scores = comp_scores.masked_fill(~comp_mask, neg)
        comp_w = torch.softmax(comp_scores, dim=-1)
        comp_w = comp_w * comp_mask.any(dim=-1, keepdim=True).float()
        out_c = torch.einsum("bhtn,bhnd->bhtd", comp_w, vs)
        # --- branch 2: selection, top-k blocks opened up ---
        _, sel = comp_scores.topk(self.topk, dim=-1)         # (B,H,T,2)
        # FIX (phase 4): sel is (B,H,T,2) and arange(blk) is (8,) —
        # they do not broadcast. Expand sel first, then flatten.
        pos = (sel.unsqueeze(-1) * blk
               + torch.arange(blk, device=x.device))          # (B,H,T,2,8)
        pos = pos.reshape(B, H, T, self.topk * blk)           # (B,H,T,16)
        pos = pos.clamp(max=T - 1)
        # gather cannot add a dimension, so flatten B*H, expand the
        # input along the selection dim, then gather along time.
        n_sel = self.topk * blk
        k_bh = k.reshape(B * H, T, hd)
        v_bh = v.reshape(B * H, T, hd)
        pos_bh = pos.reshape(B * H, T, n_sel)
        idx = pos_bh.unsqueeze(-1).expand(B * H, T, n_sel, hd)
        k_sel = torch.gather(k_bh.unsqueeze(2).expand(B * H, T, n_sel, hd), 1, idx)
        v_sel = torch.gather(v_bh.unsqueeze(2).expand(B * H, T, n_sel, hd), 1, idx)
        k_sel = k_sel.reshape(B, H, T, n_sel, hd)
        v_sel = v_sel.reshape(B, H, T, n_sel, hd)
        sel_scores = torch.einsum("bhtd,bhtnd->bhtn", q, k_sel)
        sel_mask = pos <= t_idx.view(1, 1, T, 1)
        sel_scores = sel_scores.masked_fill(~sel_mask, -1e9)
        sel_w = torch.softmax(sel_scores, dim=-1)
        sel_w = sel_w * sel_mask.any(dim=-1, keepdim=True).float()
        out_s = torch.einsum("bhtn,bhtnd->bhtd", sel_w, v_sel)
        # --- branch 3: sliding window ---
        win_scores = torch.einsum("bhtd,bhsd->bhts", q, k)
        win_mask = (t_idx.view(1, 1, T, 1) - t_idx.view(1, 1, 1, T) < self.window) & \
                   (t_idx.view(1, 1, 1, T) <= t_idx.view(1, 1, T, 1))
        win_scores = win_scores.masked_fill(~win_mask, -1e9)
        win_w = torch.softmax(win_scores, dim=-1)
        out_w = torch.einsum("bhts,bhsd->bhtd", win_w, v)
        # --- gates ---
        gates = torch.softmax(self.gate_logits, dim=-1)      # (H,3)
        self.last_gates = gates.detach().cpu().tolist()
        g = gates.view(1, H, 1, 3)
        out = (g[..., 0:1] * out_c + g[..., 1:2] * out_s + g[..., 2:3] * out_w)
        out = out.transpose(1, 2).reshape(B, T, self.d)
        return self.o_proj(out)


class OmegaLayer(nn.Module):
    """Omega-rule test-time memory, v1 (candidate 14, phase 4).

    ATLAS's Omega rule, minus the feature maps and Muon (those are
    v2/v3). Unlike TTT FastWeight, which updates once per chunk on
    that chunk alone, the memory is updated at EVERY position on a
    sliding window of the last c tokens together: the memory learns
    the local context (a key AND its value, jointly), not one token
    at a time. One analytic gradient step per position on the
    window reconstruction loss ||W^T k - v||^2, then the output for
    the current token is read from the updated W.
    c=1 reduces to a per-token DeltaNet-like update; c=8 is the v1
    default. This is deliberately NOT the chunked TTT of candidate
    02 — the window slides every step and is recomputed each step.
    """

    def __init__(self, d, dk=32, dv=32, c=8):
        super().__init__()
        self.dk, self.dv, self.c = dk, dv, c
        self.q_proj = nn.Linear(d, dk, bias=False)
        self.k_proj = nn.Linear(d, dk, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.log_lr = nn.Parameter(torch.tensor(math.log(0.1)))

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        lr = torch.exp(self.log_lr)
        W = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            lo = max(0, t - self.c + 1)
            kw = k[:, lo:t + 1]      # (B, w, dk)
            vw = v[:, lo:t + 1]      # (B, w, dv)
            # First-order approximation: the gradient is computed
            # against the DETACHED previous state, so backprop does
            # not unroll through the whole sequence of W updates
            # (that cost ~20s/step). Gradients still flow into the
            # current window's k/v and into the learned inner lr.
            Wd = W.detach()
            resid = torch.einsum("bwk,bkd->bwd", kw, Wd) - vw
            grad = (2.0 / (kw.size(1) * self.dv)) * torch.einsum("bwk,bwd->bkd", kw, resid)
            W = Wd - lr * grad
            o = torch.einsum("bkd,bk->bd", W, q[:, t])
            outs.append(o)
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class OmegaV2Layer(nn.Module):
    """Omega-rule test-time memory, v2 (candidate 25, phase 8).

    ATLAS v2 = Omega rule (candidate 14) + polynomial feature maps
    (OmegaNet's map) + Muon-lite inner optimiser. This is Atlas-minus-phi*
    (the paper's Atlas uses an exponential-kernel map; we use the
    polynomial map), labelled as such — do NOT claim it is the paper's
    exact Atlas.

    phi(k) for k in R^16: [1, k_1..k_16, k_i*k_j for i<=j], D_phi = 153.
    Keys are L2-normalised before phi, phi(q) is L2-normalised before
    the read (without this the pairwise products explode the memory
    norm and the run diverges). Window c=8, gamma gates weight the
    window tokens in the gradient, alpha_t decays W, momentum S
    (theta=0.9 FIXED) accumulates the negative windowed gradient and
    is orthogonalised with 3 Newton-Schulz iterations (Muon-lite).
    W and S are detached each step (first-order approximation, as in
    v1) so gradients flow into the current window's k/v and into
    log_lr / gamma_proj / a_proj, NOT through the history of W.
    """

    def __init__(self, d, dk_map=16, dv=32, c=8, use_muon=True):
        super().__init__()
        self.dk_map, self.dv, self.c = dk_map, dv, c
        self.use_muon = use_muon
        self.q_proj = nn.Linear(d, dk_map, bias=False)
        self.k_proj = nn.Linear(d, dk_map, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.gamma_proj = nn.Linear(d, 1)
        self.a_proj = nn.Linear(d, 1)
        self.log_lr = nn.Parameter(torch.tensor(math.log(0.1)))
        # gamma ~ sigmoid(0) = 0.5; alpha ~ sigmoid(+2) = 0.88
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.constant_(self.gamma_proj.bias, 0.0)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, 2.0)
        # triu index pairs for the degree-2 monomials (136 pairs)
        iu, iv = torch.triu_indices(dk_map, dk_map)
        self.register_buffer("triu_i", iu)
        self.register_buffer("triu_j", iv)
        self.last_ns_resid = 0.0
        self.last_gamma_mean = 0.5

    def _phi(self, k):
        # k: (..., 16) already L2-normalised -> (..., 153)
        prods = k[..., self.triu_i] * k[..., self.triu_j]
        ones = torch.ones_like(k[..., :1])
        return torch.cat([ones, k, prods], dim=-1)

    def _ns3(self, S):
        # 3 Newton-Schulz iterations, returning the orthogonalised
        # matrix scaled back to ||S||_F, plus the residual
        # ||X_3^T X_3 - I||_F (should be << 1 if NS is working).
        # MEASURED: resid ~5.2 at NS-3 (smoke test) — the cubic
        # iteration cannot orthogonalise a 153x32 momentum matrix
        # whose singular values start at ~0.05-0.38 after Frobenius
        # normalisation. NS-10 was tried: resid 4.13, no meaningful
        # improvement at 2x the wall time, so reverted to the
        # spec-literal NS-3. Per the spec, resid > 0.5 means the NS
        # step is not orthogonalising and Muon is decorative at this
        # scale — report that, don't credit it. The v2-vs-maps
        # comparison therefore tests the polynomial maps, which the
        # paper says carry most of the gain anyway.
        frob = S.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6)  # (B,1,1)
        X = S / frob
        I = torch.eye(X.size(-1), device=X.device, dtype=X.dtype)
        for _ in range(3):
            X = X @ (3 * I - X.transpose(1, 2) @ X) / 2
        resid = (X.transpose(1, 2) @ X - I).norm(dim=(1, 2)).mean()
        return X * frob, float(resid.detach())

    def forward(self, x):
        B, T, _ = x.shape
        D = 1 + self.dk_map + self.triu_i.numel()  # 153
        k = self.k_proj(x)
        k = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        q = self.q_proj(x)
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v = self.v_proj(x)
        gamma = torch.sigmoid(self.gamma_proj(x)).squeeze(-1)  # (B,T)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)      # (B,T)
        lr = torch.exp(self.log_lr)
        W = torch.zeros(B, D, self.dv, device=x.device, dtype=x.dtype)
        S = torch.zeros(B, D, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        gammas = []
        for t in range(T):
            lo = max(0, t - self.c + 1)
            kw = k[:, lo:t + 1]                  # (B, w, 16)
            vw = v[:, lo:t + 1]                  # (B, w, 32)
            phik = self._phi(kw)                 # (B, w, 153)
            gw = gamma[:, lo:t + 1]              # (B, w)
            gammas.append(float(gw.mean().detach()))
            Wd = W.detach()
            resid = torch.einsum("bwk,bkd->bwd", phik, Wd) - vw
            grad = (2.0 / (kw.size(1) * self.dv)) * torch.einsum(
                "bwk,bwd->bkd", gw.unsqueeze(-1) * phik, resid)
            # first-order: S carries values only, no graph history
            S = (0.9 * S.detach() - grad)
            at = alpha[:, t].view(B, 1, 1)
            if self.use_muon:
                update, ns_resid = self._ns3(S)
                self.last_ns_resid = ns_resid
                W = at * Wd - lr * update
            else:
                self.last_ns_resid = 0.0
                W = at * Wd - lr * S
            phiq = self._phi(q[:, t])            # (B, 153)
            phiq = phiq / phiq.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            o = torch.einsum("bkd,bk->bd", W, phiq)
            outs.append(o)
        self.last_gamma_mean = sum(gammas) / len(gammas)
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class LogLinearGDNLayer(nn.Module):
    """Log-Linear Gated DeltaNet (candidate 27, phase 8).

    A Fenwick-tree multi-scale state on top of the DeltaLayer rule.
    The prefix is partitioned into buckets of exponentially increasing
    size (level l >= 1 has size 2^(l-1), plus a sentinel level-0
    bucket of size 1), so recent tokens get fine-grained small
    buckets and old tokens get coarse large buckets. A query reads
    from O(log T) bucket states, weighted by data-dependent per-level
    lambdas. The state is a ladder of matrices, one per scale.

    Sequential decoding recurrence (the paper's own decoding
    procedure; the chunkwise parallel scan is NOT built — labelled
    deviation). Per step t (0-indexed, t1 = t+1 for the Fenwick
    math), lssb = index of the lowest set bit of t1:
      1. decay every bucket by this step's scalar alpha (toy
         stand-in for the paper's composed decay mask M^S)
      2. merge buckets 0..lssb into level lssb+1 (paper recurrence)
      3. delta-rule write of the current token into level 0
         (from a zero state: S0 = beta * k v^T)
      4. read: weighted sum over levels, o = sum_l lam_l * S_l^T q
    Boundary: at t1 = 128 (last token of char-LM) lssb+1 = 8, which
    is outside the 8 levels (0..7) — the merge target is clamped
    to level 7 (labelled deviation; the spec's "8 levels cover
    every task" is off by one at the boundary).
    """

    def __init__(self, d, dk=32, dv=32, lmax=8):
        super().__init__()
        self.dk, self.dv, self.lmax = dk, dv, lmax
        self.q_proj = nn.Linear(d, dk, bias=False)
        self.k_proj = nn.Linear(d, dk, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.a_proj = nn.Linear(d, 1)
        self.b_proj = nn.Linear(d, 1)
        self.lambda_proj = nn.Linear(d, lmax)
        nn.init.zeros_(self.b_proj.weight)
        nn.init.constant_(self.b_proj.bias, -2.0)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, 2.0)
        # lambda starts at softplus(0.5) = 0.97 for every level:
        # the model starts as plain multi-bucket linear attention
        # and has to LEARN to weight scales differently.
        nn.init.zeros_(self.lambda_proj.weight)
        nn.init.constant_(self.lambda_proj.bias, 0.5)
        self.last_lambda = [0.0] * lmax
        self.last_bucket_norms = [0.0] * lmax

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)  # (B,T)
        beta = torch.sigmoid(self.b_proj(x)).squeeze(-1)
        lam = F.softplus(self.lambda_proj(x))               # (B,T,L)
        buckets = [torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
                   for _ in range(self.lmax)]
        outs = []
        for t in range(T):
            t1 = t + 1
            lssb = (t1 & -t1).bit_length() - 1
            # 1. decay every bucket by this step's scalar alpha
            at = alpha[:, t].view(B, 1, 1)
            buckets = [at * S for S in buckets]
            # 2. merge buckets 0..lssb into level lssb+1
            target = min(lssb + 1, self.lmax - 1)
            merged = sum(buckets[0:lssb + 1])
            for l in range(0, lssb + 1):
                buckets[l] = torch.zeros_like(buckets[l])
            buckets[target] = merged
            # 3. delta-rule write of the current token into level 0
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            bt = beta[:, t].view(B, 1, 1)
            buckets[0] = bt * torch.einsum("bk,bd->bkd", kt, vt)
            # 4. read: weighted sum over levels
            o = torch.zeros(B, self.dv, device=x.device, dtype=x.dtype)
            for l in range(self.lmax):
                o = o + lam[:, t, l].unsqueeze(-1) * torch.einsum(
                    "bkd,bk->bd", buckets[l], qt)
            outs.append(o)
        self.last_lambda = [float(v) for v in lam.mean(dim=(0, 1)).detach()]
        self.last_bucket_norms = [float(S.norm(dim=(1, 2)).mean().detach())
                                  for S in buckets]
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class DNCLayer(nn.Module):
    """Differentiable Neural Computer, lite (candidate 15, phase 8).

    A small recurrent controller (GRU) wired to an explicit external
    memory matrix (N locations x W width — RAM, not a state vector).
    Content-based addressing (keys only — the 2019 fix #1, separate
    key/value memories), temporal linkage (forward only, power-2
    sharpening — fix #3 simplified), allocation + deallocation with
    masking (fix #2). 1 read head, 1 write head (paper: 4 read
    heads — labelled cut). The full 2016 DNC is NOT the build;
    this is DNC-lite, and if the linkage never sharpens the
    fallback is dnc_nolink (content + allocation only), run as a
    second model and labelled as that — NOT reported as "DNC".

    CORRECTION to the spec: the interface vector is 72 wide, not
    73 — 16+16+16+16 (keys/values/erase) + 5 single gates +
    3 read modes = 72. The spec's "Total I = 73" is an arithmetic
    slip (64+5+3 = 72).
    """

    def __init__(self, d, N=32, Wk=16, Wv=16, use_linkage=True):
        super().__init__()
        self.d, self.N, self.Wk, self.Wv = d, N, Wk, Wv
        self.use_linkage = use_linkage
        self.controller = nn.GRU(d + Wv, d, batch_first=True)
        # interface: kw(16) kr(16) vw(16) e(16) beta_w beta_r g_w g_a
        # f (1 each) pi(3) = 72. Weight ~ N(0, 0.02); biases set
        # below so the gates start near their intended values.
        self.interface = nn.Linear(d, 72)
        nn.init.normal_(self.interface.weight, std=0.02)
        nn.init.zeros_(self.interface.bias)
        with torch.no_grad():
            b = self.interface.bias
            b[66] = -2.0   # g_w: write mostly off at start
            b[67] = 0.0    # g_a
            b[68] = -2.0   # f: free almost nothing at start
            b[64] = -2.3   # beta_w: softplus ~ 0.1, +1 = 1.1
            b[65] = -2.3   # beta_r
            # e bias 0.0 (erase ~0.5 — will be learned down)
        self.read_proj = nn.Linear(Wv, d, bias=False)
        self.last_read_entropy = 0.0
        self.last_alloc_gate = 0.0
        self.last_free_gate = 0.0
        self.last_linkage_use = 0.0

    def _cosine(self, key, M):
        # key (B, W), M (B, N, W) -> sim (B, N); zero rows give 0
        kn = key.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        mn = M.norm(dim=-1).clamp(min=1e-6)
        return torch.einsum("bk,bnk->bn", key, M) / (kn * mn)

    def forward(self, x):
        B, T, _ = x.shape
        N, Wk, Wv = self.N, self.Wk, self.Wv
        dev, dt = x.device, x.dtype
        Mk = torch.zeros(B, N, Wk, device=dev, dtype=dt)
        Mv = torch.zeros(B, N, Wv, device=dev, dtype=dt)
        u = torch.zeros(B, N, device=dev, dtype=dt)
        L = torch.zeros(B, N, N, device=dev, dtype=dt)
        h = torch.zeros(1, B, self.d, device=dev, dtype=dt)
        r_prev = torch.zeros(B, Wv, device=dev, dtype=dt)
        w_w_prev = torch.zeros(B, N, device=dev, dtype=dt)
        w_r_prev = torch.zeros(B, N, device=dev, dtype=dt)
        outs = []
        ents, allocs, frees, links = [], [], [], []
        eye = torch.eye(N, device=dev, dtype=dt)
        for t in range(T):
            # controller step on (x_t, r_{t-1})
            _, h = self.controller(
                torch.cat([x[:, t], r_prev], dim=-1).unsqueeze(1), h)
            ht = h.squeeze(0)  # (B, d)
            iface = self.interface(ht)
            kw, kr = iface[:, 0:16], iface[:, 16:32]
            vw = iface[:, 32:48]
            e = torch.sigmoid(iface[:, 48:64])
            beta_w = F.softplus(iface[:, 64:65]) + 1.0
            beta_r = F.softplus(iface[:, 65:66]) + 1.0
            g_w = torch.sigmoid(iface[:, 66:67])
            g_a = torch.sigmoid(iface[:, 67:68])
            f = torch.sigmoid(iface[:, 68:69])
            pi = torch.softmax(iface[:, 69:72], dim=-1)  # (B, 3)
            # 1. freeing / masking: locations freed since the last
            # read must not match any key until rewritten.
            freed = (f * w_r_prev > 0.5).float()  # (B, N)
            if freed.any():
                Mk = Mk * (1 - freed).unsqueeze(-1)
                Mv = Mv * (1 - freed).unsqueeze(-1)
            keep = (1 - freed)  # (B, N)
            # content addressing (keys ONLY)
            cw = torch.softmax(beta_w * self._cosine(kw, Mk), dim=-1) * keep
            cw = cw / cw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            cr = torch.softmax(beta_r * self._cosine(kr, Mk), dim=-1) * keep
            cr = cr / cr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            # 2. retention + usage (deallocation)
            psi = 1 - f * w_r_prev  # (B, N)
            u = (u + w_w_prev - u * w_w_prev) * psi
            # 3. allocation weights (ascending usage, cumprod form)
            u_sorted, order = torch.sort(u, dim=1)
            a_sorted = (1 - u_sorted) * torch.cat(
                [torch.ones(B, 1, device=dev, dtype=dt),
                 torch.cumprod(u_sorted, dim=1)[:, :-1]], dim=1)
            a = torch.zeros_like(u).scatter(1, order, a_sorted)
            # 4. write weights
            w_w = g_w * (g_a * a + (1 - g_a) * cw)  # (B, N)
            # 5. memory write (erase + add, separately on Mk/Mv)
            erase = 1 - torch.einsum("bn,bw->bnw", w_w, e)
            Mk = Mk * erase + torch.einsum("bn,bw->bnw", w_w, kw)
            Mv = Mv * erase + torch.einsum("bn,bw->bnw", w_w, vw)
            # 6. linkage (forward only; power-2 sharpening at read)
            if self.use_linkage:
                L = (1 - w_w.unsqueeze(2) - w_w.unsqueeze(1)) * L \
                    + torch.einsum("bi,bj->bij", w_w, w_w_prev)
                L = L * (1 - eye)
            # 7. read weights (pi2 backward mode forced to 0 in v1)
            if self.use_linkage:
                L2 = L * L
                L_sharp = L2 / (L2.sum(dim=2, keepdim=True) + 1e-6)
                fwd = torch.einsum("bij,bj->bi", L_sharp.transpose(1, 2), w_r_prev)
                bwd = torch.einsum("bij,bj->bi", L_sharp, w_r_prev)
            else:
                fwd = torch.zeros_like(w_r_prev)
                bwd = torch.zeros_like(w_r_prev)
            pi0 = pi[:, 0:1]
            pi1 = pi[:, 1:2] if self.use_linkage else torch.zeros_like(pi[:, 1:2])
            pi2 = torch.zeros_like(pi[:, 2:3])  # forced to 0 in v1
            w_r = pi0 * cr + pi1 * fwd + pi2 * bwd
            w_r = w_r / w_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            # 8. read vector + output
            r_t = torch.einsum("bn,bnw->bw", w_r, Mv)
            outs.append(ht + self.read_proj(r_t))
            ents.append(float((-(w_r.clamp(min=1e-9) * w_r.clamp(min=1e-9).log()).sum(-1)).mean().detach()))
            allocs.append(float(g_a.mean().detach()))
            frees.append(float(f.mean().detach()))
            links.append(float(pi1.mean().detach()))
            r_prev, w_w_prev, w_r_prev = r_t, w_w, w_r
        self.last_read_entropy = sum(ents) / len(ents)
        self.last_alloc_gate = sum(allocs) / len(allocs)
        self.last_free_gate = sum(frees) / len(frees)
        self.last_linkage_use = sum(links) / len(links)
        return torch.stack(outs, dim=1)


class ProductKeyMemory(nn.Module):
    """Sparse product-key memory layer (candidate 16, phase 4).

    Replaces an FFN: the hidden state is projected to a query,
    split in halves, scored against two codebooks of 64 keys each
    (64x64 = 4096 slots), and only the top-8 slots are read. Values
    are dim 32 with a linear out-projection back to d, so the table
    is 4096x32 params — large on purpose (the mechanism IS a big
    table), but only 8 slots are read per token, so FLOPs stay
    close to an FFN. Top-k selection is by score; gradients flow
    through selected slots' values and scores (dead slots get no
    gradient — a known failure mode, logged via slot usage).
    self.last_slot_usage = fraction of the 4096 slots touched in
    the last forward pass; self.last_top1_share = mean share of
    the top-1 slot's softmax weight.
    """

    def __init__(self, d, n1=64, n2=64, dv=32, topk=8, cand=8):
        super().__init__()
        self.d, self.n1, self.n2, self.dv = d, n1, n2, dv
        self.topk, self.cand = topk, cand
        self.q_proj = nn.Linear(d, 32, bias=False)
        self.keys1 = nn.Parameter(torch.randn(n1, 16) * 0.1)
        self.keys2 = nn.Parameter(torch.randn(n2, 16) * 0.1)
        self.values = nn.Parameter(torch.randn(n1 * n2, dv) * 0.1)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.last_slot_usage = 0.0
        self.last_top1_share = 0.0

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x)
        q1, q2 = q[..., :16], q[..., 16:]
        s1 = q1 @ self.keys1.T                      # (B,T,64)
        s2 = q2 @ self.keys2.T
        _, idx1 = s1.topk(self.cand, dim=-1)        # (B,T,8)
        _, idx2 = s2.topk(self.cand, dim=-1)
        cand_scores = (s1.gather(-1, idx1).unsqueeze(-1)
                       + s2.gather(-1, idx2).unsqueeze(-2))  # (B,T,8,8)
        flat = cand_scores.reshape(B, T, self.cand * self.cand)
        top_scores, top_pos = flat.topk(self.topk, dim=-1)
        a = top_pos // self.cand
        b = top_pos % self.cand
        slot1 = idx1.gather(-1, a)
        slot2 = idx2.gather(-1, b)
        slot = slot1 * self.n2 + slot2              # (B,T,8)
        vals = self.values[slot]                    # (B,T,8,dv)
        w = torch.softmax(top_scores, dim=-1)
        self.last_top1_share = float(w[..., 0].mean().detach())
        with torch.no_grad():
            used = torch.unique(slot.detach()).numel()
            self.last_slot_usage = used / (self.n1 * self.n2)
        o = torch.einsum("btk,btkd->btd", w, vals)
        return self.o_proj(o)


class MemBlock(nn.Module):
    """Transformer block whose FFN is replaced by a memory layer."""

    def __init__(self, d, mixer, memory):
        super().__init__()
        self.mixer = mixer
        self.memory = memory
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        x = x + self.mixer(self.ln1(x))
        x = x + self.memory(self.ln2(x))
        return x


class BoundedSurpriseDeltaLayer(DeltaLayer):
    """Delta layer where the write gate comes from BOUNDED surprise.

    Phase 1's SurpriseDeltaLayer diverged at two learning rates: the
    surprise signal was a raw squared error, unbounded, so the learned
    weight could push beta to saturation and the state blew up. Here
    surprise is normalised against the batch mean and clamped to
    [0, 3] before the sigmoid, so beta can never saturate from one
    huge error: beta = sigmoid(w * clip(surprise / mean_surprise, 0, 3)
    + b), w init 1.0, b init -2.0 (beta ~0.12 at average surprise).
    The predictor is also detached from the write path the same way.
    Falsifier: if it still diverges, or if it does no better than
    plain DeltaNet on filler-heavy copy / MQAR, the surprise gate
    buys nothing even when bounded.
    """

    def __init__(self, d, dk=32, dv=32):
        super().__init__(d, dk, dv)
        self.predictor = nn.Linear(dv, d, bias=False)
        self.w_surprise = nn.Parameter(torch.tensor(1.0))
        self.b_surprise = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)
        S = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        prev_o = torch.zeros(B, self.dv, device=x.device, dtype=x.dtype)
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            pred = self.predictor(prev_o)
            surprise = ((pred - x[:, t]).detach() ** 2).mean(dim=1)  # (B,)
            # bounded: relative surprise, clamped — never saturates beta
            rel = surprise / (surprise.mean().detach() + 1e-6)
            rel = torch.clamp(rel, 0.0, 3.0)
            beta = torch.sigmoid(self.w_surprise * rel + self.b_surprise)
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta.unsqueeze(-1).unsqueeze(-1)
            err = vt - torch.einsum("bdk,bk->bd", S, kt)
            S = at * S + bt * torch.einsum("bk,bd->bkd", kt, err)
            o = torch.einsum("bkd,bk->bd", S, qt)
            outs.append(o)
            prev_o = o
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class TTTFastWeightLayer(nn.Module):
    """Test-time fast-weight memory, differentiable inner loop.

    A linear fast weight W (dk x dv) is updated once per chunk by a
    gradient step on reconstruction loss ||W^T k - v||^2 over the
    chunk (create_graph=True so the outer training learns a good
    inner-loop learning rate). Every chunk, the fast weight is also
    blended into a slow delta-rule state (consolidation), then reset
    toward the slow state. Output is read from the fast weight.

    causal_ttt (Matrix 31, Nov 21 2026 — the 101 leak fix): the
    default read happens AFTER the chunk's update, so a query at
    position t reads a weight trained on tokens t+1..t+15 of the
    same chunk — a non-causal leak. With causal_ttt=True the read
    happens BEFORE the update: queries see the weight as of the
    previous chunk only. Same chunk=16 dynamics otherwise (same
    resid/grad/update/consolidation). Default False = the old
    behavior exactly, so existing comparisons are preserved until
    a run opts in.
    """

    def __init__(self, d, dk=32, dv=32, chunk=16, lattice_dim=0,
                 causal_ttt=False):
        super().__init__()
        self.dk, self.dv, self.chunk = dk, dv, chunk
        self.causal_ttt = bool(causal_ttt)
        self.q_proj = nn.Linear(d, dk, bias=False)
        self.k_proj = nn.Linear(d, dk, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.o_proj = nn.Linear(dv, d, bias=False)
        self.log_lr = nn.Parameter(torch.tensor(math.log(0.1)))
        # Candidate 101 (Matrix 31): lattice conditions the query
        # read — q_proj_lat(z) added to q_proj(x), exactly
        # equivalent to concatenating [x; z] and projecting. The
        # projection is drawn by init_lattice(), AFTER all base
        # construction, so the base weights at the same seed are
        # unchanged. lattice_dim=0 builds no extra params and
        # forward() is untouched.
        self.lattice_dim = lattice_dim
        self.last_recon_loss = None  # eval-time diagnostic (99):
        # mean over chunks of mean squared reconstruction residual.
        # Set only when not training (no graph/sync cost in training).

    def init_lattice(self):
        """Draw the lattice tap projection (candidate 101)."""
        if self.lattice_dim and not hasattr(self, "q_proj_lat"):
            self.q_proj_lat = nn.Linear(self.lattice_dim, self.dk,
                                        bias=False)

    def forward(self, x, lattice_z=None):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        if lattice_z is not None and hasattr(self, "q_proj_lat"):
            # Candidate 101 tap: the lattice conditions the read.
            q = q + self.q_proj_lat(lattice_z) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        lr = torch.exp(self.log_lr)
        W = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        slow = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        recon = 0.0
        n_chunks = 0
        for start in range(0, T, self.chunk):
            end = min(start + self.chunk, T)
            kc = k[:, start:end]      # (B, C, dk)
            vc = v[:, start:end]      # (B, C, dv)
            qc = q[:, start:end]
            if self.causal_ttt:
                # Causal read (101 leak fix): queries see the fast
                # weight as of the previous chunk — nothing in this
                # chunk has been written yet, so no query can read
                # a key/value from a later position in the chunk.
                o = torch.einsum("bck,bkd->bcd", qc, W)
                outs.append(o)
            # inner step on reconstruction loss over this chunk.
            # Analytic gradient of mean((K W - V)^2) wrt W, so this
            # stays differentiable for outer training and works
            # under no_grad at eval time.
            resid = torch.einsum("bck,bkd->bcd", kc, W) - vc
            if not self.training:
                recon = recon + resid.detach().pow(2).mean().item()
                n_chunks += 1
            grad = (2.0 / (kc.size(1) * self.dv)) * torch.einsum("bck,bcd->bkd", kc, resid)
            W = W - lr * grad
            # consolidate: slow state absorbs the fast weight, then
            # fast weight is re-anchored halfway to the slow state
            slow = 0.9 * slow + 0.1 * W
            W = 0.5 * W + 0.5 * slow
            if not self.causal_ttt:
                o = torch.einsum("bck,bkd->bcd", qc, W)
                outs.append(o)
        if not self.training and n_chunks:
            self.last_recon_loss = recon / n_chunks
        o = torch.cat(outs, dim=1)
        return self.o_proj(o)


class SleepReplayLayer(TTTFastWeightLayer):
    """Sleep consolidation (candidate 29, phase 8).

    Subclasses TTTFastWeightLayer and adds a sleep phase: after each
    wake block, the layer replays the block's stored (key, value)
    pairs into the SLOW state with extra gradient steps — no new
    input, just rehearsal. The fast weight is untouched by sleep;
    the read for the block's tokens uses the fast W (as in the
    parent). Sleep affects future blocks via the slow state, so any
    MQAR gain must come through the slow state carrying consolidated
    pairs into the query positions — that is the mechanism.

    The dreaming/RL half of the sleep paradigm is NOT built (it
    needs a reward signal and synthetic-data generation this
    harness cannot express); a win here is a win for consolidation,
    not for the whole sleep paradigm.
    """

    def __init__(self, d, dk=32, dv=32, chunk=16, n_sleep=2):
        # CORRECTION to the spec (which said chunk=32): at chunk=32
        # the MQAR (25 tokens) and switch (26 tokens) sequences are
        # a SINGLE wake block, so the sleep phase runs after the
        # only block and can never affect any read — sleep_replay
        # and sleep_replay0 scored IDENTICAL loss to full precision
        # in the smoke test. chunk=16 matches the parent TTT's
        # chunk and puts the MQAR pairs in block 1 and the queries
        # in block 2, so the sleep phase can carry consolidated
        # pairs into the query positions (the mechanism the spec
        # itself describes). The control uses the same chunk=16,
        # so chunk size still cannot explain any gap.
        super().__init__(d, dk=dk, dv=dv, chunk=chunk)
        self.n_sleep = n_sleep
        self.last_sleep_gain = 0.0
        self.last_slow_norm = 0.0

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        lr = torch.exp(self.log_lr)
        sleep_lr = 0.5 * lr
        W = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        slow = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        replay_buffer = []
        gains = []
        for start in range(0, T, self.chunk):
            end = min(start + self.chunk, T)
            kc = k[:, start:end]      # (B, C, dk)
            vc = v[:, start:end]      # (B, C, dv)
            qc = q[:, start:end]
            # wake phase (as in the parent): chunk gradient, fast
            # update, blend into slow, re-anchor fast weight.
            resid = torch.einsum("bck,bkd->bcd", kc, W) - vc
            grad = (2.0 / (kc.size(1) * self.dv)) * torch.einsum("bck,bcd->bkd", kc, resid)
            W = W - lr * grad
            slow = 0.9 * slow + 0.1 * W
            W = 0.5 * W + 0.5 * slow
            # store the block's (k, v) detached in the replay buffer
            replay_buffer.append((kc.detach(), vc.detach()))
            # sleep phase: two extra gradient steps on the SLOW
            # state against the same block's reconstruction loss.
            kb, vb = replay_buffer[-1]
            loss_before = ((torch.einsum("bck,bkd->bcd", kb, slow) - vb) ** 2).mean()
            for _ in range(self.n_sleep):
                resid_s = torch.einsum("bck,bkd->bcd", kb, slow) - vb
                grad_s = (2.0 / (kb.size(1) * self.dv)) * torch.einsum("bck,bcd->bkd", kb, resid_s)
                slow = slow - sleep_lr * grad_s
            loss_after = ((torch.einsum("bck,bkd->bcd", kb, slow) - vb) ** 2).mean()
            gains.append(float((loss_before - loss_after).detach()))
            o = torch.einsum("bck,bkd->bcd", qc, W)
            outs.append(o)
        self.last_sleep_gain = sum(gains) / len(gains) if gains else 0.0
        self.last_slow_norm = float(slow.norm(dim=(1, 2)).mean().detach())
        o = torch.cat(outs, dim=1)
        return self.o_proj(o)


class SkipLayer(nn.Module):
    """Wraps a mixer with a per-token router: predictable tokens skip it.

    Router score comes from the norm of the token's delta from the
    previous token (a cheap surprise proxy). Tokens below a learned
    threshold skip the mixer and keep their input. Reports skip rate
    in self.last_skip_rate. Only meaningful on char-LM.
    """

    def __init__(self, d, mixer):
        super().__init__()
        self.mixer = mixer
        self.threshold = nn.Parameter(torch.tensor(0.5))
        self.last_skip_rate = 0.0

    def forward(self, x):
        # surprise proxy: distance from previous token embedding
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        surprise = ((x - prev) ** 2).mean(dim=-1, keepdim=True)  # (B,T,1)
        keep = (surprise > F.softplus(self.threshold)).float()
        self.last_skip_rate = float(1.0 - keep.mean())
        out = self.mixer(x)
        return x + keep * out


class SKMLayer(nn.Module):
    """Sorted-Key Memory: ordered buffer + differentiable binary search.

    Each token gets a learned scalar sort key and a value vector.
    Tokens are inserted into a buffer kept sorted by key (ordering by
    detached keys; gradients still flow through gathered keys/values).
    Retrieval is a continuous bisection: a position pointer starts at
    the middle and moves left/right by comparing the query key to the
    key at the current position (linearly interpolated, so it is
    differentiable). The final read is a soft window around the
    pointer. If the buffer is full, the slot farthest from the
    running mean query key is dropped (detached decision).
    """

    def __init__(self, d, n_slots=64, n_search=6):
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.n_search = n_search
        self.k_proj = nn.Linear(d, 1, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.5)))

    def _interp(self, K, pos):
        # K: (B, N), pos: (B,) float in [0, N-1]; linear interpolation
        N = K.size(1)
        pos = pos.clamp(0, N - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=N - 1)
        frac = (pos - lo.float()).unsqueeze(-1)
        return (K.gather(1, lo.unsqueeze(-1)) * (1 - frac)
                + K.gather(1, hi.unsqueeze(-1)) * frac).squeeze(-1)

    def forward(self, x):
        B, T, _ = x.shape
        keys = self.k_proj(x).squeeze(-1)          # (B, T)
        vals = self.v_proj(x)                      # (B, T, d)
        tau = torch.exp(self.log_tau)
        outs = []
        for t in range(T):
            # buffer built from tokens 0..t, sorted by detached key
            kb = keys[:, : t + 1]
            vb = vals[:, : t + 1]
            order = torch.argsort(kb.detach(), dim=1)
            Kb = torch.gather(kb, 1, order)
            Vb = torch.gather(vb, 1, order.unsqueeze(-1).expand(-1, -1, self.d))
            n = Kb.size(1)
            if n > self.n_slots:
                # drop slots farthest from the mean query key so far
                centre = kb.mean(dim=1, keepdim=True)
                keep = torch.argsort(-(Kb - centre).abs(), dim=1)[:, : self.n_slots]
                keep, _ = torch.sort(keep, dim=1)
                Kb = torch.gather(Kb, 1, keep)
                Vb = torch.gather(Vb, 1, keep.unsqueeze(-1).expand(-1, -1, self.d))
                n = self.n_slots
            # continuous bisection on the query key of the current token
            qk = keys[:, t]
            pos = torch.full((B,), (n - 1) / 2.0, device=x.device, dtype=x.dtype)
            span = (n - 1) / 2.0
            for _ in range(self.n_search):
                mid_key = self._interp(Kb, pos)
                go_right = torch.sigmoid((qk - mid_key) / tau)
                span = span / 2.0
                pos = pos + (2 * go_right - 1) * span
            # soft window read around the final pointer
            idx = torch.arange(n, device=x.device, dtype=x.dtype).unsqueeze(0)
            w = torch.softmax(-((idx - pos.unsqueeze(1)) ** 2) / 2.0, dim=1)
            o = torch.einsum("bn,bnd->bd", w, Vb)
            outs.append(o)
        o = torch.stack(outs, dim=1)
        return self.o_proj(o)


class SCMLayer(nn.Module):
    """Stack + Counter Machine: soft push/pop stack and scalar counters.

    A controller MLP outputs push/pop/no-op weights and a counter
    delta. The stack is a tensor of max_depth slots; push and pop
    are soft shifts (interpolation between the stack and its shifted
    copy), so the whole thing is differentiable. Counters are
    scalars updated by a tanh delta with a learned reset gate.
    Read = top of stack + counters.
    """

    def __init__(self, d, max_depth=32, n_counters=2, push_dim=16):
        super().__init__()
        self.d = d
        self.max_depth = max_depth
        self.n_counters = n_counters
        self.push_dim = push_dim
        self.controller = nn.Sequential(
            nn.Linear(d + push_dim + n_counters, 32), nn.Tanh(),
            nn.Linear(32, 3 + n_counters * 2))
        self.push_proj = nn.Linear(d, push_dim, bias=False)
        self.read_proj = nn.Linear(push_dim + n_counters, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        S = torch.zeros(B, self.max_depth, self.push_dim, device=x.device, dtype=x.dtype)
        counters = torch.zeros(B, self.n_counters, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            xt = x[:, t]
            top = S[:, 0]
            ctrl = self.controller(torch.cat([xt, top, counters], dim=-1))
            acts = torch.softmax(ctrl[:, :3], dim=-1)      # push, pop, noop
            a_push, a_pop = acts[:, 0:1], acts[:, 1:2]
            dc = torch.tanh(ctrl[:, 3:3 + self.n_counters])
            reset = torch.sigmoid(ctrl[:, 3 + self.n_counters:])
            push_vec = self.push_proj(xt)
            # soft push: shift down, insert at top
            pushed = torch.cat([push_vec.unsqueeze(1), S[:, :-1]], dim=1)
            S_push = (1 - a_push.unsqueeze(-1)) * S + a_push.unsqueeze(-1) * pushed
            # soft pop: shift up
            popped = torch.cat([S[:, 1:], torch.zeros_like(S[:, :1])], dim=1)
            S = (1 - a_pop.unsqueeze(-1)) * S_push + a_pop.unsqueeze(-1) * popped
            counters = (1 - reset) * counters + dc
            read = torch.cat([S[:, 0], counters], dim=-1)
            outs.append(self.read_proj(read))
        return torch.stack(outs, dim=1)


class ARMTLayer(nn.Module):
    """Associative Recurrent Memory Transformer layer (candidate 22).

    Sequence split into segments of seg=8 tokens. Inside a segment,
    causal self-attention does the local work. Across segments, a
    per-layer associative memory matrix M (dk x dv) is carried
    forward: queries in a segment read M^T q (memory written by
    EARLIER segments only), then the segment's tokens are written
    into M with the delta rule (same init as DeltaLayer: beta ~
    sigmoid(-2), alpha ~ sigmoid(+2)). M starts at zero each forward
    pass, so the store holds only the current context — RMT's memory
    tokens replaced by a proper associative matrix. The memory size
    grows with the number of segments, not the parameter count.
    """

    def __init__(self, d, dk=32, dv=32, seg=8, n_heads=4):
        super().__init__()
        self.dk, self.dv, self.seg = dk, dv, seg
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.q_proj = nn.Linear(d, dk, bias=False)
        self.k_proj = nn.Linear(d, dk, bias=False)
        self.v_proj = nn.Linear(d, dv, bias=False)
        self.a_proj = nn.Linear(d, 1)
        self.b_proj = nn.Linear(d, 1)
        self.o_proj = nn.Linear(dv, d, bias=False)
        nn.init.zeros_(self.b_proj.weight)
        nn.init.constant_(self.b_proj.bias, -2.0)
        nn.init.zeros_(self.a_proj.weight)
        nn.init.constant_(self.a_proj.bias, 2.0)
        self.last_write_beta = 0.0

    def forward(self, x):
        B, T, _ = x.shape
        seg = self.seg
        q = self.q_proj(x) / math.sqrt(self.dk)
        k = self.k_proj(x)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.a_proj(x)).squeeze(-1)  # (B,T)
        beta = torch.sigmoid(self.b_proj(x)).squeeze(-1)
        self.last_write_beta = float(beta.mean().detach())
        M = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=x.dtype)
        outs = []
        for s in range(0, T, seg):
            xs = x[:, s:s + seg]
            L = xs.size(1)
            mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
            att, _ = self.attn(xs, xs, xs, attn_mask=mask, need_weights=False)
            # Read the carried memory (previous segments only).
            qs = q[:, s:s + seg]  # (B,L,dk)
            mem = torch.einsum("bkd,blk->bld", M, qs)
            outs.append(att + self.o_proj(mem))
            # Write this segment into the memory (delta rule).
            for t in range(L):
                kt = k[:, s + t]
                vt = v[:, s + t]
                at = alpha[:, s + t].unsqueeze(-1).unsqueeze(-1)
                bt = beta[:, s + t].unsqueeze(-1).unsqueeze(-1)
                err = vt - torch.einsum("bdk,bk->bd", M, kt)
                M = at * M + bt * torch.einsum("bk,bd->bkd", kt, err)
        return torch.cat(outs, dim=1)


class HRMLayer(nn.Module):
    """Hierarchical Reasoning Model layer (candidate 24).

    Two recurrent modules at different timescales, weights tied
    within each module across cycles (like TRMLayer). Per cycle:
    the fast worker L runs n_fast=3 steps conditioned on the slow
    planner's state (z <- L(z + x + h)), then the slow planner
    updates once from the fast module's final state
    (h <- H(h + z)). 3 cycles. The fast state resets each cycle;
    the slow state carries over. No deep supervision (train.py only
    scores final logits — same omission as TRMLayer, noted).
    self.last_slow_delta / last_fast_delta record mean |state change|
    per cycle/step: if the slow delta stays ~1.0 like TRM's
    z_delta, the hierarchy did not fix convergence.
    """

    def __init__(self, d, n_cycles=3, n_fast=3):
        super().__init__()
        self.d = d
        self.n_cycles, self.n_fast = n_cycles, n_fast
        self.slow = Block(d, CausalAttention(d))
        self.fast = Block(d, CausalAttention(d))
        self.last_slow_delta = 0.0
        self.last_fast_delta = 0.0

    def forward(self, x):
        h = torch.zeros_like(x)  # slow planner state
        slow_deltas, fast_deltas = [], []
        z = torch.zeros_like(x)
        for _ in range(self.n_cycles):
            z = torch.zeros_like(x)  # fast worker resets each cycle
            for _ in range(self.n_fast):
                prev_z = z
                z = self.fast(z + x + h)
                fast_deltas.append(float((z - prev_z).abs().mean().detach()))
            prev_h = h
            h = self.slow(h + z)
            slow_deltas.append(float((h - prev_h).abs().mean().detach()))
        self.last_slow_delta = sum(slow_deltas) / len(slow_deltas)
        self.last_fast_delta = sum(fast_deltas) / len(fast_deltas)
        return z + h


class MemReasonerLayer(nn.Module):
    """MemReasoner layer (candidate 23).

    The input is segmented into 8-token slots; each slot is encoded
    to a memory vector (mean-pool + linear); a bidirectional GRU
    over the slot sequence learns the relative temporal order of
    the facts. Each token's query then reads the memory in 2 hops
    (q <- q + read, twice) under a causal slot mask: a token can
    only read slots that ended before it, so early tokens read
    nothing (weights zeroed when no slot is available — never a
    uniform read over future slots). Output is a residual read.
    self.last_hop_entropy records the mean attention entropy of
    hop 1 and hop 2: if hop 2 reads the same slot as hop 1, the
    iteration is doing nothing.
    """

    def __init__(self, d, seg=8, n_hops=2):
        super().__init__()
        self.d, self.seg, self.n_hops = d, seg, n_hops
        self.slot_proj = nn.Linear(d, d)
        self.gru = nn.GRU(d, d // 2, bidirectional=True, batch_first=True)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.last_hop_entropy = (0.0, 0.0)

    def forward(self, x):
        B, T, _ = x.shape
        seg = self.seg
        nS = (T + seg - 1) // seg
        pad = nS * seg - T
        xp = F.pad(x, (0, 0, 0, pad)) if pad else x
        slots = xp.view(B, nS, seg, self.d).mean(dim=2)  # (B,nS,d)
        slots = self.slot_proj(slots)
        mem, _ = self.gru(slots)  # (B,nS,d), order-aware
        q = self.q_proj(x) / math.sqrt(self.d)
        slot_end = (torch.arange(nS, device=x.device) + 1) * seg - 1
        t_idx = torch.arange(T, device=x.device)
        avail = slot_end.unsqueeze(0) < t_idx.unsqueeze(1)  # (T,nS)
        has_any = avail.any(dim=-1).view(1, T, 1).float()  # (1,T,1)
        ents = []
        for _ in range(self.n_hops):
            scores = torch.einsum("btd,bnd->btn", q, mem)
            scores = scores.masked_fill(~avail, -1e9)
            w = torch.softmax(scores, dim=-1)
            w = w * has_any  # rows with no available slot read nothing
            ent = -(w.clamp(min=1e-9) * w.clamp(min=1e-9).log()).sum(-1)
            ents.append(float(ent.mean().detach()))
            read = torch.einsum("btn,bnd->btd", w, mem)
            q = q + read
        self.last_hop_entropy = tuple(ents)
        return x + self.o_proj(q)


def _base(vocab, d):
    return nn.Embedding(vocab, d), nn.Linear(d, vocab)


class SequenceModel(nn.Module):
    def __init__(self, vocab, d=64, layers=None, kind="transformer"):
        super().__init__()
        self.kind = kind
        self.emb, self.head = _base(vocab, d)
        self.layers = nn.ModuleList(layers)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(name, vocab, d=64, chunk=16, causal_ttt=False):
    def attn():
        return Block(d, CausalAttention(d))

    def delta():
        return Block(d, DeltaLayer(d))

    def surprise():
        return Block(d, SurpriseDeltaLayer(d))

    def ttt():
        return Block(d, TTTFastWeightLayer(d, chunk=chunk,
                                           causal_ttt=causal_ttt))

    def bounded():
        return Block(d, BoundedSurpriseDeltaLayer(d))

    def rlt():
        return RLTLayer(d)

    def trm():
        return TRMLayer(d, r_train=3)

    def act_trm():
        return ACTTRMLayer(d)

    def omega():
        return Block(d, OmegaLayer(d))

    def omega2():
        return Block(d, OmegaV2Layer(d))

    def atlas_maps():
        return Block(d, OmegaV2Layer(d, use_muon=False))

    def loglin():
        return Block(d, LogLinearGDNLayer(d))

    def sleep():
        return Block(d, SleepReplayLayer(d, chunk=16, n_sleep=2))

    def sleep0():
        return Block(d, SleepReplayLayer(d, chunk=16, n_sleep=0))

    def nsa():
        return Block(d, NSALayer(d))

    def pkm():
        return MemBlock(d, CausalAttention(d), ProductKeyMemory(d))

    if name == "transformer":
        return SequenceModel(vocab, d, [attn(), attn()], "transformer")
    if name == "nsa":
        # NOVEL candidate 17 (phase 4): native sparse attention,
        # 2 layers, block 8 / top-2 blocks / window 16.
        return SequenceModel(vocab, d, [nsa(), nsa()], "nsa")
    if name == "omega":
        # NOVEL candidate 14 v1 (phase 4): Omega-rule windowed
        # test-time memory, 2 layers, no feature maps / no Muon yet.
        return SequenceModel(vocab, d, [omega(), omega()], "omega")
    if name == "atlas_v2":
        # NOVEL candidate 25 (phase 8): Omega rule + polynomial
        # feature maps (153-dim phi on a 16-dim projected key) +
        # Muon-lite (3 Newton-Schulz iterations). Atlas-minus-phi*.
        return SequenceModel(vocab, d, [omega2(), omega2()], "atlas_v2")
    if name == "atlas_maps":
        # Ablation for candidate 25: same as atlas_v2 but the
        # Newton-Schulz step is skipped (plain GD on the momentum).
        # Separates the maps ingredient from the Muon ingredient.
        return SequenceModel(vocab, d, [atlas_maps(), atlas_maps()], "atlas_maps")
    if name == "loglin_gdn":
        # NOVEL candidate 27 (phase 8): Log-Linear Gated DeltaNet —
        # Fenwick-tree multi-scale delta-rule state, 8 buckets,
        # per-level lambda weights. Built on the DeltaLayer rule.
        return SequenceModel(vocab, d, [loglin(), loglin()], "loglin_gdn")
    if name == "sleep_replay":
        # NOVEL candidate 29 (phase 8): TTT fast-weight layer +
        # sleep consolidation — after each 32-token wake block, the
        # block's (k, v) pairs are replayed into the slow state with
        # 2 extra gradient steps. The no-replay control is the SAME
        # class with n_sleep=0, so the only difference is sleep.
        return SequenceModel(vocab, d, [sleep(), sleep()], "sleep_replay")
    if name == "sleep_replay0":
        # Control for candidate 29: identical to sleep_replay but
        # with the sleep phase off (n_sleep=0). Must run in the
        # same matrix — the falsifier is the gap to this control.
        return SequenceModel(vocab, d, [sleep0(), sleep0()], "sleep_replay0")
    if name == "dnc":
        # NOVEL candidate 15 (phase 8): DNC-lite — GRU controller +
        # explicit external memory (N=32 x 16 key/value), content
        # addressing, allocation/deallocation, forward linkage.
        # Stands alone (not a Block mixer): it contains its own
        # controller. ~42k params — less than half the transformer.
        return SequenceModel(vocab, d, [DNCLayer(d)], "dnc")
    if name == "dnc_nolink":
        # Fallback for candidate 15: same class with the linkage
        # forced off (content addressing + allocation only).
        # Labelled as that — NOT reported as "DNC".
        return SequenceModel(vocab, d, [DNCLayer(d, use_linkage=False)], "dnc_nolink")
    if name == "dnc_n16":
        # MQAR control for candidate 15: N=16 locations for 8
        # pairs, so it cannot just memorise the whole task.
        return SequenceModel(vocab, d, [DNCLayer(d, N=16)], "dnc_n16")
    if name == "pkm":
        # NOVEL candidate 16 (phase 4): transformer with the second
        # layer's FFN replaced by a product-key memory table.
        return SequenceModel(vocab, d, [attn(), pkm()], "pkm")
    if name == "rlt":
        # NOVEL candidate 12 (phase 3): 1 causal encoder layer +
        # 1 recurrent-looped decoder layer with cross-token feedback.
        return SequenceModel(vocab, d, [attn(), rlt()], "rlt")
    if name == "trm":
        # NOVEL candidate 13 (phase 3): one shared block recursed
        # 3x on its own latent state (test-time dial via --eval_r).
        return SequenceModel(vocab, d, [trm()], "trm")
    if name == "trm_ttt":
        # NOVEL candidate 18 (phase 4): TTT fast-weight layer
        # first (language modelling), then a TRM recursion layer
        # (recall refinement) on top. Tests whether the two poles
        # combine: TTT owns LM, TRM owns recall.
        return SequenceModel(vocab, d, [ttt(), trm()], "trm_ttt")
    if name == "act_trm_attn":
        # NOVEL candidate 55 (phase 11): the trm_attn stack exactly,
        # but the TRM layer's fixed 3 recursions are replaced by
        # Graves ACT (per-position halting, ponder cost) — the
        # switch comparison against trm_attn is clean: same stack,
        # only the recursion is adaptive.
        return SequenceModel(vocab, d, [act_trm(), attn()], "act_trm_attn")
    if name == "trm_attn":
        # NOVEL candidate 19 (phase 4): TRM recursion layer first,
        # then a full attention layer. Tests whether attention on
        # top of the refined latent adds the switch adaptivity
        # that TRM alone lacks (31.5% vs transformer 48.6%).
        return SequenceModel(vocab, d, [trm(), attn()], "trm_attn")
    if name == "ttt_trm_attn":
        # NOVEL candidate 21 (phase 6): the three-pole stack —
        # TTT layer (language modelling), TRM recursion layer
        # (recall), attention layer (adaptation), in that order.
        # Each pole is owned by a different layer. If any stack
        # can own all three poles, it is this one.
        return SequenceModel(vocab, d, [ttt(), trm(), attn()], "ttt_trm_attn")
    if name == "deltanet":
        return SequenceModel(vocab, d, [delta(), delta()], "deltanet")
    if name == "hybrid31":
        return SequenceModel(vocab, d, [delta(), delta(), delta(), attn()], "hybrid31")
    if name == "surprise_delta":
        return SequenceModel(vocab, d, [surprise(), surprise()], "surprise_delta")
    if name == "bounded_surprise":
        return SequenceModel(vocab, d, [bounded(), bounded()], "bounded_surprise")
    if name == "ttt_fastweight":
        return SequenceModel(vocab, d, [ttt(), ttt()], "ttt_fastweight")
    if name == "ttt_hybrid":
        # NOVEL candidate 6 (phase 2): TTT fast-weight layer for
        # language modelling + one full attention layer for exact
        # recall, in a 2-layer param-matched stack.
        return SequenceModel(vocab, d, [ttt(), attn()], "ttt_hybrid")
    if name == "ttt_hybrid4":
        # NOVEL candidate 7 (phase 2): 3:1 rhythm with TTT instead
        # of DeltaNet — TTT, TTT, TTT, Attention.
        return SequenceModel(vocab, d, [ttt(), ttt(), ttt(), attn()], "ttt_hybrid4")
    if name == "ttt_delta_hybrid":
        # NOVEL candidate 8 (phase 2): TTT + DeltaNet + DeltaNet +
        # Attention — all three mixing styles in one stack.
        return SequenceModel(vocab, d, [ttt(), delta(), delta(), attn()],
                             "ttt_delta_hybrid")
    if name == "skip_lm":
        return SequenceModel(vocab, d, [attn(), SkipLayer(d, attn().mixer)], "skip_lm")
    if name == "skm":
        return SequenceModel(vocab, d, [Block(d, SKMLayer(d)), Block(d, SKMLayer(d))], "skm")
    if name == "scm":
        return SequenceModel(vocab, d, [Block(d, SCMLayer(d)), Block(d, SCMLayer(d))], "scm")
    if name == "armt":
        # NOVEL candidate 22 (phase 7): segment-level associative
        # memory (ARMT) — local attention inside 8-token segments,
        # a delta-rule associative matrix carried across segments.
        return SequenceModel(vocab, d, [Block(d, ARMTLayer(d)), Block(d, ARMTLayer(d))], "armt")
    if name == "memreasoner":
        # NOVEL candidate 23 (phase 7): ordered episodic memory
        # (BiGRU over slots) + 2-hop iterative read, then attention.
        return SequenceModel(vocab, d, [MemReasonerLayer(d), Block(d, CausalAttention(d))], "memreasoner")
    if name == "hrm":
        # NOVEL candidate 24 (phase 7): two-timescale recursion —
        # slow planner / fast worker, 3 cycles x 3 fast steps.
        return SequenceModel(vocab, d, [HRMLayer(d)], "hrm")
    raise ValueError(name)


