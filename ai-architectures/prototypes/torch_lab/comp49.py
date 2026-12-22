"""Candidate 49 — Separate-Trunk Composition.

Clone of candidate 41's Comp41Model (comp41.py) with the shared
trunk split in two: a parity trunk feeds only the register and the
parity head, a retrieval trunk feeds only the stack and the
retrieval/copy head. The two trunks share only the token
embedding. Total trunk depth is still 2 blocks in variant 1
(1 block per trunk), so the build is parameter-matched to 41/44
by construction — the only new parameters are a second final
LayerNorm (~128 params; n_params() is reported in the result
JSON and should match 41's 120,009 within ~1%).

Devices reused as-is from the candidates that proved them:
  * 39's content-addressed stack (casm.CASLayer)
  * 40's 6-bit binary register (bincount.BinCountLayer)

Heads and task routing are identical to 41's — the only change
is which trunk each task uses. Each trunk has its own final
LayerNorm: ln_ret on the retrieval path (as in 41) and
ln_parity on the parity path (the parity path in 41 ran the
register on raw trunk output; here the parity trunk's own
LayerNorm normalises it — if the smoke shows parity stuck at
chance while retrieval trains, ln_parity is the first suspect
after the zero-init head).

Variant 2 (n_blocks=2, ~2x trunk params) is the capacity upper
bound, run only if variant 1 fails; a variant-2-only pass is a
WEAKENED PASS (capacity did it, not the split).

No gradient surgery: there is no shared trunk left to project
on, so PCGrad/CAGrad are not used and cannot confound the
result. The comparator is 44's PCGrad-off control (rcopy 37.4%,
MQAR 23.8%, parity 100%) — same paired batches, same seeds,
same steps; the trunk split is the only difference.

Usage (via train_comp49.py):
  python3 train_comp49.py --steps 200 --train-len 8
      (smoke test: 200 paired steps)
  python3 train_comp49.py --steps 2000 --sweep
      (headline: 2000 paired steps, MQAR pair sweep)
  python3 train_comp49.py --steps 2000 --sweep --blocks-per-trunk 2
      (variant 2, only if variant 1 fails)
"""
import torch
import torch.nn as nn

from bincount import BinCountLayer
from casm import CASLayer
from models import Block, CausalAttention

SHARED_VOCAB = 64


class Comp49Model(nn.Module):
    def __init__(self, d=64, k=6, max_depth=32, key_dim=16, push_dim=16,
                 vocab=SHARED_VOCAB, n_blocks=1):
        super().__init__()
        self.d = d
        self.k = k
        self.vocab = vocab
        self.n_blocks = n_blocks
        self.emb = nn.Embedding(vocab, d)
        # Two trunks, one per task family. Variant 1: 1 block each
        # (2 blocks total, parameter-matched to 41/44).
        self.trunk_parity = nn.ModuleList(
            [Block(d, CausalAttention(d)) for _ in range(n_blocks)])
        self.ln_parity = nn.LayerNorm(d)
        self.trunk_ret = nn.ModuleList(
            [Block(d, CausalAttention(d)) for _ in range(n_blocks)])
        self.ln_ret = nn.LayerNorm(d)
        # Devices, reused as-is.
        self.cas = CASLayer(d, max_depth=max_depth, key_dim=key_dim,
                            push_dim=push_dim)
        self.counter = BinCountLayer(d, k=k)
        # Retrieval/copy head: retrieval-trunk hidden state + stack read.
        self.ret_head = nn.Linear(2 * d, vocab)
        # Parity head: register bit 0 ONLY, zero-init (the 40 lesson).
        self.parity_head = nn.Linear(1, 2)
        with torch.no_grad():
            self.parity_head.weight.zero_()
            self.parity_head.bias.zero_()

    def forward(self, x, task):
        h = self.emb(x)
        if task == "parity":
            for blk in self.trunk_parity:
                h = blk(h)
            h = self.ln_parity(h)
            # Pre-update read is built into BinCountLayer: the
            # output at position t counts tokens 0..t-1 (the 38
            # head-delay lesson), so the label at position `length`
            # reads exactly the parity of the tokens before it.
            self.counter(h, tokens=x)
            return self.parity_head(self.counter.last_b0.unsqueeze(-1))
        # Retrieval / copy: stack read concatenated to the
        # retrieval-trunk hidden state. The register does not run
        # on these steps.
        for blk in self.trunk_ret:
            h = blk(h)
        read = self.cas(h)
        hret = torch.cat([self.ln_ret(h), read], dim=-1)
        return self.ret_head(hret)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
