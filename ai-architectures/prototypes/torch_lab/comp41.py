"""Candidate 41 — Stack + Register Composition.

One small transformer trunk (d=64, same as 39/40) feeding two
auxiliary devices, reused as-is from the candidates that proved
them:

  * 39's content-addressed stack (casm.CASLayer): push/pop/no-op,
    depth 32, occupancy mask, content-addressed soft read. Its read
    output is concatenated to the trunk hidden state for the
    retrieval/copy head.
  * 40's 6-bit binary register (bincount.BinCountLayer): fixed
    ripple-carry adder, learned input gate, pre-update read. The
    parity head reads ONLY b_0 (zero-init, the 40 lesson).

Separate heads per task family, so no head can borrow the other
device's signal: the parity head sees only the register, the
retrieval/copy head sees only trunk + stack read. The register's
read_proj output is never fed to any head; the stack read is never
fed to the parity head. Cross-task ablations are therefore
structural (a device cannot affect the other family's head), and
the within-task ablations are the real tests: stack-zero must kill
rcopy/MQAR, register-zero must kill parity.

Per-task device execution: on a parity step only the register runs;
on a retrieval step only the stack runs. A device that is not run
receives no gradient on that step, which is exactly the separation
the spec asks for — the trunk is the only shared parameter, and it
is trained by all three tasks in alternation.

Vocab: one shared embedding/head vocab of 64 (the largest task
vocab, MQAR). Parity tokens/targets are 0/1, rcopy 0..15, MQAR
0..63 — all valid indices in the shared vocab.

Usage (via train_comp41.py):
  python3 train_comp41.py --tasks parity,rcopy --steps 400 --train-len 8
      (smoke test: 200 steps each, joint)
  python3 train_comp41.py --steps 2000
      (headline: parity/rcopy/mqar alternating, 2000 steps total)
"""
import torch
import torch.nn as nn

from bincount import BinCountLayer
from casm import CASLayer
from models import Block, CausalAttention

SHARED_VOCAB = 64


class Comp41Model(nn.Module):
    def __init__(self, d=64, k=6, max_depth=32, key_dim=16, push_dim=16,
                 vocab=SHARED_VOCAB):
        super().__init__()
        self.d = d
        self.k = k
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, d)
        # Trunk: same 2-layer causal attention trunk as the flat
        # transformer baseline (d=64).
        self.trunk = nn.ModuleList(
            [Block(d, CausalAttention(d)), Block(d, CausalAttention(d))])
        self.ln = nn.LayerNorm(d)
        # Devices, reused as-is.
        self.cas = CASLayer(d, max_depth=max_depth, key_dim=key_dim,
                            push_dim=push_dim)
        self.counter = BinCountLayer(d, k=k)
        # Retrieval/copy head: trunk hidden state + stack read.
        self.ret_head = nn.Linear(2 * d, vocab)
        # Parity head: register bit 0 ONLY, zero-init (the 40
        # lesson — a default-init linear head dominates the tiny
        # b_0 signal).
        self.parity_head = nn.Linear(1, 2)
        with torch.no_grad():
            self.parity_head.weight.zero_()
            self.parity_head.bias.zero_()

    def forward(self, x, task):
        h = self.emb(x)
        for blk in self.trunk:
            h = blk(h)
        if task == "parity":
            # Pre-update read is built into BinCountLayer: the
            # output at position t counts tokens 0..t-1 (the 38
            # head-delay lesson), so the label at position `length`
            # reads exactly the parity of the tokens before it.
            # Raw tokens are passed, so the bit is the token itself.
            self.counter(h, tokens=x)
            return self.parity_head(self.counter.last_b0.unsqueeze(-1))
        # Retrieval / copy: stack read concatenated to the trunk
        # hidden state. The register does not run on these steps.
        read = self.cas(h)
        hret = torch.cat([self.ln(h), read], dim=-1)
        return self.ret_head(hret)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
