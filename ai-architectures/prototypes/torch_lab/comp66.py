"""Candidate 66 — 36's Stack, Ported Faithfully (59's stack column
with 36's vocab-matched rcopy head).

comp59.Comp59Model copied with ONE change: rcopy_head goes from
Linear(d, 64) to Linear(d, 16), the width 36 actually trained with.
Construction order, layer args, embedding (64 rows), recall and
parity columns all unchanged, so the stack column's seed-0 init is
identical to 63's failing init. Only the head draw differs in shape.

Original 59 docstring follows:

Candidate 59 — Progressive Columns: 52-Read + Stack + Counter.

Three columns sharing ONLY the token embedding (Progressive
Networks' column-per-task shape, lateral connections deliberately
removed): 52's load-trained read for MQAR, 36's stack for rcopy,
40's binary counter for parity. No router, no gate, no gradient
surgery. Each column has its own head for its own task; the
counter's output is not read on non-parity tasks, the stack's
output is not read on non-rcopy tasks, the read's output is not
read on non-MQAR tasks.

Columns (all lifted unchanged from their own models):
- Recall: 52's exact model minus its embedding — 2 Blocks of the
  sparse Hopfield read (TwoHopReadLayer, hops=1, as in 58's
  control) + LayerNorm + vocab head. Trained at load (tp64).
- Reversal: 36's stack as built in 36 — 2 Blocks of SCMLayer
  (the mixer, as in build_model "scm") + LayerNorm + vocab head.
  The SCM's internal counters are part of 36's device as built;
  "counter detached" means 40's counter is the parity device, not
  the SCM's counters — the parity head never reads them.
- Parity: 40's BinCountLayer fed from the shared embedding
  directly (tokens passed, as in 40) + parity head reading ONLY
  the register's LSB, zero-init (the 40 lesson).

If this passes it is coexistence, not composition — no shared
trunk was composed through. What it settles is whether
composition failed because of trunk interference or because
joint training itself breaks devices.
"""
import torch
import torch.nn as nn

from bincount import BinCountLayer
from load58 import TwoHopReadLayer
from models import Block
from scm import SCMLayer

SHARED_VOCAB = 64


class Comp66Model(nn.Module):
    def __init__(self, d=64, k=6, vocab=SHARED_VOCAB, key_dim=16,
                 val_dim=16, top_k=8, max_depth=32, push_dim=16):
        super().__init__()
        self.d = d
        self.k = k
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, d)
        # Recall column — 52's exact model minus its embedding.
        self.recall_layers = nn.ModuleList([
            Block(d, TwoHopReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                     top_k=top_k, max_pos=512, hops=1))
            for _ in range(2)])
        self.ln_recall = nn.LayerNorm(d)
        self.mqar_head = nn.Linear(d, vocab)
        # Reversal column — 36's stack as built in 36.
        self.stack_layers = nn.ModuleList([
            Block(d, SCMLayer(d, max_depth=max_depth, n_counters=2,
                              push_dim=push_dim))
            for _ in range(2)])
        self.ln_stack = nn.LayerNorm(d)
        self.rcopy_head = nn.Linear(d, 16)  # 66: vocab-matched head (36 trained 16-way)
        # Parity column — 40's counter, fed from the embedding.
        self.counter = BinCountLayer(d, k=k)
        self.parity_head = nn.Linear(1, 2)
        with torch.no_grad():
            self.parity_head.weight.zero_()
            self.parity_head.bias.zero_()

    def forward(self, x, task):
        h = self.emb(x)
        if task == "parity":
            self.counter(h, tokens=x)
            return self.parity_head(self.counter.last_b0.unsqueeze(-1))
        if task == "mqar":
            for blk in self.recall_layers:
                h = blk(h)
            return self.mqar_head(self.ln_recall(h))
        # rcopy: stack column only.
        for blk in self.stack_layers:
            h = blk(h)
        return self.rcopy_head(self.ln_stack(h))

    def recall_mixers(self):
        return [blk.mixer for blk in self.recall_layers]

    def stack_mixers(self):
        return [blk.mixer for blk in self.stack_layers]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
