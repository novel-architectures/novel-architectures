"""Candidate 68 — Teacher-Forced Stack with Entropy Floor.

comp66.Comp66Model copied UNCHANGED (only the class name): 59's
Comp59Model with the 16-way rcopy head. Construction order and
inits unchanged, so the seed-0/seed-1 stack weights are the same
draws 66's gate used — the comparison is clean. The training
changes (teacher forcing, aux action CE, entropy floor) live in
train_comp68.py + the teacher-forcing hooks in scm.py (68);
the model itself has no new parameters.
"""
import torch
import torch.nn as nn

from bincount import BinCountLayer
from lattice import LatticeBlock
from load58 import TwoHopReadLayer
from models import Block
from scm import SCMLayer

SHARED_VOCAB = 64


class Comp68Model(nn.Module):
    def __init__(self, d=64, k=6, vocab=SHARED_VOCAB, key_dim=16,
                 val_dim=16, top_k=8, max_depth=32, push_dim=16,
                 ctrl_hidden=32, lattice=False):
        super().__init__()
        self.d = d
        self.k = k
        self.vocab = vocab
        self.lattice = bool(lattice)
        self.emb = nn.Embedding(vocab, d)
        # Candidate 101 (Matrix 31): lattice=True builds a
        # LatticeBlock per block instead of a plain Block, in the
        # same order — base weights at the same seed are 85's
        # weights, lattice params draw after each block's base
        # params. lattice=False builds exactly what 85 builds.
        blk = LatticeBlock if lattice else Block
        lat_dim = 64 if lattice else 0
        # Recall column — 52's exact model minus its embedding.
        self.recall_layers = nn.ModuleList([
            blk(d, TwoHopReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                   top_k=top_k, max_pos=512, hops=1))
            for _ in range(2)])
        self.ln_recall = nn.LayerNorm(d)
        self.mqar_head = nn.Linear(d, vocab)
        # Reversal column — 36's stack as built in 36.
        self.stack_layers = nn.ModuleList([
            blk(d, SCMLayer(d, max_depth=max_depth, n_counters=2,
                            push_dim=push_dim, ctrl_hidden=ctrl_hidden,
                            lattice_dim=lat_dim))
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
