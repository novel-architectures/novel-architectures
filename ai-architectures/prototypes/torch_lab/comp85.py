"""Candidate 85 — 81 + TTT Hybrid (Matrix 27).

Comp68Model (the 81 model) + ONE TTT fast-weight layer in the
recall column: trm_ttt's exact layer — Block(d,
TTTFastWeightLayer(d, chunk=16)) — the same construction
models.build_model("trm_ttt") uses (chunk=16, hops=1 on the
TwoHop reads it sits behind).

Design decisions (spec leaves these open; recorded here so the
result is interpretable):
* Placement: the TTT block sits AFTER the two TwoHop read blocks
  in the recall column, so 81's recall column is a verbatim prefix
  of 85's and the fast-weight layer adapts the recalled
  representation before the head — the role TTT plays before the
  head in ttt_fastweight / trm_ttt's LM half. The alternative
  (TTT first, then the reads) would have the reads operate on
  per-chunk-adapted representations; this placement keeps the
  exact-recall path intact and adds adaptation on top.
* Construction order: super().__init__() runs first, so under the
  same seed the 81 weights are identical draws to Comp68Model's
  and the TTT params draw after. The comparison to 81 is clean.
* The stack column, the parity column, the heads and the shared
  embedding are 81 verbatim. The LM head reads
  ln_recall(h_r) + ln_stack(h_s), the same sum the 81 WT2 probe
  used (see charlm_logits).
* TTT ablation: set_ttt_ablate(True) bypasses the TTT block, so
  the recall column reduces to exactly 81's. The joint trainer's
  read-ablation section uses this alongside the TwoHop read
  ablation, so dissociation_read tests the whole recall column
  including the TTT layer. recall_mixers() is unchanged (the two
  TwoHop mixers), so the 81 trainer's diagnostics divide by 2
  verbatim.

Param ceiling: <= 1.1M (recorded before running; see the joint /
charlm result JSONs' "params" fields).
"""
import torch.nn as nn

from comp68 import Comp68Model
from lattice import LatticeBlock
from models import Block, TTTFastWeightLayer


class Comp85Model(Comp68Model):
    def __init__(self, d=64, k=6, vocab=64, key_dim=16,
                 val_dim=16, top_k=8, max_depth=32, push_dim=16,
                 scale_mechanisms=False, lattice=False,
                 causal_ttt=False):
        # causal_ttt (Matrix 31, Nov 21 2026 — the 101 leak fix):
        # TTT reads the fast weight before the within-chunk update.
        # Default False = the old (leaky) behavior exactly.
        # Candidate 99 (Matrix 31): scale the mechanism capacities
        # with d — dk = dv = max(32, d//4), controller hidden
        # max(32, d//4), push_dim = max(16, d//8). Flag off = 85
        # exactly (dk=dv=32, ctrl_hidden=32, push_dim as passed).
        # At d=128 the rule gives the 85 values, so the d=128 run
        # is a pure build check.
        if scale_mechanisms:
            dk = dv = max(32, d // 4)
            ctrl_hidden = max(32, d // 4)
            push_dim = max(16, d // 8)
        else:
            dk = dv = 32
            ctrl_hidden = 32
        super().__init__(d=d, k=k, vocab=vocab, key_dim=key_dim,
                         val_dim=val_dim, top_k=top_k,
                         max_depth=max_depth, push_dim=push_dim,
                         ctrl_hidden=ctrl_hidden, lattice=lattice)
        self.scale_mechanisms = bool(scale_mechanisms)
        self.ttt_dk, self.ttt_dv = dk, dv
        self.ctrl_hidden = ctrl_hidden
        # trm_ttt's exact TTT layer: Block(d, TTTFastWeightLayer(d,
        # chunk=16)). Drawn after the 81 weights (see docstring).
        # Candidate 101: lattice=True builds it as a LatticeBlock
        # (its own lattice conditions the TTT query + the block
        # MLP); the TTT layer gets lattice_dim=64 so the query tap
        # exists. Flag off = the plain Block, 85 exactly.
        ttt = TTTFastWeightLayer(d, dk=dk, dv=dv, chunk=16,
                                 lattice_dim=64 if lattice else 0,
                                 causal_ttt=causal_ttt)
        self.ttt_block = LatticeBlock(d, ttt) if lattice else Block(d, ttt)
        self._ttt_ablate = False
        if lattice:
            # Two-phase construction: all base params are drawn by
            # now (same order as 85), so initialising the lattices
            # last leaves the base weights identical to 85's at
            # the same seed — the lattice is the only difference.
            for b in self.lattice_blocks():
                b.init_lattice()

    def lattice_blocks(self):
        """All LatticeBlocks in the model, construction order."""
        blocks = (list(self.recall_layers) + [self.ttt_block]
                  + list(self.stack_layers))
        return [b for b in blocks if isinstance(b, LatticeBlock)]

    def lattice_gate_means(self):
        """Mean lattice gate per block (last forward pass)."""
        return [float(b.lattice.last_gate_mean) if b.lattice is not None
                else 0.0 for b in self.lattice_blocks()]

    def set_lattice_ablate(self, mode=None):
        """Eval-time lattice ablation: None (off), "all", or one
        tap ("ttt"/"mlp"/"ctrl"). Same weights, lattice zeroed."""
        for b in self.lattice_blocks():
            b.set_lattice_ablate(mode)

    def set_ttt_ablate(self, on=True):
        """Bypass the TTT block (recall column == 81's verbatim)."""
        self._ttt_ablate = bool(on)

    def recall_column(self, h):
        """81's recall column (2x TwoHop) + the TTT block on top."""
        for blk in self.recall_layers:
            h = blk(h)
        if not self._ttt_ablate:
            h = self.ttt_block(h)
        return h

    def forward(self, x, task):
        if task == "mqar":
            h = self.emb(x)
            return self.mqar_head(self.ln_recall(self.recall_column(h)))
        return super().forward(x, task)

    def charlm_logits(self, x):
        """81 WT2-probe LM path, with the TTT layer in the recall
        column: logits = mqar_head(ln_recall(h_r) + ln_stack(h_s))."""
        h = self.emb(x)
        hr = self.recall_column(h)
        hs = h
        for blk in self.stack_layers:
            hs = blk(hs)
        return self.mqar_head(self.ln_recall(hr) + self.ln_stack(hs))
