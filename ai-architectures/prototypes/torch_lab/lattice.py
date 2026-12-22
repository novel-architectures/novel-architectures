"""Candidate 101 — Lattice Streams (Matrix 31).

Persistent per-layer horizontal latent state, transferred into 85
from Latent Lattice Language Models (Duggal et al.,
arXiv:2611.21608). Each block carries a small latent z (dim 64,
zero-init per sequence) that runs recurrently along time and
conditions the block in three places:

  (1) the TTT layer's query projection input (TTT block only);
  (2) the block MLP's input (every block);
  (3) the stack controller's input (stack blocks only).

The lattice never replaces anything; it is a side channel that
conditions the existing mechanisms. The TTT fast weight resets /
blends every 16-token chunk, while the lattice persists across the
whole sequence with a learned gate, so the two states have
different timescales by construction.

Design decisions (spec leaves these open; recorded here so the
result is interpretable):
* ONE lattice per block — all five blocks (2 recall, 1 TTT,
  2 stack), per the spec's "each block of the hybrid gets one
  lattice state". The spec's "~30k new params" estimate is loose:
  at d=128 the five lattices + tap projections add ~170k params
  (~17% of the 1.025M model); the honest count is in the result
  JSON, and the lattice-zero ablation is the discriminator — if
  the win disappears when the lattice is zeroed at eval, the win
  is the lattice's, not the capacity's.
* VECTOR gate (per-dim, GRU-style): g = sigmoid(W_g [h; z]),
  z <- (1-g)*z + g*tanh(W_z [h; z]). A scalar gate would be
  cheaper but less expressive; the spec's formula is ambiguous
  and the vector gate is the standard gated-recurrence read.
* Taps are ADDITIVE projections, which are exactly equivalent
  to the spec's concatenations (concat-then-linear = sum of two
  linears): TTT q += q_proj_lat(z) (in models.TTTFastWeightLayer),
  controller first-layer output += controller_lat(z_t) pre-Tanh
  (in scm.SCMLayer), MLP input += W_m z (here). When the lattice
  is off (plain Block, no LatticeStream built), none of this code
  runs and the model is 85 exactly.
* Construction order: LatticeBlock draws its base params (mixer,
  ln1, ln2, mlp) in exactly Block's order, then the lattice
  params — so with the same seed, 101's base weights are 85's
  base weights and only the lattice params are extra draws.
* Ablations (eval-time, same weights): set_lattice_ablate("all")
  zeroes every tap; ("ttt"/"mlp"/"ctrl") zeroes one tap type.
  Zeroing a tap is passing z=0 to it, which is what the model
  would do if the lattice carried nothing.
"""
import torch
import torch.nn as nn

from models import Block, TTTFastWeightLayer
from scm import SCMLayer

LATTICE_DIM = 64


class LatticeStream(nn.Module):
    """One block's persistent horizontal latent state."""

    def __init__(self, d, dim=LATTICE_DIM):
        super().__init__()
        self.d = d
        self.dim = dim
        self.w_g = nn.Linear(d + dim, dim)
        self.w_z = nn.Linear(d + dim, dim)
        self.w_m = nn.Linear(dim, d, bias=False)
        self.last_gate_mean = 0.0

    def forward(self, h):
        """h (B,T,d) -> z (B,T,dim); z zero-init per sequence."""
        B, T, _ = h.shape
        z = torch.zeros(B, self.dim, device=h.device, dtype=h.dtype)
        outs = []
        gate_sum = 0.0
        for t in range(T):
            hz = torch.cat([h[:, t], z], dim=-1)
            g = torch.sigmoid(self.w_g(hz))
            z = (1 - g) * z + g * torch.tanh(self.w_z(hz))
            outs.append(z)
            with torch.no_grad():
                gate_sum += float(g.mean())
        self.last_gate_mean = gate_sum / max(T, 1)
        return torch.stack(outs, dim=1)


class LatticeBlock(nn.Module):
    """Block + a per-block LatticeStream (candidate 101).

    Same residual structure as Block; the lattice z is computed
    from the block input and conditions the mixer (TTT query /
    stack controller, where applicable) and the MLP input.

    Two-phase construction: __init__ draws ONLY the base params
    (mixer, ln1, ln2, mlp) in exactly Block's order, so with the
    same seed a lattice model's base weights are 85's base
    weights; init_lattice() (called by the model once ALL base
    construction is done) draws the lattice params — the lattice
    stream, plus the mixer's tap projection if it has one. Until
    init_lattice() is called the block behaves as a plain Block.
    """

    def __init__(self, d, mixer, lattice_dim=LATTICE_DIM):
        super().__init__()
        self.d = d
        self.mixer = mixer
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        self.lattice_dim = lattice_dim
        self.lattice = None
        self._ablate_all = False
        self._ablate_taps = set()

    def init_lattice(self):
        """Draw the lattice params (after all base construction)."""
        if self.lattice is None:
            self.lattice = LatticeStream(self.d, self.lattice_dim)
        init = getattr(self.mixer, "init_lattice", None)
        if callable(init):
            init()

    def set_lattice_ablate(self, mode=None):
        """mode: None (off), "all", or one tap ("ttt"/"mlp"/"ctrl")."""
        self._ablate_all = (mode == "all")
        self._ablate_taps = {mode} if mode in ("ttt", "mlp", "ctrl") else set()

    def _tap(self, z, tap):
        if self._ablate_all or tap in self._ablate_taps:
            return torch.zeros_like(z)
        return z

    def forward(self, x):
        if self.lattice is None:
            # Not initialised: plain Block behaviour exactly.
            x = x + self.mixer(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x
        z = self.lattice(x)
        mx = self.mixer
        if isinstance(mx, TTTFastWeightLayer):
            x = x + mx(self.ln1(x), lattice_z=self._tap(z, "ttt"))
        elif isinstance(mx, SCMLayer):
            x = x + mx(self.ln1(x), lattice_z=self._tap(z, "ctrl"))
        else:
            x = x + mx(self.ln1(x))
        x = x + self.mlp(self.ln2(x) + self.lattice.w_m(self._tap(z, "mlp")))
        return x
