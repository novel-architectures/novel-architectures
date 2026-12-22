"""Differentiable Binary Counter layer (candidate 40).

The model keeps a k-bit binary register (k = 6 covers lengths to 64).
At each step it adds the current token's bit (1 if the token is a 1,
0 otherwise) to the register through a differentiable ripple-carry
adder: bit 0 flips if the input is 1, and the carry propagates up
the bits -- bit i flips only if all lower bits were 1. The adder is
a fixed, differentiable circuit (soft XOR / soft AND), not a learned
black box; what the model learns is only how to drive it -- which
tokens feed the adder (the input gate) and how the final parity
readout uses the register. Parity is the register's least-significant
bit at the final position.

Timing (the 38 head-delay lesson): the layer emits its read of the
register BEFORE adding the current token, so the output at step t
reflects tokens 0..t-1. The parity label sits at position `length`
and counts only the tokens before it, so the read at that position
is exactly the parity. A post-update read would wrongly include the
token at the label position.

Adder step (soft, exact on binary inputs):
  a     = gate * bit            (soft bit to add, in [0,1])
  b_0'  = b_0 XOR a             = b_0 + a - 2*b_0*a
  c_0   = b_0 AND a             = b_0 * a
  b_i'  = b_i XOR c_{i-1};  c_i = b_i * c_{i-1}   for i >= 1

The input bit comes from the raw tokens when they are passed in
(the parity model passes them: the bit is the token, exactly as the
spec says). When tokens are not passed (the layer used as a mixer
inside a SequenceModel trunk), the bit is read by a learned probe
on the hidden state instead.

The gate is a learned scalar per token, sigmoid on the hidden state,
initialised open (bias +2) so the counter is driven from the start;
if it is left open the adder counts every 1-token exactly. Variant 2
(learned carry, per-bit carry gate in [0,1]) is a later step, only
if variant 1 shows the register is used but the carry needs tuning.

Ablations (eval-time, same weights -- the honest test of whether
the trained model actually uses the machinery):
  ablate_carry: carry propagation disabled -- every bit flips
      independently on the same input a (no carry from lower bits).
      If parity still solves, the carry chain was not doing the
      counting.
  ablate_register: register frozen at zero. If parity stays solved,
      the answer came from elsewhere, not the counter.

Readout ablation (spec): in the parity model the head's ONLY input
is b_0 -- there is no trunk path to the head by construction (the
embedding has no recurrence and no access to the register), so the
bottleneck is architectural rather than an ablation. The register
ablation above is the test that the answer flows through the
register at all.

Diagnostics (read after a forward pass):
  last_b0 -- (B,T) b_0 trajectory, differentiable.
  last_bits -- (B,T,k) full register trajectory.
  last_flip_rates -- mean |b_i(t) - b_i(t-1)| per bit over a len-32
      eval: if bits 1+ never flip, the model is using a single-bit
      toggle, not a binary counter (downgrade the mechanism claim).
  last_carry_survival -- mean carry reaching bit 5 (carry into the
      top bit): near zero means the soft carry washes out up the
      chain.
  last_gate_on_ones / last_gate_on_zeros -- mean gate value on
      1-tokens vs 0-tokens: whether the gate learned to select.
  last_bit_probe_acc -- (probe path only) fraction of steps where
      the bit probe rounds to the true token bit.
"""
import math

import torch
import torch.nn as nn


class BinCountLayer(nn.Module):
    def __init__(self, d, k=6, tau=1.0):
        super().__init__()
        self.d = d
        self.k = k
        self.tau = tau
        self.ablate_carry = False
        self.ablate_register = False
        # Input gate: which tokens feed the adder. Initialised open
        # (bias +2 -> sigmoid ~0.88) so the counter is driven from
        # the start; training sharpens it if counting helps.
        self.gate_proj = nn.Linear(d, 1)
        with torch.no_grad():
            self.gate_proj.bias.fill_(2.0)
        self.frozen_gate = False  # diagnostic only: gate fixed at 1.0
        # Bit probe (mixer path only): read the token's bit from the
        # hidden state when raw tokens are not passed in.
        self.bit_proj = nn.Linear(d, 1)
        # Read: register bits -> d-dim output for the trunk.
        self.read_proj = nn.Linear(k, d, bias=False)
        self.last_b0 = None
        self.last_bits = None
        self.last_flip_rates = [0.0] * k
        self.last_carry_survival = 0.0
        self.last_gate_on_ones = 0.0
        self.last_gate_on_zeros = 0.0
        self.last_bit_probe_acc = None

    def set_tau(self, tau):
        self.tau = tau

    def set_ablate(self, carry=False, register=False):
        self.ablate_carry = carry
        self.ablate_register = register

    def set_frozen_gate(self, frozen=True):
        self.frozen_gate = frozen

    def forward(self, x, tokens=None):
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        bits = torch.zeros(B, self.k, device=device, dtype=dtype)
        outs = []
        b0_steps = []
        bits_steps = []
        carry_top = []
        gate_ones, gate_zeros = [], []
        for t in range(T):
            xt = x[:, t]
            # Read BEFORE the update: output at step t counts tokens
            # 0..t-1 (see module docstring -- the parity label at
            # position `length` counts only the tokens before it).
            outs.append(self.read_proj(bits))
            b0_steps.append(bits[:, 0])
            bits_steps.append(bits.clone())
            if self.ablate_register:
                # Frozen at zero: the read above is already zeros,
                # and no update happens.
                continue
            gate_logit = self.gate_proj(xt).squeeze(-1)
            if self.frozen_gate:
                gate = torch.ones_like(gate_logit)
            else:
                gate = torch.sigmoid(gate_logit / self.tau)
            if tokens is not None:
                bit = (tokens[:, t] == 1).float()
            else:
                # Mixer path (no raw tokens): read the bit from the
                # hidden state. Accuracy of this probe is not
                # measurable without tokens; it is only used for the
                # general (non-parity) model path.
                bit = torch.sigmoid(self.bit_proj(xt).squeeze(-1) / self.tau)
            a = gate * bit
            with torch.no_grad():
                ones = bit > 0.5
                if bool(ones.any()):
                    gate_ones.append(float(gate[ones].mean()))
                if bool((~ones).any()):
                    gate_zeros.append(float(gate[~ones].mean()))
            if self.ablate_carry:
                # No carry: every bit flips independently on a.
                bits = bits + a.unsqueeze(-1) - 2 * bits * a.unsqueeze(-1)
            else:
                new_bits = []
                carry = a
                carries = []
                for i in range(self.k):
                    bi = bits[:, i]
                    new_bits.append(bi + carry - 2 * bi * carry)
                    carries.append(carry)  # carry INTO bit i
                    carry = bi * carry
                bits = torch.stack(new_bits, dim=1)
                # Carry survival: mean carry reaching the top bit
                # (into bit k-1). ~0 on len-32 evals is expected:
                # reaching bit 5 needs a count of 31 mod 32.
                carry_top.append(float(carries[self.k - 1].detach().mean()))
        n = float(T)
        self.last_b0 = torch.stack(b0_steps, dim=1)  # (B,T)
        self.last_bits = torch.stack(bits_steps, dim=1)  # (B,T,k)
        with torch.no_grad():
            steps = self.last_bits
            flips = (steps[:, 1:] - steps[:, :-1]).abs().mean(dim=(0, 1))
            self.last_flip_rates = [float(v) for v in flips.tolist()]
            self.last_carry_survival = (sum(carry_top) / len(carry_top)
                                        if carry_top else 0.0)
            self.last_gate_on_ones = (sum(gate_ones) / len(gate_ones)
                                      if gate_ones else 0.0)
            self.last_gate_on_zeros = (sum(gate_zeros) / len(gate_zeros)
                                       if gate_zeros else 0.0)
            self.last_bit_probe_acc = None  # unmeasurable without tokens
        return torch.stack(outs, dim=1)


class BinCountParityModel(nn.Module):
    """The counter is the whole model for parity (spec).

    Embedding -> BinCountLayer -> head reading ONLY b_0. No trunk
    shortcut to the head exists: the head's single input is the
    register's least-significant bit at each position, and the
    embedding has no recurrence. The parity label at position
    `length` reads b_0 after tokens 0..length-1 (pre-update read).
    """

    def __init__(self, d=64, k=6, tau=1.0):
        super().__init__()
        self.d = d
        self.k = k
        self.emb = nn.Embedding(2, d)
        self.layer = BinCountLayer(d, k=k, tau=tau)
        self.head = nn.Linear(1, 2)
        # Zero-init the head: a 1-dim readout starts with a large
        # random bias (nn.Linear default is U(-1, 1) for fan_in=1),
        # which dominates the tiny b_0 signal and takes ~1000 steps
        # at lr 2e-3 to unlearn -- the head then never converges
        # inside a 200-step smoke test. Zero init starts at chance
        # (loss ln 2) with a clean gradient from step 0.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, x):
        h = self.emb(x)
        self.layer(h, tokens=x)
        return self.head(self.layer.last_b0.unsqueeze(-1))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
