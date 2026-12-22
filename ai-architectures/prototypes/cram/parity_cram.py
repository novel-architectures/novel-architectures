"""CRAM-style energy-descent prototype on parity (candidate 20).

A Hopfield-style pairwise energy over answer cells, learned by
pseudolikelihood and descended by coordinate descent at inference.
Standalone script — CRAM is not a sequence model, so it does not
use the torch_lab harness.

Energy (one-hot states, beta=1; the entropy term is zero for
one-hot states, so E = sum of biases + pairwise costs):
    E(x) = sum_i B_i[x_i] + (1/2) sum_{i!=j} K_ij[x_i, x_j]
with W_ij = (K_ij + K_ji^T)/2 symmetrised, W_ii = 0.

Training: pseudolikelihood. For each cell i, the Boltzmann
conditional given the rest is
    P(x_i = a | x_{-i}) = softmax_a( -(B_i[a] + sum_j W_ij[a, x_j]) )
and the loss is the cross-entropy of the true value under it,
averaged over cells and batch. SGD momentum 0.5, cosine schedule,
L1 soft-threshold after each step (the paper's recipe). No
differentiation through any descent — the solver is never
unrolled in training.

Inference: clamp the N input bits, random-init the free cells
(parity cell, plus hidden cells in the latent version), sweep
cells in random order setting each to its energy-minimising
value, repeat until a full sweep changes nothing (max 50
sweeps). 4 chains, keep the lowest-energy final state.

Latent version (--hidden H): H hidden binary cells with full
pairwise couplings to all cells. Hidden states are never
observed, so training uses hard-EM: infer hidden states by
descent given the full solution, then take a PL step treating
them as observed. This is a SIMPLER approximation than the
paper's App. F adjoint solver — documented deviation.

Theory (see candidate 20): the plain version provably cannot
solve parity — the parity cell's field is a sum of per-neighbour
terms, i.e. a linear threshold function of the inputs, and
parity is not linearly separable. Expect ~50%. The latent
version escapes the proof (threshold circuits can compute XOR).

Usage:
  python3 parity_cram.py --n 16 --hidden 0 --steps 500 --seed 0
  python3 parity_cram.py --n 16 --hidden 16 --steps 500 --seed 0
Writes results/cram-parity-{plain,latent}-n16-h<H>-seed<N>.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"


def make_data(n, n_samples, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n_samples, n), generator=g)
    parity = (x.sum(dim=1) % 2)
    return torch.cat([x, parity.unsqueeze(1)], dim=1)  # (B, n+1)


class CramEnergy(torch.nn.Module):
    def __init__(self, n_visible, n_hidden=0):
        super().__init__()
        self.n_vis = n_visible
        self.n_hid = n_hidden
        self.M = n_visible + n_hidden
        # K[i,j,a,b]: cost of cell i taking value a while cell j takes b
        self.K = torch.nn.Parameter(torch.zeros(self.M, self.M, 2, 2))
        self.B = torch.nn.Parameter(torch.zeros(self.M, 2))

    def W(self):
        # symmetrised couplings, zero diagonal blocks
        W = (self.K + self.K.transpose(0, 1).transpose(2, 3)) / 2
        idx = torch.arange(self.M)
        W[idx, idx] = 0
        return W

    def fields(self, x_onehot):
        """Local field per cell: field[i,a] = B_i[a] + sum_j W_ij[a, x_j]."""
        W = self.W()
        return torch.einsum("ijac,njc->nia", W, x_onehot) + self.B.unsqueeze(0)

    def pl_loss(self, x):
        """Pseudolikelihood loss on fully-observed configurations x (B,M)."""
        x_oh = F.one_hot(x, num_classes=2).float()
        f = self.fields(x_oh)  # (B,M,2)
        return F.cross_entropy(f.reshape(-1, 2), x.reshape(-1))

    def energy(self, x):
        x_oh = F.one_hot(x, num_classes=2).float()
        W = self.W()
        pair = 0.5 * torch.einsum("nia,ijac,njc->n", x_oh, W, x_oh)
        bias = (x_oh * self.B.unsqueeze(0)).sum(dim=(1, 2))
        return pair + bias

    @torch.no_grad()
    def infer(self, inputs, n_chains=4, max_sweeps=50, seed=0):
        """inputs: (B, n) clamped input bits. Returns predicted parity (B,)."""
        B, n = inputs.shape
        g = torch.Generator().manual_seed(seed)
        best_state, best_e = None, None
        for _ in range(n_chains):
            # state: inputs clamped, parity + hidden random
            free = torch.randint(0, 2, (B, self.M - n), generator=g)
            x = torch.cat([inputs, free], dim=1)
            for _ in range(max_sweeps):
                changed = False
                order = torch.randperm(self.M - n, generator=g)
                for k in order:
                    i = n + k
                    x_oh = F.one_hot(x, num_classes=2).float()
                    f = self.fields(x_oh)[:, i]  # (B,2)
                    new_val = f.argmin(dim=1)
                    changed |= bool((new_val != x[:, i]).any())
                    x[:, i] = new_val
                if not changed:
                    break
            e = self.energy(x)
            if best_e is None:
                best_state, best_e = x, e
            else:
                take = e < best_e
                best_state = torch.where(take.unsqueeze(1), x, best_state)
                best_e = torch.where(take, e, best_e)
        return best_state[:, n]  # parity cell is index n


def train(args):
    torch.manual_seed(args.seed)
    n = args.n
    model = CramEnergy(n + 1, args.hidden)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    data = make_data(n, args.train_samples, seed=1000 + args.seed)
    t0 = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, len(data), (args.batch,))
        batch = data[idx]
        if args.hidden > 0:
            # hard-EM E-step: infer hidden states by descent, with all
            # visible cells (inputs + true parity) clamped.
            with torch.no_grad():
                B = len(batch)
                g = torch.Generator().manual_seed(3000 + step)
                h = torch.randint(0, 2, (B, args.hidden), generator=g)
                x = torch.cat([batch, h], dim=1)
                for _ in range(20):
                    changed = False
                    order = torch.randperm(args.hidden, generator=g)
                    for k in order:
                        i = n + 1 + k
                        x_oh = F.one_hot(x, num_classes=2).float()
                        f = model.fields(x_oh)[:, i]
                        nv = f.argmin(dim=1)
                        changed |= bool((nv != x[:, i]).any())
                        x[:, i] = nv
                    if not changed:
                        break
                batch = x
        loss = model.pl_loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        # L1 soft-threshold (paper's recipe)
        with torch.no_grad():
            for p in (model.K, model.B):
                p.copy_(torch.sign(p) * torch.clamp(p.abs() - args.l1, min=0))
    train_seconds = round(time.time() - t0, 1)

    # evaluation on held-out bitstrings
    test = make_data(n, args.test_samples, seed=90000 + args.seed)
    with torch.no_grad():
        pred = model.infer(test[:, :n], n_chains=4, seed=7000 + args.seed)
    acc = float((pred == test[:, n]).float().mean())
    n_params = sum(p.numel() for p in model.parameters())
    n_nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    result = {
        "model": "cram-latent" if args.hidden > 0 else "cram-plain",
        "task": "parity",
        "n": n,
        "hidden": args.hidden,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "lr": args.lr,
        "l1": args.l1,
        "params": n_params,
        "nonzero_params": n_nonzero,
        "train_seconds": train_seconds,
        "heldout_accuracy": acc,
        "test_samples": args.test_samples,
        "chance": 0.5,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    kind = "latent" if args.hidden > 0 else "plain"
    path = RESULTS / f"cram-parity-{kind}-n{n}-h{args.hidden}-seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--train_samples", type=int, default=20000)
    ap.add_argument("--test_samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--l1", type=float, default=1e-4)
    train(ap.parse_args())
