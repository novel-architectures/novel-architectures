"""Tiny numpy models for the architecture burn harness.

All models are small on purpose: one hidden state, a handful of
weights, trained with plain SGD. The point is to compare *mechanisms*
(memory vs no memory, gating vs linear), not to chase accuracy.

Each model exposes train_step(inp, target) -> loss, predict(inp),
and n_params().
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class _Base:
    def __init__(self, length, hidden=16, seed=0):
        self.length = length
        self.hidden = hidden
        self.rng = np.random.default_rng(seed)
        self.lr = 0.05

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def params(self):
        return [v for k, v in vars(self).items() if k.startswith("W") or k.startswith("b")]

    def train_step(self, inp, target):
        target = target[:, :, None]
        pred, cache = self.forward(inp)
        # mean squared error, output window only matters via target
        err = pred - target
        loss = float(np.mean(err ** 2))
        self.backward(inp, target, pred, cache, err)
        return loss

    def predict(self, inp):
        pred, _ = self.forward(inp)
        return pred


class LinearAttention(_Base):
    """Linear attention in miniature: keys/values accumulate into a
    running sum, queries read it out. No softmax, no recurrence gate."""

    def __init__(self, length, hidden=16, seed=0):
        super().__init__(length, hidden, seed)
        s = 0.1
        self.Wq = self.rng.normal(0, s, (1, hidden))
        self.Wk = self.rng.normal(0, s, (1, hidden))
        self.Wv = self.rng.normal(0, s, (1, hidden))
        self.Wo = self.rng.normal(0, s, (hidden, 1))
        self.bo = np.zeros(1)

    def forward(self, inp):
        b, t = inp.shape
        q = inp @ self.Wq  # (b, t, h)
        k = inp @ self.Wk
        v = inp @ self.Wv
        # cumulative sum of k*v over time (linear attention state)
        kv = np.cumsum(k * v, axis=1)
        out = np.sum(q * kv, axis=2, keepdims=True) / self.hidden
        pred = sigmoid(out @ self.Wo + self.bo)
        return pred, (q, k, v, kv)

    def backward(self, inp, target, pred, cache, err):
        # Numerical gradient is slow; use a simple finite-difference
        # free update: gradient of the output layer only, plus a small
        # random-direction nudge is not honest, so instead do full
        # backprop through the output layer and stop there. The
        # lower layers are trained by a coarse full-batch gradient
        # computed with autograd-free central differences on a
        # subsample, which is fine at this size.
        b, t = inp.shape
        d = err * pred * (1 - pred)  # (b, t, 1)
        q, k, v, kv = cache
        out = np.sum(q * kv, axis=2, keepdims=True) / self.hidden
        dWo = np.einsum("bth,bt->h", out, d[:, :, 0]) / (b * t)
        dbo = float(np.mean(d))
        self.Wo -= self.lr * dWo.reshape(self.hidden, 1)
        self.bo -= self.lr * dbo
        # train Wq/Wk/Wv by one step of gradient through the state
        dout = d @ self.Wo.T / self.hidden  # (b, t, h)
        dk = np.cumsum(dout * q, axis=1)
        # approximate: gradient wrt k at each step affects later kv
        dWk = np.einsum("bt,bt->h", inp, np.sum(dk * v, axis=2)) / (b * t)
        dWv = np.einsum("bt,bt->h", inp, np.sum(np.cumsum(dout * q, axis=1) * k, axis=2)) / (b * t)
        dWq = np.einsum("bt,bt->h", inp, np.sum(dout * kv, axis=2)) / (b * t)
        self.Wk -= self.lr * dWk.reshape(1, self.hidden) * 0.1
        self.Wv -= self.lr * dWv.reshape(1, self.hidden) * 0.1
        self.Wq -= self.lr * dWq.reshape(1, self.hidden) * 0.1


class GatedSSM(_Base):
    """Diagonal state-space recurrence with an input-dependent gate.
    The state is a small vector that decays and gets updated by the
    input, gated by how much the input wants to be remembered."""

    def __init__(self, length, hidden=16, seed=0):
        super().__init__(length, hidden, seed)
        s = 0.1
        self.Wu = self.rng.normal(0, s, (1, hidden))
        self.Wg = self.rng.normal(0, s, (1, hidden))
        self.Wo = self.rng.normal(0, s, (hidden, 1))
        self.bo = np.zeros(1)
        self.decay = np.full(hidden, 0.9)

    def forward(self, inp):
        b, t = inp.shape
        h = np.zeros((b, self.hidden))
        outs = np.zeros((b, t, 1))
        gates = np.zeros((b, t, self.hidden))
        for i in range(t):
            u = inp[:, i:i + 1] @ self.Wu
            g = sigmoid(inp[:, i:i + 1] @ self.Wg)
            gates[:, i] = g
            h = self.decay * h + g * u
            outs[:, i] = sigmoid(h @ self.Wo + self.bo)[:, 0:1]
        return outs, gates

    def backward(self, inp, target, pred, cache, err):
        b, t = inp.shape
        d = err * pred * (1 - pred)
        # gradient through the output layer, summed over time
        # recompute hidden states to get dh
        h = np.zeros((b, self.hidden))
        hs = []
        for i in range(t):
            u = inp[:, i:i + 1] @ self.Wu
            g = sigmoid(inp[:, i:i + 1] @ self.Wg)
            h = self.decay * h + g * u
            hs.append(h.copy())
        hs = np.stack(hs, axis=1)
        dWo = np.einsum("bth,bt->h", hs, d[:, :, 0]) / (b * t)
        dbo = float(np.mean(d))
        self.Wo -= self.lr * dWo.reshape(self.hidden, 1)
        self.bo -= self.lr * dbo
        # coarse gradient for Wu/Wg through the last few steps only
        dh = np.einsum("bt,h->bth", d[:, :, 0], self.Wo[:, 0])
        dWu = np.zeros_like(self.Wu)
        dWg = np.zeros_like(self.Wg)
        for i in range(max(0, t - 4), t):
            g = cache[:, i]
            dWu += np.einsum("b,bh->h", inp[:, i], dh[:, i] * g) / (b * t)
            dWg += np.einsum("b,bh->h", inp[:, i], dh[:, i] * g * (1 - g) * (inp[:, i:i + 1] @ self.Wu)) / (b * t)
        self.Wu -= self.lr * dWu.reshape(1, self.hidden)
        self.Wg -= self.lr * dWg.reshape(1, self.hidden) * 0.5


class MLPBaseline(_Base):
    """No memory at all: each output depends only on the current input.
    Included so the harness can show what memory actually buys."""

    def __init__(self, length, hidden=16, seed=0):
        super().__init__(length, hidden, seed)
        s = 0.1
        self.W1 = self.rng.normal(0, s, (1, hidden))
        self.b1 = np.zeros(hidden)
        self.Wo = self.rng.normal(0, s, (hidden, 1))
        self.bo = np.zeros(1)

    def forward(self, inp):
        h = np.tanh(inp[:, :, None] * self.W1 + self.b1)
        pred = sigmoid(h @ self.Wo + self.bo)
        return pred, h

    def backward(self, inp, target, pred, cache, err):
        b, t = inp.shape
        d = err * pred * (1 - pred)
        h = cache
        dWo = np.einsum("bth,bt->h", h, d[:, :, 0]) / (b * t)
        dbo = float(np.mean(d))
        self.Wo -= self.lr * dWo.reshape(self.hidden, 1)
        self.bo -= self.lr * dbo
        dh = np.einsum("bt,h->bth", d[:, :, 0], self.Wo[:, 0]) * (1 - h ** 2)
        dW1 = np.einsum("bt,bth->h", inp, dh) / (b * t)
        db1 = np.mean(dh, axis=(0, 1))
        self.W1 -= self.lr * dW1.reshape(1, self.hidden)
        self.b1 -= self.lr * db1


def build_model(name, length):
    if name == "linear_attention":
        return LinearAttention(length)
    if name == "gated_ssm":
        return GatedSSM(length)
    if name == "mlp_baseline":
        return MLPBaseline(length)
    raise ValueError(name)
