"""Small deep ensemble of one-step residual dynamics models, written in NumPy.

Members are trained together but independently (own initialisation and bootstrap sample).
"""
from __future__ import annotations

import numpy as np

F = np.float32


class Ensemble:
    def __init__(self, state_dim, members=5, hidden=48, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [state_dim + 1, hidden, hidden, state_dim]
        self.M, self.rng = members, rng
        self.W = [(rng.standard_normal((members, i, o)) / np.sqrt(i)).astype(F)
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((members, 1, o), F) for o in sizes[1:]]

    def _forward(self, x):
        h1 = np.tanh(x @ self.W[0] + self.b[0])
        h2 = np.tanh(h1 @ self.W[1] + self.b[1])
        return h1, h2, h2 @ self.W[2] + self.b[2]

    def fit(self, s, a, s2, steps=4000, batch=256, lr=5e-3):
        x = np.column_stack([s, a]).astype(F)
        y = (s2 - s).astype(F)
        self.xm, self.xs = x.mean(0), x.std(0) + 1e-6
        self.ym, self.ys = y.mean(0), y.std(0) + 1e-6
        x, y = (x - self.xm) / self.xs, (y - self.ym) / self.ys
        boot = self.rng.integers(0, len(x), (self.M, len(x)))
        params = self.W + self.b
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        for it in range(1, steps + 1):
            idx = np.take_along_axis(boot, self.rng.integers(0, len(x), (self.M, batch)), 1)
            xb, yb = x[idx], y[idx]
            h1, h2, out = self._forward(xb)
            d3 = 2 * (out - yb) / batch
            d2 = (d3 @ self.W[2].transpose(0, 2, 1)) * (1 - h2**2)
            d1 = (d2 @ self.W[1].transpose(0, 2, 1)) * (1 - h1**2)
            grads = [xb.transpose(0, 2, 1) @ d1, h1.transpose(0, 2, 1) @ d2,
                     h2.transpose(0, 2, 1) @ d3,
                     d1.sum(1, keepdims=True), d2.sum(1, keepdims=True), d3.sum(1, keepdims=True)]
            rate = lr * 0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-5
            for p, g, u, v in zip(params, grads, m1, m2):
                u *= 0.9
                u += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= rate * (u / (1 - 0.9**it)) / (np.sqrt(v / (1 - 0.999**it)) + 1e-8)
        return self

    def step(self, s, a):
        """s: (M, N, d), a: (M, N) -> next states (M, N, d), one per member."""
        x = np.concatenate([s, a[..., None]], -1).astype(F)
        out = self._forward((x - self.xm) / self.xs)[2]
        return s + out * self.ys + self.ym
