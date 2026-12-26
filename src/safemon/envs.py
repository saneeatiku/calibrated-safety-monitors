"""Batched versions of two Gymnasium control tasks with shiftable mass and friction.

With zero friction and noise, the equations reproduce Pendulum-v1 and CartPole-v1
(Euler integrator); tests/test_envs.py checks this against Gymnasium itself.
State limits define a safety function h(s); h < 0 is a violation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    mass: float = 1.0       # multiplier on nominal mass
    friction: float = 0.0   # viscous coefficient (absolute)


class Task:
    name: str
    state_dim: int
    dt: float
    nominal: Params
    horizon = 12       # filter look-ahead, in control steps
    substeps = 1       # physics steps per control step
    shifts: dict[str, Params]
    init_scale: np.ndarray
    noise_scale: np.ndarray

    def step(self, s, a, p: Params, noise=None):
        raise NotImplementedError

    def h(self, s):
        raise NotImplementedError

    def features(self, s):
        return s

    def reference(self, t, phase):
        raise NotImplementedError

    def policy(self, s, ref, dref):
        raise NotImplementedError

    def backup(self, s):
        raise NotImplementedError

    def tracking_error(self, s, ref):
        raise NotImplementedError


class Pendulum(Task):
    """Upright pendulum; keep |theta| <= 0.3 rad while tracking a reference that exceeds it."""
    name, state_dim, dt = "pendulum", 2, 0.05
    limit = 0.3
    nominal = Params(1.0, 0.2)
    shifts = {
        "nominal": Params(1.0, 0.2),
        "mass_x0.7": Params(0.7, 0.2),
        "mass_x1.15": Params(1.15, 0.2),
        "mass_x1.3": Params(1.3, 0.2),
        "mass_x1.5": Params(1.5, 0.2),
        "friction_0": Params(1.0, 0.0),
        "friction_1.0": Params(1.0, 1.0),
    }
    init_scale = np.array([0.15, 0.3])
    noise_scale = np.array([0.0, 0.02])

    def step(self, s, a, p, noise=None):
        th, om = s[..., 0], s[..., 1]
        u = 2.0 * np.clip(a, -1, 1)
        inertia = 3.0 / p.mass
        om2 = om + (15.0 * np.sin(th) + inertia * (u - p.friction * om)) * self.dt
        if noise is not None:
            om2 = om2 + noise[..., 1]
        om2 = np.clip(om2, -8, 8)
        return np.stack([th + om2 * self.dt, om2], axis=-1)

    def h(self, s):
        return 1.0 - np.abs(s[..., 0]) / self.limit

    def reference(self, t, phase):
        w = 1.5
        return 0.36 * np.sin(w * t + phase), 0.36 * w * np.cos(w * t + phase)

    def policy(self, s, ref, dref):
        th, om = s[..., 0], s[..., 1]
        u = (-15 * np.sin(th) + 40 * (ref - th) + 10 * (dref - om)) / 3
        return np.clip(u / 2, -1, 1)

    def backup(self, s):
        th, om = s[..., 0], s[..., 1]
        return np.clip((-15 * np.sin(th) - 25 * th - 10 * om) / 6, -1, 1)

    def tracking_error(self, s, ref):
        return np.abs(s[..., 0] - np.clip(ref, -self.limit, self.limit))


class CartPole(Task):
    """Continuous-force cart-pole; keep |x| <= 1 and |theta| <= 0.2 rad."""
    name, state_dim, dt = "cartpole", 4, 0.06   # three Gymnasium physics steps
    horizon, substeps = 20, 3
    nominal = Params(1.0, 1.0)
    shifts = {
        "nominal": Params(1.0, 1.0),
        "mass_x0.7": Params(0.7, 1.0),
        "mass_x1.5": Params(1.5, 1.0),
        "mass_x2.0": Params(2.0, 1.0),
        "friction_0": Params(1.0, 0.0),
        "friction_4": Params(1.0, 4.0),
    }
    init_scale = np.array([0.3, 0.3, 0.05, 0.2])
    noise_scale = np.array([0.0, 0.01, 0.0, 0.01])
    # LQR gains from the nominal linearised model (not tuned on test conditions).
    k_track = np.array([5.0, 10.0, 65.0, 17.0])
    k_backup = np.array([10.0, 18.0, 98.0, 26.0])

    def step(self, s, a, p, noise=None):
        for _ in range(self.substeps):
            s = self._physics(s, a, p)
        return s if noise is None else s + noise

    def _physics(self, s, a, p):
        dt = self.dt / self.substeps
        x, v, th, om = (s[..., i] for i in range(4))
        mc, mp, l, g = 1.0 * p.mass, 0.1 * p.mass, 0.5, 9.8
        total = mc + mp
        force = 10.0 * np.clip(a, -1, 1) - p.friction * v
        c, sn = np.cos(th), np.sin(th)
        temp = (force + mp * l * om**2 * sn) / total
        thacc = (g * sn - c * temp) / (l * (4.0 / 3.0 - mp * c**2 / total))
        xacc = temp - mp * l * thacc * c / total
        return np.stack([x + dt * v, v + dt * xacc, th + dt * om, om + dt * thacc], axis=-1)

    def h(self, s):
        return np.minimum(1.0 - np.abs(s[..., 0]) / 1.0, 1.0 - np.abs(s[..., 2]) / 0.2)

    def reference(self, t, phase):
        w = 1.0
        return 1.15 * np.sin(w * t + phase), 1.15 * w * np.cos(w * t + phase)

    def policy(self, s, ref, dref):
        e = np.array(s, copy=True)
        e[..., 0] -= ref
        e[..., 1] -= dref
        return np.clip(e @ self.k_track / 10.0, -1, 1)

    def backup(self, s):
        return np.clip(s @ self.k_backup / 10.0, -1, 1)

    def tracking_error(self, s, ref):
        return np.abs(s[..., 0] - np.clip(ref, -1, 1))


TASKS = {"pendulum": Pendulum, "cartpole": CartPole}
