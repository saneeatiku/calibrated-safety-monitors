"""Rollouts, non-conformity scores, conformal quantiles, safety filter and alarm."""
from __future__ import annotations

import numpy as np

LAMBDAS = (0.25, 0.5, 0.75, 1.0)


def floor(horizon):
    """Small floor on the ensemble spread so standardised scores stay finite."""
    return (0.002 * np.sqrt(np.arange(1, horizon + 1))).astype(np.float32)


def predict(task, model, s0, a0):
    """Plan = a0, then the backup policy. Returns mean and std of h over members, (N, H)."""
    s = np.repeat(s0[None].astype(np.float32), model.M, 0)
    a = np.repeat(a0[None].astype(np.float32), model.M, 0)
    hs = []
    for _ in range(task.horizon):
        s = np.clip(model.step(s, a), -10, 10)
        hs.append(task.h(s))
        a = task.backup(s)
    hs = np.stack(hs, -1)
    return hs.mean(0), hs.std(0)


def true_plan(task, params, s0, a0, noise=None):
    """The same plan executed on the true system. noise: (H, N, d) or None."""
    s, a, hs = s0, a0, []
    for k in range(task.horizon):
        s = task.step(s, a, params, None if noise is None else noise[k])
        hs.append(task.h(s))
        a = task.backup(s)
    return np.stack(hs, -1)


def score(mean, std, truth):
    """Trajectory score: worst standardised over-estimate of safety across the horizon."""
    return np.max((mean - truth) / (std + floor(mean.shape[-1])), -1)


def conformal_quantile(scores, alpha):
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    scores = np.sort(np.asarray(scores))
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.inf if k > len(scores) else float(scores[k - 1])


def observed_score(task, model, s_start, actions, states):
    """Label-free score from executed data: predict the last horizon steps and compare.

    actions: (H, N); states: (H, N, d), the states that followed those actions.
    """
    s = np.repeat(s_start[None].astype(np.float32), model.M, 0)
    hs = []
    for k in range(task.horizon):
        s = np.clip(model.step(s, np.repeat(actions[k][None], model.M, 0)), -10, 10)
        hs.append(task.h(s))
    hs = np.stack(hs, -1)
    truth = np.moveaxis(task.h(states), 0, -1)
    return score(hs.mean(0), hs.std(0), truth)


class CusumAlarm:
    """CUSUM on coverage misses, testing miss rate p0 against p1."""

    def __init__(self, n, threshold=np.inf, p0=0.1, p1=0.5):
        self.up = np.log(p1 / p0)
        self.down = np.log((1 - p1) / (1 - p0))
        self.W = np.zeros(n)
        self.peak = np.zeros(n)
        self.time = np.full(n, -1)
        self.threshold = threshold

    def update(self, miss, t):
        self.W = np.maximum(0.0, self.W + np.where(miss, self.up, self.down))
        self.peak = np.maximum(self.peak, self.W)
        self.time[(self.time < 0) & (self.W > self.threshold)] = t


class Monitor:
    """A margin rule: turns (mean, std) into a lower bound on h over the horizon."""

    def __init__(self, kind, value=0.0, res_var=None):
        self.kind, self.value, self.res_var = kind, value, res_var

    def lower(self, mean, std, q=None):
        if self.kind == "fixed":
            return mean - self.value
        if self.kind == "ensemble":
            return mean - self.value * std
        if self.kind == "gauss":
            return mean - self.value * np.sqrt(std**2 + self.res_var)
        q = self.value if q is None else q[:, None]
        return mean - q * (std + floor(mean.shape[-1]))


def safety_filter(task, model, mon, s, a_nom, q=None, oracle_params=None):
    """Return the candidate closest to the nominal action whose lower bound stays >= 0.

    Falls back to the candidate with the largest worst-case bound (flagged infeasible).
    """
    def bounds(idx, a):
        if oracle_params is not None:
            return true_plan(task, oracle_params, s[idx], a).min(-1) - mon.value
        mean, std = predict(task, model, s[idx], a)
        return mon.lower(mean, std, None if q is None else q[idx]).min(-1)

    n = len(s)
    a_out = a_nom.copy()
    infeasible = np.zeros(n, bool)
    idx = np.flatnonzero(bounds(np.arange(n), a_nom) < 0)
    if len(idx):
        ab = task.backup(s[idx])
        cands = [(1 - l) * a_nom[idx] + l * ab for l in LAMBDAS]
        cands += [np.full(len(idx), -1.0), np.full(len(idx), 1.0)]
        cands = np.stack(cands)
        C = len(cands)
        val = bounds(np.tile(idx, C), cands.reshape(-1)).reshape(C, len(idx))
        ok = val >= 0
        pick = np.where(ok.any(0), ok.argmax(0), val.argmax(0))
        a_out[idx] = cands[pick, np.arange(len(idx))]
        infeasible[idx] = ~ok.any(0)
    return a_out, infeasible
