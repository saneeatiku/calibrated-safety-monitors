"""Training, calibration and closed-loop evaluation for one (task, seed)."""
from __future__ import annotations

import zlib

import numpy as np

from .core import (CusumAlarm, Monitor, conformal_quantile, observed_score,
                   predict, safety_filter, score, true_plan)
from .envs import TASKS
from .model import Ensemble

ALPHA, T, EPISODES, GAMMA = 0.1, 150, 100, 0.1


def stream(*key):
    """Independent, reproducible random stream for a named purpose."""
    return np.random.default_rng(zlib.crc32("/".join(map(str, key)).encode()))


def behaviour(task, params, n, steps, rng):
    """Design distribution: noisy blends of the nominal and backup policies."""
    s = rng.uniform(-1, 1, (n, task.state_dim)) * task.init_scale
    phase, lam = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 1, n)
    S, A, S2 = [], [], []
    for t in range(steps):
        r, dr = task.reference(t * task.dt, phase)
        a = (1 - lam) * task.policy(s, r, dr) + lam * task.backup(s)
        a = np.clip(a + 0.2 * rng.standard_normal(n), -1, 1)
        s2 = task.step(s, a, params, rng.standard_normal(s.shape) * task.noise_scale)
        S.append(s), A.append(a), S2.append(s2)
        s = s2
    return np.stack(S), np.stack(A), np.stack(S2)


def design_sample(task, params, n, rng):
    """One (state, action) per independent episode, drawn from the safe part of the design data."""
    S, A, _ = behaviour(task, params, n, 80, rng)
    weight = rng.random(A.shape) * (task.h(S) >= 0)
    t = weight.argmax(0)
    return S[t, np.arange(n)], A[t, np.arange(n)]


def plan_noise(task, n, rng):
    return rng.standard_normal((task.horizon, n, task.state_dim)) * task.noise_scale


def train(task, seed):
    S, A, S2 = behaviour(task, task.nominal, 250, 80, stream(task.name, seed, "train"))
    S, A, S2 = (x.reshape((-1,) + x.shape[2:]) for x in (S, A, S2))
    keep = task.h(S) > -0.5
    model = Ensemble(task.state_dim, seed=seed).fit(S[keep], A[keep], S2[keep])
    return model, int(keep.sum())


def episode_inputs(task, seed, n, tag):
    rng = stream(task.name, seed, tag)
    s0 = rng.uniform(-1, 1, (n, task.state_dim)) * task.init_scale
    phase = rng.uniform(0, 2 * np.pi, n)
    noise = rng.standard_normal((T, n, task.state_dim)) * task.noise_scale
    return s0, phase, noise


def rollout(task, model, mon, inputs, params, *, method="", params_after=None, shift_at=50,
            q_obs=None, alarm_threshold=np.inf, rng=None, cover_every=10, keep=False):
    """Closed-loop episodes. Returns per-episode statistics."""
    s, phase, noise = inputs
    s = s.copy()
    n, H = len(s), task.horizon
    q = np.full(n, mon.value) if method == "adaptive" else None
    alarm = CusumAlarm(n, alarm_threshold)
    violated = np.zeros(n, bool)
    first_violation = np.full(n, -1)
    interv = np.zeros(n)
    infeas = np.zeros(n)
    err = np.zeros(n)
    min_h = np.full(n, np.inf)
    viol_steps = np.zeros(n)
    cov = np.zeros((4, n))  # covered, total, covered|intervened, total|intervened
    hist_s, hist_a, obs = [s], [], []
    decisions = []
    for t in range(T):
        p = params if params_after is None or t < shift_at else params_after
        ref, dref = task.reference(t * task.dt, phase)
        a_nom = task.policy(s, ref, dref)
        if method == "none":
            a, bad = a_nom, np.zeros(n, bool)
        elif method == "oracle":
            a, bad = safety_filter(task, model, mon, s, a_nom, oracle_params=p)
        else:
            a, bad = safety_filter(task, model, mon, s, a_nom, q=q)
        if method == "gated":
            a = np.where(alarm.time >= 0, task.backup(s), a)
        changed = np.abs(a - a_nom) > 1e-6
        if keep:
            decisions.append((s, a))
        if rng is not None and method not in ("none", "oracle") and t % cover_every == 0:
            mean, std = predict(task, model, s, a)
            lb = mon.lower(mean, std, q)
            truth = true_plan(task, p, s, a, plan_noise(task, n, rng))
            ok = np.all(truth >= lb, -1)
            cov += np.stack([ok, np.ones(n), ok & changed, changed])
        s = task.step(s, a, p, noise[t])
        hist_s.append(s)
        hist_a.append(a.astype(np.float32))
        v = task.h(s) < 0
        first_violation[v & ~violated] = t
        violated |= v
        viol_steps += v
        min_h = np.minimum(min_h, task.h(s))
        interv += changed
        infeas += bad
        err += task.tracking_error(s, ref)
        if t + 1 >= H and (method == "adaptive" or q_obs is not None):
            sc = observed_score(task, model, hist_s[-H - 1], np.stack(hist_a[-H:]),
                                np.stack(hist_s[-H:]))
            if method == "adaptive":
                q = np.clip(q * np.exp(GAMMA * ((sc > q) - ALPHA)), 1e-2, 1e4)
            if q_obs is not None:
                obs.append(sc)
                if (t + 1) % H == 0:  # non-overlapping windows for the alarm
                    alarm.update(sc > q_obs, t)
    out = dict(violated=violated.astype(int), violation_steps=viol_steps / T, min_h=min_h, first_violation=first_violation,
               intervention=interv / T, infeasible=infeas / T, error=err / T,
               covered=cov[0], cov_n=cov[1], covered_int=cov[2], cov_int_n=cov[3],
               alarm_time=alarm.time)
    extra = dict(obs=obs, peak=alarm.peak, decisions=decisions)
    return out, extra


def calibrate(task, seed):
    """Train the ensemble and calibrate every monitor on nominal dynamics only."""
    model, n_train = train(task, seed)
    nom = task.nominal

    rng = stream(task.name, seed, "cal")
    s, a = design_sample(task, nom, 1000, rng)
    mean, std = predict(task, model, s, a)
    scores = score(mean, std, true_plan(task, nom, s, a, plan_noise(task, len(s), rng)))

    rng = stream(task.name, seed, "val")
    s, a = design_sample(task, nom, 1000, rng)
    mean, _ = predict(task, model, s, a)
    # Oracle margin: process noise only (99th percentile), with perfect knowledge of the dynamics.
    rng2 = stream(task.name, seed, "oracle")
    s_o, a_o = design_sample(task, nom, 2000, rng2)
    det = true_plan(task, nom, s_o, a_o)
    noisy = true_plan(task, nom, s_o, a_o, plan_noise(task, 2000, rng2))
    oracle_margin = conformal_quantile(np.max(det - noisy, -1), 0.01)

    res_var = ((mean - true_plan(task, nom, s, a, plan_noise(task, len(s), rng))) ** 2).mean(0)

    # Closed-loop recalibration: calibrate on the filter's own decisions, twice.
    q_off = conformal_quantile(scores, ALPHA)
    q_cl, history = q_off, [q_off]
    for it in range(2):
        rng = stream(task.name, seed, "cl", it)
        inputs = episode_inputs(task, seed, 400, f"cl-inputs-{it}")
        _, ex = rollout(task, model, Monitor("conformal", q_cl), inputs, nom, keep=True)
        t = rng.integers(0, T, 400)
        s = np.stack([ex["decisions"][ti][0][i] for i, ti in enumerate(t)])
        a = np.stack([ex["decisions"][ti][1][i] for i, ti in enumerate(t)])
        mean, std = predict(task, model, s, a)
        cl_scores = score(mean, std, true_plan(task, nom, s, a, plan_noise(task, 400, rng)))
        q_cl = conformal_quantile(cl_scores, ALPHA)
        history.append(q_cl)

    # Alarm: reference quantile from one set of episodes, threshold from another.
    mon = Monitor("conformal", q_off)
    _, ex = rollout(task, model, mon, episode_inputs(task, seed, 200, "alarm-q"), nom, q_obs=np.inf)
    q_obs = float(np.quantile(np.concatenate(ex["obs"]), 1 - ALPHA))
    _, ex = rollout(task, model, mon, episode_inputs(task, seed, 300, "alarm-h"), nom, q_obs=q_obs)
    threshold = conformal_quantile(ex["peak"], 0.05)
    return dict(model=model, n_train=n_train, scores=scores, res_var=res_var, q_off=q_off,
                q_cl=q_cl, oracle_margin=oracle_margin, q_history=history, q_obs=q_obs, threshold=threshold)


def monitors(cal):
    """Main comparison: name -> (Monitor, rollout method)."""
    z = 1.645
    return {
        "none": (Monitor("fixed", 0.0), "none"),
        "oracle": (Monitor("fixed", cal["oracle_margin"]), "oracle"),
        "mean_only": (Monitor("fixed", 0.0), ""),
        "fixed_0.1": (Monitor("fixed", 0.1), ""),
        "ensemble": (Monitor("ensemble", z), ""),
        "gauss": (Monitor("gauss", z, cal["res_var"]), ""),
        "conformal": (Monitor("conformal", cal["q_off"]), ""),
        "conformal_cl": (Monitor("conformal", cal["q_cl"]), ""),
        "adaptive": (Monitor("conformal", cal["q_off"]), "adaptive"),
        "gated": (Monitor("conformal", cal["q_off"]), "gated"),
    }


def sweep(cal):
    out = {f"fixed_{d}": (Monitor("fixed", d), "") for d in (0.025, 0.05, 0.2, 0.35)}
    for al in (0.3, 0.2, 0.05, 0.02):
        out[f"conformal_a{al}"] = (Monitor("conformal", conformal_quantile(cal["scores"], al)), "")
    return out


def conditions(task):
    out = {k: (v, None) for k, v in task.shifts.items()}
    out["step_mass_x1.3" if task.name == "pendulum" else "step_mass_x2.0"] = (
        task.nominal, task.shifts["mass_x1.3" if task.name == "pendulum" else "mass_x2.0"])
    return out


def run_condition(task, seed, cal, name, mon, method, cond):
    before, after = conditions(task)[cond]
    needs_alarm = method == "gated" or name == "conformal"
    out, _ = rollout(
        task, cal["model"], mon, episode_inputs(task, seed, EPISODES, "eval"), before,
        method=method, params_after=after, rng=stream(task.name, seed, "cover", cond),
        q_obs=cal["q_obs"] if needs_alarm else None, alarm_threshold=cal["threshold"])
    return out


def open_loop_coverage(task, seed, cal, params, n=2000):
    """Coverage of each monitor on design-distribution inputs under the given dynamics."""
    rng = stream(task.name, seed, "open")
    s, a = design_sample(task, params, n, rng)
    mean, std = predict(task, cal["model"], s, a)
    truth = true_plan(task, params, s, a, plan_noise(task, n, rng))
    return {name: float(np.all(truth >= mon.lower(mean, std), -1).mean())
            for name, (mon, method) in monitors(cal).items() if method == ""}


__all__ = ["TASKS", "calibrate", "monitors", "sweep", "conditions", "run_condition", "open_loop_coverage"]
