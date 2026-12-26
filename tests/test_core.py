import numpy as np

from safemon.core import CusumAlarm, Monitor, conformal_quantile, safety_filter, score
from safemon.envs import Pendulum


def test_conformal_quantile_rank():
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9
    assert conformal_quantile(np.arange(1, 9), 0.1) == np.inf


def test_conformal_marginal_coverage():
    rng = np.random.default_rng(0)
    hits = [rng.standard_normal() <= conformal_quantile(rng.standard_normal(99), 0.1)
            for _ in range(20000)]
    assert abs(np.mean(hits) - 0.9) < 0.01


def test_score_and_bound_are_consistent():
    """score <= q exactly when every true h is above the conformal lower bound."""
    rng = np.random.default_rng(1)
    H = 12
    mean, std, truth = rng.random((500, H)), rng.random((500, H)) * 0.1, rng.random((500, H))
    q = 2.0
    inside = np.all(truth >= Monitor("conformal", q).lower(mean, std) - 1e-9, -1)
    np.testing.assert_array_equal(inside, score(mean, std, truth) <= q + 1e-6)


def test_oracle_filter_leaves_safe_action_alone():
    task = Pendulum()
    s = np.zeros((3, 2))
    a, bad = safety_filter(task, None, Monitor("fixed", 0.0), s, np.zeros(3),
                           oracle_params=task.nominal)
    assert np.all(a == 0) and not bad.any()


def test_alarm():
    alarm = CusumAlarm(2, threshold=3.0)
    for t in range(5):
        alarm.update(np.array([True, False]), t)
    assert alarm.time[0] == 1 and alarm.time[1] == -1
