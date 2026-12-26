import gymnasium as gym
import numpy as np
import pytest

from safemon.envs import CartPole, Params, Pendulum


def test_pendulum_matches_gymnasium():
    env = gym.make("Pendulum-v1").unwrapped
    env.reset(seed=0)
    task, p = Pendulum(), Params(1.0, 0.0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        s, a = rng.uniform(-1, 1, 2), rng.uniform(-1, 1)
        env.state = s.copy()
        env.step(np.array([2 * a]))
        np.testing.assert_allclose(task.step(s, a, p), env.state, atol=1e-6)


@pytest.mark.parametrize("sign", [-1, 1])
def test_cartpole_matches_gymnasium_at_full_force(sign):
    env = gym.make("CartPole-v1").unwrapped
    env.reset(seed=0)
    task, p = CartPole(), Params(1.0, 0.0)
    task.dt, task.substeps = 0.02, 1
    rng = np.random.default_rng(0)
    for _ in range(100):
        s = rng.uniform(-0.2, 0.2, 4)
        env.state = tuple(s)
        env.steps_beyond_terminated = None
        env.step(int(sign > 0))
        np.testing.assert_allclose(task.step(s, float(sign), p), np.array(env.state), atol=1e-6)


@pytest.mark.parametrize("cls", [Pendulum, CartPole])
def test_safety_function_sign(cls):
    task = cls()
    s = np.zeros(task.state_dim)
    assert task.h(s) == 1
    s[0] = 5
    assert task.h(s) < 0
