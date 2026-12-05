"""Check the public batched API of every built-in environment on CPU."""

from collections.abc import Iterator

import genesis as gs
import pytest
import torch

from genesis_control import GenesisVecEnv, make
from genesis_control.factory import ENVIRONMENTS


@pytest.fixture(scope="session")
def _genesis_cpu() -> Iterator[None]:
    """Start Genesis once for the suite."""
    gs.init(backend=gs.cpu)
    try:
        yield
    finally:
        gs.destroy()


@pytest.fixture(params=tuple(ENVIRONMENTS))
def env(request: pytest.FixtureRequest, _genesis_cpu: None) -> Iterator[GenesisVecEnv]:
    """Build a fresh three-environment batch with a short time limit."""
    batch = make(request.param, num_envs=3, max_episode_steps=2)
    try:
        yield batch
    finally:
        batch.close()


@pytest.fixture
def actions(env: GenesisVecEnv) -> torch.Tensor:
    """Return one zero action per environment."""
    return torch.zeros(
        (env.num_envs, *env.action_spec.shape),
        dtype=env.action_spec.dtype,
        device=env.device,
    )


def test_reset_and_step(env: GenesisVecEnv, actions: torch.Tensor) -> None:
    """Reset and step return valid tensors for the full batch."""
    initial = env.reset(seed=0)
    step = env.step(actions)

    for observation in (initial.observation, step.observation):
        assert observation.shape == (env.num_envs, *env.observation_spec.shape)
        assert observation.dtype == env.observation_spec.dtype
        assert torch.isfinite(observation).all()

    assert step.reward.shape == (env.num_envs,)
    assert torch.isfinite(step.reward).all()
    for flags in (step.terminated, step.truncated):
        assert flags.shape == (env.num_envs,)
        assert flags.dtype == torch.bool


def test_partial_reset(env: GenesisVecEnv, actions: torch.Tensor) -> None:
    """Reset follows the requested order and leaves the other row alone."""
    env.reset(seed=0)
    env.step(actions)
    untouched_observation = env.step(actions).observation[1].clone()

    env.reset(seed=0)
    assert not env.step(actions).truncated.any()

    env_ids = torch.tensor([2, 0], device=env.device)
    reset_observation = env.reset(env_ids, seed=1).observation.clone()
    assert reset_observation.shape == (2, *env.observation_spec.shape)

    step = env.step(actions)
    assert step.truncated.tolist() == [False, True, False]
    torch.testing.assert_close(step.observation[1], untouched_observation)
    reset_rows_after_step = step.observation[env_ids]

    env.reset(seed=0)
    env.step(actions)
    reversed_ids = env_ids.flip(0)
    reversed_reset = env.reset(reversed_ids, seed=1)

    # The same seed assigns the same samples in request order, now to opposite rows.
    torch.testing.assert_close(reversed_reset.observation, reset_observation)
    reversed_step = env.step(actions)
    torch.testing.assert_close(reversed_step.observation[reversed_ids], reset_rows_after_step)
