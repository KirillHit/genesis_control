"""Check the public batched API of every built-in environment on CPU."""

from collections.abc import Iterator

import pytest
import torch

from genesis_control import GenesisVecEnv, make
from genesis_control.factory import ENVIRONMENTS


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
    """Observe and step return valid tensors for the full batch."""
    assert env.reset(seed=0) is None
    initial = env.observe()
    step = env.step(actions)

    for observation in (initial, step.observation):
        assert observation.shape == (env.num_envs, *env.observation_spec.shape)
        assert observation.dtype == env.observation_spec.dtype
        assert torch.isfinite(observation).all()

    assert step.reward.shape == (env.num_envs,)
    assert torch.isfinite(step.reward).all()
    for flags in (step.terminated, step.truncated):
        assert flags.shape == (env.num_envs,)
        assert flags.dtype == torch.bool

    torch.testing.assert_close(env.observe(), step.observation)


def test_partial_reset(env: GenesisVecEnv, actions: torch.Tensor) -> None:
    """Reset changes only the selected rows."""
    mask = torch.tensor([True, False, True], device=env.device)

    env.reset(seed=0)
    env.step(actions)
    untouched_after_step = env.step(actions).observation[1].clone()

    env.reset(seed=0)
    before_reset = env.step(actions).observation.clone()

    env.reset(torch.zeros_like(mask))
    torch.testing.assert_close(env.observe(), before_reset)

    env.reset(mask, seed=1)
    after_reset = env.observe()
    torch.testing.assert_close(after_reset[~mask], before_reset[~mask])
    assert not torch.allclose(after_reset[mask], before_reset[mask])

    step = env.step(actions)
    assert step.truncated.tolist() == [False, True, False]
    torch.testing.assert_close(step.observation[1], untouched_after_step)

    env.reset(seed=1)
    full_reset = env.observe()
    env.reset(torch.ones_like(mask), seed=1)
    torch.testing.assert_close(env.observe(), full_reset)


def test_invalid_reset_mask(env: GenesisVecEnv) -> None:
    """Reject integer indices and masks with the wrong batch size."""
    for mask in (torch.tensor([0, 2]), torch.ones(env.num_envs + 1, dtype=torch.bool)):
        with pytest.raises(ValueError, match="reset mask"):
            env.reset(mask)
