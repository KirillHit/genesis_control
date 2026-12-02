"""Optional Gymnasium interface for Torch environments."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from gymnasium import register
from gymnasium.spaces import Box
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from genesis_control.factory import ENVIRONMENTS, make

if TYPE_CHECKING:
    from genesis_control.genesis_env import GenesisTensorSpec, GenesisVecEnv


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().copy()


def _box(spec: "GenesisTensorSpec") -> Box:
    dtype = torch.empty(0, dtype=spec.dtype, device="cpu").numpy().dtype
    low = _numpy(spec.low) if isinstance(spec.low, torch.Tensor) else spec.low
    high = _numpy(spec.high) if isinstance(spec.high, torch.Tensor) else spec.high
    return Box(
        low=-np.inf if low is None else low,
        high=np.inf if high is None else high,
        shape=spec.shape,
        dtype=dtype,
    )


def _vector_info(info: dict[str, torch.Tensor], mask: np.ndarray) -> dict[str, np.ndarray]:
    result = {}
    full_batch = mask.all()
    for key, tensor in info.items():
        values = _numpy(tensor)
        if not full_batch:
            batch = np.zeros((mask.size, *values.shape[1:]), dtype=values.dtype)
            batch[mask] = values
            values = batch
        result[key] = values
        result[f"_{key}"] = mask.copy()
    return result


class GymnasiumAdapter(VectorEnv):
    """Expose a Genesis batch as a Gymnasium vector environment with explicit resets."""

    def __init__(self, env: "GenesisVecEnv") -> None:
        """Adapt the given environment and take ownership of its lifetime."""
        self.env = env
        self.num_envs = env.num_envs
        self.render_mode = env.render_mode
        self.metadata = {"autoreset_mode": AutoresetMode.DISABLED}
        self.single_observation_space = _box(env.observation_spec)
        self.single_action_space = _box(env.action_spec)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Reset the full batch or the rows selected by options['reset_mask']."""
        super().reset(seed=seed)
        mask = self._reset_mask(options)
        env_ids = (
            None if mask.all() else torch.as_tensor(np.flatnonzero(mask), device=self.env.device)
        )
        result = self.env.reset(env_ids, seed=seed)
        observation = result.observation if env_ids is None else self.env.observe()
        return _numpy(observation), _vector_info(result.info, mask)

    def _reset_mask(self, options: dict[str, object] | None) -> np.ndarray:
        if options is None or "reset_mask" not in options:
            return np.ones(self.num_envs, dtype=np.bool_)
        mask = options["reset_mask"]
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise ValueError("reset_mask must be a NumPy boolean array")
        if mask.shape != (self.num_envs,) or not mask.any():
            raise ValueError(
                f"reset_mask must have shape ({self.num_envs},) and select at least one row"
            )
        return mask

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Advance the batch and return NumPy arrays."""
        result = self.env.step(
            torch.as_tensor(actions, dtype=self.env.action_spec.dtype, device=self.env.device)
        )
        mask = np.ones(self.num_envs, dtype=np.bool_)
        return (
            _numpy(result.observation),
            _numpy(result.reward),
            _numpy(result.terminated),
            _numpy(result.truncated),
            _vector_info(result.info, mask),
        )

    def render(self) -> None:
        """Return None since the human viewer updates during simulation."""

    def close_extras(self) -> None:
        """Close the underlying Genesis environment."""
        self.env.close()


def _make_vector_env(env_id: str, **kwargs: object) -> GymnasiumAdapter:
    return GymnasiumAdapter(make(env_id, **kwargs))


for env_id in ENVIRONMENTS:
    register(
        id=f"Genesis/{env_id}",
        vector_entry_point=_make_vector_env,
        kwargs={"env_id": env_id},
    )
