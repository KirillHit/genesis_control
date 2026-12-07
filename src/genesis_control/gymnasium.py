"""Optional Gymnasium interface for Torch environments."""

import warnings
from typing import TYPE_CHECKING, ClassVar

import genesis as gs
import numpy as np
import torch
from gymnasium import Env, register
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


class GymnasiumEnv(Env[np.ndarray, np.ndarray]):
    """Expose one Genesis instance through the Gymnasium Env API."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["human"]}

    def __init__(self, env: "GenesisVecEnv") -> None:
        """Adapt a single-row Genesis environment and own its lifetime."""
        if env.num_envs != 1:
            raise ValueError("GymnasiumEnv requires exactly one environment")
        self.env = env
        self.render_mode = env.render_mode
        self.observation_space = _box(env.observation_spec)
        self.action_space = _box(env.action_spec)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Reset the environment and return its initial observation."""
        super().reset(seed=seed, options=options)
        self.env.reset(seed=seed)
        return _numpy(self.env.observe()[0]), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """Advance the environment by one step."""
        actions = torch.as_tensor(
            action, dtype=self.env.action_spec.dtype, device=self.env.device
        ).unsqueeze(0)
        result = self.env.step(actions)
        info = {
            key: value[0].item() if value.ndim == 1 else _numpy(value[0])
            for key, value in result.info.items()
        }
        return (
            _numpy(result.observation[0]),
            float(result.reward[0].item()),
            bool(result.terminated[0].item()),
            bool(result.truncated[0].item()),
            info,
        )

    def render(self) -> None:
        """Return None since the human viewer updates during simulation."""

    def close(self) -> None:
        """Close the underlying Genesis environment."""
        self.env.close()


class GymnasiumVecEnv(VectorEnv):
    """Expose a Genesis batch as a Gymnasium vector environment."""

    def __init__(
        self,
        env: "GenesisVecEnv",
        *,
        autoreset_mode: AutoresetMode | str = AutoresetMode.NEXT_STEP,
    ) -> None:
        """Adapt the given environment and take ownership of its lifetime."""
        self.autoreset_mode = AutoresetMode(autoreset_mode)
        self.env = env
        self.num_envs = env.num_envs
        self._pending_reset = np.zeros(self.num_envs, dtype=np.bool_)
        self.render_mode = env.render_mode
        self.metadata = {
            "render_modes": ["human"],
            "autoreset_mode": self.autoreset_mode,
        }
        self.single_observation_space = _box(env.observation_spec)
        self.single_action_space = _box(env.action_spec)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def reset(
        self,
        *,
        seed: int | list[int | None] | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Reset the full batch or the rows selected by options['reset_mask']."""
        if isinstance(seed, list):
            if len(seed) != self.num_envs:
                raise ValueError(f"Expected {self.num_envs} seeds, got {len(seed)}")
            seed = seed[0]
            warnings.warn(
                "Genesis uses a single seed for the batch. Using the first entry in seed.",
                stacklevel=2,
            )
        super().reset(seed=seed)
        mask = self._reset_mask(options)
        tensor_mask = None if mask is None else torch.as_tensor(mask, device=self.env.device)
        self.env.reset(tensor_mask, seed=seed)
        if mask is None:
            self._pending_reset[:] = False
        else:
            self._pending_reset[mask] = False
        return _numpy(self.env.observe()), {}

    def _reset_mask(self, options: dict[str, object] | None) -> np.ndarray | None:
        if options is None or "reset_mask" not in options:
            return None
        mask = options.pop("reset_mask")
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise AssertionError("reset_mask must be a NumPy boolean array")
        if mask.shape != (self.num_envs,) or not mask.any():
            raise AssertionError(
                f"reset_mask must have shape ({self.num_envs},) and select at least one row"
            )
        return mask

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Advance the batch and return NumPy arrays."""
        pending = self._pending_reset
        reset_mask = None
        if pending.any():
            if self.autoreset_mode is AutoresetMode.DISABLED:
                raise AssertionError("Reset all finished environments before calling step()")
            # The scene steps as a batch. Discard these rows' transitions after the step.
            reset_mask = torch.as_tensor(pending, device=self.env.device)
        result = self.env.step(
            torch.as_tensor(actions, dtype=self.env.action_spec.dtype, device=self.env.device)
        )
        observation = _numpy(result.observation)
        reward = _numpy(result.reward).astype(np.float64, copy=False)
        terminated = _numpy(result.terminated)
        truncated = _numpy(result.truncated)
        values = {key: _numpy(tensor) for key, tensor in result.info.items()}
        # Match the arrays Gymnasium builds from Python scalars returned by GymnasiumEnv.
        scalar_dtypes = {"f": float, "i": int, "u": int, "b": bool}
        values = {
            key: value.astype(scalar_dtypes[value.dtype.kind], copy=False)
            if value.ndim == 1
            else value
            for key, value in values.items()
        }
        done = terminated | truncated
        info = {}
        active = ~pending
        if self.autoreset_mode is AutoresetMode.SAME_STEP and done.any():
            for index in np.flatnonzero(done):
                final = {
                    "final_obs": observation[index].copy(),
                    "final_info": {
                        key: value[index].item() if value.ndim == 1 else value[index]
                        for key, value in values.items()
                    },
                }
                info = self._add_info(info, final, index)
            active = ~done
            reset_mask = torch.as_tensor(done, device=self.env.device)
        elif self.autoreset_mode is AutoresetMode.NEXT_STEP:
            reward[pending] = 0
            terminated[pending] = False
            truncated[pending] = False

        if reset_mask is not None:
            self.env.reset(reset_mask)
            observation[~active] = _numpy(self.env.observe())[~active]

        self._pending_reset = done & active

        if active.any():
            for key, value in values.items():
                value[~active] = 0
                info[key] = value
                info[f"_{key}"] = active.copy()
        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        """Return None since the human viewer updates during simulation."""

    def close_extras(self) -> None:
        """Close the underlying Genesis environment."""
        self.env.close()


def _make_genesis_env(env_id: str, **kwargs: object) -> "GenesisVecEnv":
    if not gs._initialized:  # noqa: SLF001 - Genesis exposes no public initialization flag.
        gs.init()
    return make(env_id, **kwargs)


def _make_env(env_id: str, *, num_envs: int = 1, **kwargs: object) -> GymnasiumEnv:
    if num_envs != 1:
        raise ValueError("Use gymnasium.make_vec() for more than one environment")
    return GymnasiumEnv(_make_genesis_env(env_id, num_envs=1, **kwargs))


def _make_vector_env(
    env_id: str,
    *,
    autoreset_mode: AutoresetMode | str = AutoresetMode.NEXT_STEP,
    **kwargs: object,
) -> GymnasiumVecEnv:
    mode = AutoresetMode(autoreset_mode)
    return GymnasiumVecEnv(_make_genesis_env(env_id, **kwargs), autoreset_mode=mode)


for env_id in ENVIRONMENTS:
    register(
        id=f"Genesis/{env_id}",
        entry_point=_make_env,
        vector_entry_point=_make_vector_env,
        kwargs={"env_id": env_id},
    )
