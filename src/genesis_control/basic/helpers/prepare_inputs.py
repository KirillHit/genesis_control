"""Validate options and prepare batched inputs for the built-in environments."""

import math

import torch

from genesis_control.genesis_env import GenesisVecEnv


def validate_options(
    num_envs: int,
    max_episode_steps: int,
    reset_noise_scale: float,
    render_mode: str | None,
) -> None:
    """Check constructor options shared by the built-in tasks."""
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    if max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")
    if not math.isfinite(reset_noise_scale) or reset_noise_scale < 0:
        raise ValueError("reset_noise_scale must be finite and nonnegative")
    if render_mode not in (None, "human"):
        raise ValueError(f"Unsupported render mode: {render_mode!r}. Expected None or 'human'.")


def prepare_env_ids(
    env: GenesisVecEnv, env_ids: torch.Tensor | None, *, dtype: torch.dtype
) -> torch.Tensor | None:
    """Convert valid batch indices to the requested device and dtype."""
    if env_ids is None:
        return None
    if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("env_ids must be a one-dimensional integer tensor")
    return env_ids.to(device=env.device, dtype=dtype)


def prepare_actions(env: GenesisVecEnv, actions: torch.Tensor) -> torch.Tensor:
    """Validate actions and detach them for simulation and reward calculation."""
    shape = (env.num_envs, *env.action_spec.shape)
    if actions.shape != shape:
        raise ValueError(f"actions must have shape {shape}")
    if actions.device != env.device or not actions.is_floating_point():
        raise ValueError("actions must be floating-point tensors on the simulation device")
    return actions.detach().to(env.action_spec.dtype)
