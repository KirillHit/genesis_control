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


def prepare_reset_mask(env: GenesisVecEnv, mask: torch.Tensor | None) -> torch.Tensor | None:
    """Validate the reset mask and put it on the simulation device."""
    if mask is None:
        return None
    if mask.shape != (env.num_envs,) or mask.dtype != torch.bool:
        raise ValueError(f"reset mask must be a boolean tensor of shape ({env.num_envs},)")
    return mask.to(device=env.device)


def prepare_actions(env: GenesisVecEnv, actions: torch.Tensor) -> torch.Tensor:
    """Validate actions and detach them for simulation and reward calculation."""
    shape = (env.num_envs, *env.action_spec.shape)
    if actions.shape != shape:
        raise ValueError(f"actions must have shape {shape}")
    if actions.device != env.device or not actions.is_floating_point():
        raise ValueError("actions must be floating-point tensors on the simulation device")
    return actions.detach().to(env.action_spec.dtype)
