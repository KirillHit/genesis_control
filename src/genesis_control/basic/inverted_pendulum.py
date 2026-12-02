"""Batched Genesis port of Gymnasium MuJoCo's InvertedPendulum-v5."""

import math
from importlib.resources import as_file, files
from typing import Literal

import genesis as gs
import torch

from genesis_control.genesis_env import (
    GenesisResetResult,
    GenesisStepResult,
    GenesisTensorSpec,
    GenesisVecEnv,
)


class InvertedPendulum(GenesisVecEnv):
    """Balance a pole upright by applying a horizontal force to its cart.

    Each action is a scalar in [-3, 3]. Observations contain cart position,
    pole angle, cart velocity, and pole angular velocity, in that order.
    The pole falls when its angle exceeds 0.2 radians in either direction.
    """

    action_dim = 1
    observation_dim = 4
    action_low = -3.0
    action_high = 3.0
    dt = 0.04
    substeps = 2
    termination_angle = 0.2

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.01,
        max_episode_steps: int = 1000,
        render_mode: Literal["human"] | None = None,
        env_spacing: tuple[float, float] = (2.2, 2.0),
    ) -> None:
        """Build a Genesis scene for the batch after the caller initializes Genesis."""
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if not math.isfinite(reset_noise_scale) or reset_noise_scale < 0:
            raise ValueError("reset_noise_scale must be finite and nonnegative")
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render mode: {render_mode!r}. Expected None or 'human'.")

        self.num_envs = num_envs
        self.render_mode = render_mode
        self.reset_noise_scale = reset_noise_scale
        self.max_episode_steps = max_episode_steps
        self._build_scene(env_spacing)

        slider = self._pendulum.get_joint("slider")
        hinge = self._pendulum.get_joint("hinge")
        self._slider_dofs = slider.dofs_idx_local
        self._position_indices = slider.qs_idx_local + hinge.qs_idx_local
        self._velocity_indices = slider.dofs_idx_local + hinge.dofs_idx_local
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self.action_spec = GenesisTensorSpec(
            (self.action_dim,), gs.tc_float, self.action_low, self.action_high
        )
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()

    def _build_scene(self, env_spacing: tuple[float, float]) -> None:
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=self.substeps),
            rigid_options=gs.options.RigidOptions(
                enable_collision=False,
                enable_mujoco_compatibility=True,
                integrator=gs.integrator.implicitfast,
            ),
            show_viewer=self.render_mode == "human",
        )
        asset = files("genesis_control.basic").joinpath("assets", "inverted_pendulum.xml")
        with as_file(asset) as path:
            self._pendulum = self._scene.add_entity(
                gs.morphs.MJCF(file=str(path), default_armature=None)
            )
            self._scene.build(n_envs=self.num_envs, env_spacing=env_spacing)

    def observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read the current positions and velocities."""
        position = self._pendulum.get_qpos(self._position_indices, envs_idx=env_ids)
        velocity = self._pendulum.get_dofs_velocity(self._velocity_indices, envs_idx=env_ids)
        return torch.cat((position, velocity), dim=-1)

    def reset(
        self, env_ids: torch.Tensor | None = None, *, seed: int | None = None
    ) -> GenesisResetResult:
        """Reset with fresh noise for the full batch or the selected environments.

        Pass unique batch indices in a one-dimensional tensor. A seed restarts the reset RNG.
        """
        if env_ids is not None:
            if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("env_ids must be a one-dimensional integer tensor")
            env_ids = env_ids.to(device=self.device, dtype=gs.tc_int)

        if seed is not None:
            self._generator.manual_seed(seed)
        count = self.num_envs if env_ids is None else env_ids.numel()
        shape = (count, *self.observation_spec.shape)
        dtype = self.observation_spec.dtype
        if count == 0:
            return GenesisResetResult(torch.empty(shape, dtype=dtype, device=self.device), {})

        self._scene.reset(envs_idx=env_ids)
        noise = torch.rand(shape, dtype=dtype, device=self.device, generator=self._generator)
        noise = (2 * noise - 1) * self.reset_noise_scale
        self._pendulum.set_qpos(noise[:, :2].contiguous(), self._position_indices, envs_idx=env_ids)
        self._pendulum.set_dofs_velocity(
            noise[:, 2:].contiguous(), self._velocity_indices, envs_idx=env_ids
        )
        return GenesisResetResult(self.observe(env_ids), {})

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Clip actions to the motor range and advance the simulation by one step."""
        shape = (self.num_envs, *self.action_spec.shape)
        if actions.shape != shape:
            raise ValueError(f"actions must have shape {shape}")
        if actions.device != self.device or not actions.is_floating_point():
            raise ValueError("actions must be floating-point tensors on the simulation device")

        # The MJCF's slide motor has gear 100. Genesis force control accepts newtons.
        command = (
            actions.detach().to(self.action_spec.dtype).clamp(self.action_low, self.action_high)
        )
        force = command * 100.0
        self._pendulum.control_dofs_force(force, self._slider_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")

        observation = self.observe()
        terminated = ~torch.isfinite(observation).all(dim=1) | (
            observation[:, 1].abs() > self.termination_angle
        )
        reward = (~terminated).to(observation.dtype)
        truncated = self._scene.sim.steps >= self.max_episode_steps
        return GenesisStepResult(
            observation, reward, terminated, truncated, {"reward_survive": reward}
        )

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
