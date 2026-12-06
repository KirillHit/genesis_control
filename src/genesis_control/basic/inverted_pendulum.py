"""Batched Genesis port of Gymnasium MuJoCo's InvertedPendulum-v5."""

from typing import Literal

import genesis as gs
import torch

from genesis_control.basic.helpers.prepare_inputs import (
    prepare_actions,
    prepare_reset_mask,
    validate_options,
)
from genesis_control.basic.helpers.scene import build_scene, reset_rigid_state
from genesis_control.genesis_env import (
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
    motor_gear = 100.0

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
        validate_options(num_envs, max_episode_steps, reset_noise_scale, render_mode)
        self.num_envs = num_envs
        self.render_mode = render_mode
        self.reset_noise_scale = reset_noise_scale
        self.max_episode_steps = max_episode_steps
        self._scene, self._entity = build_scene(
            self,
            "inverted_pendulum.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
            collision=False,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._motor_dofs = self._entity.get_joint("slider").dofs_idx_local
        self.action_spec = GenesisTensorSpec(
            (self.action_dim,), gs.tc_float, self.action_low, self.action_high
        )
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()

    def observe(self) -> torch.Tensor:
        """Read the current positions and velocities."""
        position = self._entity.get_qpos()
        velocity = self._entity.get_dofs_velocity()
        return torch.cat((position, velocity), dim=-1)

    def reset(self, mask: torch.Tensor | None = None, *, seed: int | None = None) -> None:
        """Reset with fresh noise for the full batch or the selected environments."""
        mask = prepare_reset_mask(self, mask)

        if seed is not None:
            self._generator.manual_seed(seed)
        shape = (self.num_envs, *self.observation_spec.shape)
        dtype = self.observation_spec.dtype
        noise = torch.rand(shape, dtype=dtype, device=self.device, generator=self._generator)
        noise = (2 * noise - 1) * self.reset_noise_scale
        position, velocity = noise[:, :2].contiguous(), noise[:, 2:].contiguous()
        reset_rigid_state(self._scene, self._entity, position, velocity, mask)

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Clip actions to the motor range and advance the simulation by one step."""
        actions = prepare_actions(self, actions)
        force = actions.clamp(self.action_low, self.action_high) * self.motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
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
