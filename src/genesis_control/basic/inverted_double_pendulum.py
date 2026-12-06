"""Batched Genesis port of Gymnasium MuJoCo's InvertedDoublePendulum-v5."""

from typing import Literal

import genesis as gs
import torch
from genesis.utils.misc import qd_to_torch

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


class InvertedDoublePendulum(GenesisVecEnv):
    """Balance two linked poles upright by pushing the cart horizontally."""

    action_dim = 1
    observation_dim = 9
    action_low = -1.0
    action_high = 1.0
    dt = 0.05
    substeps = 5
    termination_height = 1.0
    motor_gear = 500.0
    healthy_reward = 10.0
    tip_offset = 0.6

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.1,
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
            "inverted_double_pendulum.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
            collision=False,
            gravity=(1e-05, 0.0, -9.81),
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._motor_dofs = self._entity.get_joint("slider").dofs_idx_local
        self.action_spec = GenesisTensorSpec(
            (self.action_dim,), gs.tc_float, self.action_low, self.action_high
        )
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()
        # Genesis applies the slider's MJCF limit margin through the effective range.
        self._entity.set_dofs_limit([-0.99], [0.99], self._motor_dofs)
        self._tip_link = self._entity.get_link("pole2")
        self._last_constraint_force = torch.zeros(
            (self.num_envs, 1), dtype=gs.tc_float, device=self.device
        )

    def observe(self) -> torch.Tensor:
        """Read cart position, joint angle encodings, velocities, and slider constraint force."""
        position = self._entity.get_qpos()
        velocity = self._entity.get_dofs_velocity()
        return self._observation(position, velocity)

    def reset(self, mask: torch.Tensor | None = None, *, seed: int | None = None) -> None:
        """Reset selected rows and clear the last-step slider force.

        The constraint solver computes a new force on the next step, including
        when reset noise places the cart against a limit.
        """
        mask = prepare_reset_mask(self, mask)

        if seed is not None:
            self._generator.manual_seed(seed)
        dtype = self.observation_spec.dtype
        position_shape = (self.num_envs, self._entity.n_qs)
        velocity_shape = (self.num_envs, self._entity.n_dofs)
        position = torch.rand(
            position_shape, dtype=dtype, device=self.device, generator=self._generator
        )
        position = (2 * position - 1) * self.reset_noise_scale
        velocity = torch.randn(
            velocity_shape, dtype=dtype, device=self.device, generator=self._generator
        )
        velocity = velocity * self.reset_noise_scale
        reset_rigid_state(self._scene, self._entity, position, velocity, mask)

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the cart and score the height and stability of the poles."""
        actions = prepare_actions(self, actions)
        force = actions.clamp(self.action_low, self.action_high) * self.motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")

        self._sample_constraint_force()
        position = self._entity.get_qpos()
        velocity = self._entity.get_dofs_velocity()
        observation = self._observation(position, velocity)
        x, z = self._tip_position()
        terminated = z <= self.termination_height
        distance_penalty = -0.01 * x.square() - (z - 2).square()
        velocity_penalty = -0.001 * velocity[:, 1].square() - 0.005 * velocity[:, 2].square()
        survive = (~terminated).to(z.dtype) * self.healthy_reward
        reward = survive + distance_penalty + velocity_penalty
        info = {
            "reward_survive": survive,
            "distance_penalty": distance_penalty,
            "velocity_penalty": velocity_penalty,
        }
        truncated = self._scene.sim.steps >= self.max_episode_steps
        return GenesisStepResult(observation, reward, terminated, truncated, info)

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()

    def _sample_constraint_force(self) -> None:
        # Even set_qpos alone invalidates the force buffer for the entire batch.
        state = self._scene.sim.rigid_solver.constraint_solver.constraint_state
        force = qd_to_torch(state.qfrc_constraint, col_mask=self._motor_dofs, transpose=True)
        if force is None:
            self._last_constraint_force.zero_()
        else:
            self._last_constraint_force = force.clamp(-10, 10)

    def _observation(self, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        force = torch.where(
            self._scene.sim.steps.unsqueeze(-1) > 0, self._last_constraint_force, 0.0
        )
        angles = position[:, 1:]
        return torch.cat(
            (
                position[:, :1],
                angles.sin(),
                angles.cos(),
                velocity.clamp(-10, 10),
                force,
            ),
            dim=-1,
        )

    def _tip_position(self) -> tuple[torch.Tensor, torch.Tensor]:
        # In MuJoCo compatibility mode, link poses precede the final integration.
        pos = self._tip_link.get_pos()
        w, _, y, _ = self._tip_link.get_quat().unbind(-1)
        x = pos[:, 0] + self.tip_offset * (2 * w * y)
        z = pos[:, 2] + self.tip_offset * (1 - 2 * y.square())
        return x, z
