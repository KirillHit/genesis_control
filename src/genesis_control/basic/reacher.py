"""Genesis implementation of Reacher-v5."""

import math
from typing import Literal

import genesis as gs
import torch

from genesis_control.basic.helpers.prepare_inputs import (
    prepare_actions,
    prepare_env_ids,
    validate_options,
)
from genesis_control.basic.helpers.scene import build_scene, reset_rigid_state
from genesis_control.genesis_env import (
    GenesisResetResult,
    GenesisStepResult,
    GenesisTensorSpec,
    GenesisVecEnv,
)


class Reacher(GenesisVecEnv):
    """Reach a random target with a two-joint arm."""

    observation_dim = 10
    substeps = 2
    dt = 0.01 * substeps
    goal_radius = 0.2

    action_low = -1.0
    action_high = 1.0

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.1,
        max_episode_steps: int = 50,
        render_mode: Literal["human"] | None = None,
        env_spacing: tuple[float, float] = (2.2, 2.0),
    ) -> None:
        """Build the scene after the caller initializes Genesis."""
        validate_options(num_envs, max_episode_steps, reset_noise_scale, render_mode)
        self.num_envs = num_envs
        self.render_mode = render_mode
        self.reset_noise_scale = reset_noise_scale
        self.max_episode_steps = max_episode_steps
        self._scene, self._entity = build_scene(
            self,
            "reacher.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
            collision=False,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._init_model()

    def _init_model(self) -> None:
        motors = (("joint0", 200.0), ("joint1", 200.0))
        self._motor_dofs = [self._entity.get_joint(name).dofs_idx_local[0] for name, _ in motors]
        self._motor_gear = torch.tensor(
            [gear for _, gear in motors], dtype=gs.tc_float, device=self.device
        )
        self.action_spec = GenesisTensorSpec(
            (len(motors),), gs.tc_float, self.action_low, self.action_high
        )
        self._initial_position = self._entity.get_qpos(envs_idx=(0,))[0]
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()
        self._tip = self._entity.get_link("fingertip")
        self._target = self._entity.get_link("target")

    def _state(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._entity.get_qpos(envs_idx=env_ids)
        velocity = self._entity.get_dofs_velocity(envs_idx=env_ids)
        return position, velocity

    def _random(self, shape: tuple[int, int]) -> torch.Tensor:
        values = torch.rand(shape, dtype=gs.tc_float, device=self.device, generator=self._generator)
        return 2 * values - 1

    def _reset_state(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._initial_position + self._random((count, 4)) * self.reset_noise_scale
        radius, fraction = torch.rand(
            (2, count), dtype=position.dtype, device=self.device, generator=self._generator
        )
        radius = self.goal_radius * radius.sqrt()
        angle = math.tau * fraction
        position[:, 2:] = radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
        velocity = self._random((count, 4)) * 0.005
        velocity[:, 2:] = 0
        return position, velocity

    def _observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read joint angles, target, joint velocities, and fingertip displacement."""
        return self._observation(*self._state(env_ids), self._displacement(env_ids))

    def reset(
        self, env_ids: torch.Tensor | None = None, *, seed: int | None = None
    ) -> GenesisResetResult:
        """Reset the full batch or the rows selected by env_ids."""
        env_ids = prepare_env_ids(self, env_ids, dtype=gs.tc_int)
        if seed is not None:
            self._generator.manual_seed(seed)
        count = self.num_envs if env_ids is None else env_ids.numel()
        if count == 0:
            return GenesisResetResult(
                torch.empty(
                    (0, *self.observation_spec.shape),
                    dtype=self.observation_spec.dtype,
                    device=self.device,
                ),
                {},
            )
        position, velocity = self._reset_state(count)
        reset_rigid_state(self._scene, self._entity, position, velocity, env_ids)
        return GenesisResetResult(self._observe(env_ids), {})

    def _displacement(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self._tip.get_pos(env_ids) - self._target.get_pos(env_ids)

    def _observation(
        self, position: torch.Tensor, velocity: torch.Tensor, displacement: torch.Tensor
    ) -> torch.Tensor:
        angles = position[:, :2]
        return torch.cat(
            (angles.cos(), angles.sin(), position[:, 2:], velocity[:, :2], displacement[:, :2]),
            dim=-1,
        )

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the arm and score its distance from the target."""
        actions = prepare_actions(self, actions)
        force = actions.clamp(self.action_low, self.action_high) * self._motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")
        displacement = self._displacement()
        distance = -torch.linalg.vector_norm(displacement, dim=-1)
        control = -actions.square().sum(dim=-1)
        observation = self._observation(*self._state(), displacement)
        truncated = self._scene.sim.steps >= self.max_episode_steps
        terminated = torch.zeros_like(truncated)
        return GenesisStepResult(
            observation,
            distance + control,
            terminated,
            truncated,
            {"reward_dist": distance, "reward_ctrl": control},
        )

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
