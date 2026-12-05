"""Genesis implementation of Hopper-v5."""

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


class Hopper(GenesisVecEnv):
    """Move forward on one leg while staying upright."""

    substeps = 4
    dt = 0.002 * substeps
    observation_dim = 11
    healthy_state_limit = 100.0
    healthy_z_range = (0.7, float("inf"))
    healthy_angle_range = (-0.2, 0.2)

    action_low = -1.0
    action_high = 1.0

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.005,
        max_episode_steps: int = 1000,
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
            "hopper.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._init_model()

    def _init_model(self) -> None:
        motors = (("thigh_joint", 200.0), ("leg_joint", 200.0), ("foot_joint", 200.0))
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

    def _state(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._entity.get_qpos(envs_idx=env_ids)
        velocity = self._entity.get_dofs_velocity(envs_idx=env_ids)
        return position, velocity

    def _random(self, shape: tuple[int, int]) -> torch.Tensor:
        values = torch.rand(shape, dtype=gs.tc_float, device=self.device, generator=self._generator)
        return 2 * values - 1

    def _reset_state(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.reset_noise_scale
        position = self._initial_position + scale * self._random((count, self._entity.n_qs))
        velocity = scale * self._random((count, self._entity.n_dofs))
        return position, velocity

    def _position_info(self, position: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "x_position": position[:, 0],
            "z_distance_from_origin": position[:, 1] - self._initial_position[1],
        }

    def observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read joint state with the global position omitted."""
        return self._observation(*self._state(env_ids))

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
        return GenesisResetResult(
            self._observation(position, velocity), self._position_info(position)
        )

    def _observation(self, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        return torch.cat((position[:, 1:], velocity.clamp(-10, 10)), dim=-1)

    def _healthy(self, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        z, angle = position[:, 1], position[:, 2]
        low_z, high_z = self.healthy_z_range
        low_angle, high_angle = self.healthy_angle_range
        upright = (low_z < z) & (z < high_z) & (low_angle < angle) & (angle < high_angle)
        bound = self.healthy_state_limit
        bounded = (position[:, 2:].abs() < bound).all(dim=-1) & (velocity.abs() < bound).all(dim=-1)
        return upright & bounded

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the robot and score its forward progress."""
        actions = prepare_actions(self, actions)
        before = self._entity.get_qpos((0,))[:, 0]
        force = actions.clamp(self.action_low, self.action_high) * self._motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")
        position, velocity = self._state()
        speed = (position[:, 0] - before) / self.dt
        control = -0.001 * actions.square().sum(dim=-1)
        healthy = self._healthy(position, velocity)
        info = {
            **self._position_info(position),
            "x_velocity": speed,
            "reward_forward": speed,
            "reward_ctrl": control,
        }
        survive = healthy.to(speed.dtype)
        info["reward_survive"] = survive
        truncated = self._scene.sim.steps >= self.max_episode_steps
        observation = self._observation(position, velocity)
        return GenesisStepResult(observation, speed + control + survive, ~healthy, truncated, info)

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
