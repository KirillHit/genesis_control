"""Genesis implementation of Pusher-v5."""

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


class Pusher(GenesisVecEnv):
    """Push a cylinder toward the goal with a seven-joint arm."""

    observation_dim = 23
    substeps = 5
    dt = 0.01 * substeps

    action_low = -2.0
    action_high = 2.0

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.005,
        max_episode_steps: int = 100,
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
            "pusher_v5.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
            integrator=gs.integrator.Euler,
            gravity=(0.0, 0.0, 0.0),
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._init_model()

    def _init_model(self) -> None:
        motors = (
            ("r_shoulder_pan_joint", 1.0),
            ("r_shoulder_lift_joint", 1.0),
            ("r_upper_arm_roll_joint", 1.0),
            ("r_elbow_flex_joint", 1.0),
            ("r_forearm_roll_joint", 1.0),
            ("r_wrist_flex_joint", 1.0),
            ("r_wrist_roll_joint", 1.0),
        )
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
        self._object_spawn_center = self._initial_position.new_tensor((-0.15, 0.0))
        self._object_spawn_extent = self._initial_position.new_tensor((0.15, 0.2))
        self._task_links = [
            self._entity.get_link(name).idx_local for name in ("tips_arm", "object", "goal")
        ]

    def _state(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._entity.get_qpos(envs_idx=env_ids)
        velocity = self._entity.get_dofs_velocity(envs_idx=env_ids)
        return position, velocity

    def _random(self, shape: tuple[int, int]) -> torch.Tensor:
        values = torch.rand(shape, dtype=gs.tc_float, device=self.device, generator=self._generator)
        return 2 * values - 1

    def _reset_state(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._initial_position.repeat(count, 1)
        center = self._object_spawn_center
        extent = self._object_spawn_extent
        noise = position.new_empty((count, 2)).uniform_(-1, 1, generator=self._generator)
        samples = center + extent * noise
        invalid = samples.square().sum(dim=-1) <= 0.17**2
        while invalid.any():
            noise.uniform_(-1, 1, generator=self._generator)
            samples = torch.where(invalid[:, None], center + extent * noise, samples)
            invalid = samples.square().sum(dim=-1) <= 0.17**2
        position[:, -4:-2] = samples
        velocity = self._random((count, 11)) * self.reset_noise_scale
        velocity[:, -4:] = 0
        return position, velocity

    def _observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read arm state and the positions of gripper, object, and goal."""
        links = self._entity.get_links_pos(self._task_links, envs_idx=env_ids)
        return self._observation(*self._state(env_ids), links)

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

    def _observation(
        self, position: torch.Tensor, velocity: torch.Tensor, links: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat((position[:, :7], velocity[:, :7], links.flatten(1)), dim=-1)

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the arm and score the gripper and object distances."""
        actions = prepare_actions(self, actions)
        force = actions.clamp(self.action_low, self.action_high) * self._motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")
        links = self._entity.get_links_pos(self._task_links)
        tip, obj, goal = links.unbind(dim=1)
        near = -0.5 * torch.linalg.vector_norm(obj - tip, dim=-1)
        distance = -torch.linalg.vector_norm(obj - goal, dim=-1)
        control = -0.1 * actions.square().sum(dim=-1)
        info = {"reward_near": near, "reward_dist": distance, "reward_ctrl": control}
        truncated = self._scene.sim.steps >= self.max_episode_steps
        observation = self._observation(*self._state(), links)
        terminated = torch.zeros_like(truncated)
        return GenesisStepResult(
            observation,
            near + distance + control,
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
