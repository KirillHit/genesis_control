"""Genesis implementation of Swimmer-v5."""

import math
from typing import Literal

import genesis as gs
import torch
from genesis.constants import link_ref_frame
from genesis.utils.geom import quat_to_R, transform_quat_by_quat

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


class Swimmer(GenesisVecEnv):
    """Swim forward using two actuated joints and fluid drag."""

    observation_dim = 8
    frame_skip = 4
    physics_dt = 0.01
    dt = physics_dt * frame_skip

    # Parameters from the bundled MJCF model.
    fluid_viscosity = 0.1
    fluid_density = 4000.0

    action_low = -1.0
    action_high = 1.0

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.1,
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
            "swimmer.xml",
            env_spacing,
            dt=self.physics_dt,
            collision=False,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._init_model()

    def _init_model(self) -> None:
        motors = (("motor1_rot", 150.0), ("motor2_rot", 150.0))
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
        links = self._entity.links[1:]
        self._body_indices = [link.idx for link in links]
        self._body_masses = self._entity.get_links_mass()[1:]
        self._body_inertias = (
            self._entity.get_links_inertia()[1:].diagonal(dim1=-2, dim2=-1).contiguous()
        )
        self._inertial_quats = self._body_masses.new_tensor(
            [link.desc.inertial_quat.tolist() for link in links]
        )
        # MuJoCo approximates each segment as a box with the same inertia.
        box = (
            (
                6
                * (self._body_inertias.sum(dim=-1, keepdim=True) - 2 * self._body_inertias)
                / self._body_masses[:, None]
            )
            .clamp_min(0)
            .sqrt()
        )
        diameter = box.mean(dim=-1, keepdim=True)
        self._linear_viscosity = 3 * math.pi * self.fluid_viscosity * diameter
        self._angular_viscosity = math.pi * self.fluid_viscosity * diameter.pow(3)
        self._linear_drag = 0.5 * self.fluid_density * box.roll(1, -1) * box.roll(2, -1)
        self._angular_drag = (
            self.fluid_density * box * (box.roll(1, -1).pow(4) + box.roll(2, -1).pow(4)) / 64
        )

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
            "y_position": position[:, 1],
            "distance_from_origin": torch.linalg.vector_norm(position[:, :2], dim=-1),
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

    def _simulate(self) -> None:
        for i in range(self.frame_skip):
            self._apply_drag()
            self._scene.step(
                update_visualizer=self.render_mode == "human" and i == self.frame_skip - 1
            )

    def _observation(self, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        return torch.cat((position[:, 2:], velocity), dim=-1)

    def _apply_drag(self) -> None:
        solver = self._scene.sim.rigid_solver
        # Compatibility mode leaves link kinematics at the start of integration.
        solver.refresh_forward_kinematics(None)
        frame = self._orientations()
        inverse = frame.transpose(-1, -2)
        velocity = solver.get_links_vel(self._body_indices, ref=link_ref_frame.link_COM)
        angular = solver.get_links_ang(self._body_indices)
        local_velocity = (inverse @ velocity[..., None]).squeeze(-1)
        local_angular = (inverse @ angular[..., None]).squeeze(-1)
        force = -local_velocity * (
            self._linear_viscosity + self._linear_drag * local_velocity.abs()
        )
        torque = -local_angular * (
            self._angular_viscosity + self._angular_drag * local_angular.abs()
        )
        solver.apply_links_external_wrench(
            (frame @ force[..., None]).squeeze(-1),
            (frame @ torque[..., None]).squeeze(-1),
            self._body_indices,
            ref=link_ref_frame.link_COM,
        )

    def _orientations(self) -> torch.Tensor:
        """Read the orientations of the inertial frames."""
        quaternion = self._scene.sim.rigid_solver.get_links_quat(self._body_indices)
        return quat_to_R(transform_quat_by_quat(self._inertial_quats[None], quaternion))

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the robot and score its forward progress."""
        actions = prepare_actions(self, actions)
        before = self._entity.get_qpos((0, 1))
        force = actions.clamp(self.action_low, self.action_high) * self._motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        self._simulate()
        position, velocity = self._state()
        displacement = (position[:, :2] - before) / self.dt
        speed = displacement[:, 0]
        control = -1e-4 * actions.square().sum(dim=-1)
        info = {
            **self._position_info(position),
            "x_velocity": speed,
            "reward_forward": speed,
            "reward_ctrl": control,
        }
        info["y_velocity"] = displacement[:, 1]
        truncated = self._scene.sim.steps >= self.max_episode_steps * self.frame_skip
        observation = self._observation(position, velocity)
        terminated = torch.zeros_like(truncated)
        return GenesisStepResult(observation, speed + control, terminated, truncated, info)

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
