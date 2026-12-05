"""Genesis implementation of Ant-v5."""

from typing import Literal

import genesis as gs
import torch
from genesis.constants import link_ref_frame

from genesis_control.basic.helpers.contacts import contact_body_rows, sample_contact_wrenches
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


class Ant(GenesisVecEnv):
    """Walk forward with a four-legged robot."""

    observation_dim = 105
    substeps = 5
    dt = 0.01 * substeps
    healthy_z_range = (0.2, 1.0)

    # Reset pose specified by the init_qpos field in ant.xml.
    initial_qpos = (0.0, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0)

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
            "ant.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._init_model()

    def _init_model(self) -> None:
        motors = (
            ("hip_4", 150.0),
            ("ankle_4", 150.0),
            ("hip_1", 150.0),
            ("ankle_1", 150.0),
            ("hip_2", 150.0),
            ("ankle_2", 150.0),
            ("hip_3", 150.0),
            ("ankle_3", 150.0),
        )
        motor_dofs = [self._entity.get_joint(name).dofs_idx_local[0] for name, _ in motors]
        self._motor_dofs = range(min(motor_dofs), max(motor_dofs) + 1)
        # Keep the MJCF action order at the API boundary and write forces in DOF order.
        self._motor_order = torch.tensor(
            sorted(range(len(motors)), key=motor_dofs.__getitem__), device=self.device
        )
        self._motor_gear = torch.tensor(
            [gear for _, gear in motors], dtype=gs.tc_float, device=self.device
        )
        self.action_spec = GenesisTensorSpec(
            (len(motors),), gs.tc_float, self.action_low, self.action_high
        )
        self._initial_position = torch.tensor(
            self.initial_qpos, dtype=gs.tc_float, device=self.device
        )
        self._entity.set_qpos(self._initial_position.repeat(self.num_envs, 1))
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()
        self._body_indices = [link.idx for link in self._entity.links[1:]]
        self._body_rows = contact_body_rows(self._body_indices, self.device)
        self._body_masses = self._entity.get_links_mass()[1:]
        self._contact_wrench = self._initial_position.new_zeros(
            (self.num_envs, len(self._body_indices), 6)
        )
        self._torso = self._entity.get_link("torso")

    def _state(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._entity.get_qpos(envs_idx=env_ids)
        velocity = self._entity.get_dofs_velocity(envs_idx=env_ids)
        return position, velocity

    def _random(self, shape: tuple[int, int]) -> torch.Tensor:
        values = torch.rand(shape, dtype=gs.tc_float, device=self.device, generator=self._generator)
        return 2 * values - 1

    def _reset_state(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        position = self._initial_position + self.reset_noise_scale * self._random(
            (count, self._entity.n_qs)
        )
        velocity = self.reset_noise_scale * torch.randn(
            (count, self._entity.n_dofs),
            dtype=gs.tc_float,
            device=self.device,
            generator=self._generator,
        )
        return position, velocity

    def _position_info(self, position: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "x_position": position[:, 0],
            "y_position": position[:, 1],
            "distance_from_origin": torch.linalg.vector_norm(position[:, :2], dim=-1),
        }

    def _observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read robot state and the clipped external contact wrench per body."""
        position, velocity = self._state(env_ids)
        wrench = self._contact_wrench if env_ids is None else self._contact_wrench[env_ids]
        return self._observation(position, velocity, wrench.clamp(-1, 1))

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
        if env_ids is None:
            self._contact_wrench.zero_()
        else:
            self._contact_wrench[env_ids] = 0
        return GenesisResetResult(self._observe(env_ids), self._position_info(position))

    def _observation(
        self, position: torch.Tensor, velocity: torch.Tensor, clipped_wrench: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat((position[:, 2:], velocity, clipped_wrench.flatten(1)), dim=-1)

    def _centers(self) -> torch.Tensor:
        """Read the centers of mass of the robot's bodies."""
        return self._scene.sim.rigid_solver.get_links_pos(
            self._body_indices, ref=link_ref_frame.link_COM
        )

    def _center(self, centers: torch.Tensor) -> torch.Tensor:
        """Calculate the robot center of mass."""
        return (centers * self._body_masses[:, None]).sum(dim=1) / self._body_masses.sum()

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the robot and score forward progress."""
        actions = prepare_actions(self, actions)
        before = self._torso.get_pos()[:, :2]
        force = actions.clamp(self.action_low, self.action_high) * self._motor_gear
        self._entity.control_dofs_force(force[:, self._motor_order], self._motor_dofs)
        self._scene.step(update_visualizer=self.render_mode == "human")
        speed = (self._torso.get_pos()[:, :2] - before) / self.dt
        center = self._center(self._centers())
        sample_contact_wrenches(self._entity, self._body_rows, center, self._contact_wrench)
        clipped_wrench = self._contact_wrench.clamp(-1, 1)
        position, velocity = self._state()
        stable = torch.isfinite(position).all(dim=-1) & torch.isfinite(velocity).all(dim=-1)
        low, high = self.healthy_z_range
        healthy = stable & (position[:, 2] >= low) & (position[:, 2] <= high)
        survive = healthy.to(speed.dtype)
        control = -0.5 * actions.square().sum(dim=-1)
        contact = -5e-4 * clipped_wrench.square().sum(dim=(1, 2))
        info = {
            **self._position_info(position),
            "x_velocity": speed[:, 0],
            "y_velocity": speed[:, 1],
            "reward_forward": speed[:, 0],
            "reward_survive": survive,
            "reward_ctrl": control,
            "reward_contact": contact,
        }
        obs = self._observation(position, velocity, clipped_wrench)
        truncated = self._scene.sim.steps >= self.max_episode_steps
        return GenesisStepResult(
            obs,
            speed[:, 0] + survive + control + contact,
            ~healthy,
            truncated,
            info,
        )

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
