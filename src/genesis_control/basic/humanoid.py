"""Genesis implementation of Humanoid-v5."""

from typing import Literal

import genesis as gs
import torch

from genesis_control.basic.helpers.humanoid_model import HumanoidModel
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


class Humanoid(GenesisVecEnv):
    """Walk forward and keep the torso upright."""

    observation_dim = 348
    substeps = 5
    dt = 0.003 * substeps
    healthy_z_range = (1.0, 2.0)

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.01,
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
            "humanoid.xml",
            env_spacing,
            dt=self.dt,
            substeps=self.substeps,
        )
        self.device = self._scene.sim.steps.device
        self.observation_spec = GenesisTensorSpec((self.observation_dim,), gs.tc_float)
        self._model = HumanoidModel(self._scene, self._entity)
        self.action_spec = self._model.action_spec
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

    def _state_info(
        self, position: torch.Tensor, velocity: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {
            "x_position": position[:, 0],
            "y_position": position[:, 1],
            "distance_from_origin": torch.linalg.vector_norm(position[:, :2], dim=-1),
            **self._model.tendon_info(position, velocity),
        }

    def _observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read state, spatial inertia, spatial velocity, and forces."""
        position, velocity = self._state(env_ids)
        centers = self._model.centers(env_ids)
        offset = centers - self._model.center(centers)[:, None, :]
        return self._model.observation(position, velocity, offset, env_ids)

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
        self._model.reset_forces(env_ids)
        return GenesisResetResult(self._observe(env_ids), self._state_info(position, velocity))

    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the humanoid and score forward progress and stability."""
        actions = prepare_actions(self, actions)
        before = self._model.center(self._model.centers())
        force = self._model.control(actions)
        self._scene.step(update_visualizer=self.render_mode == "human")
        centers = self._model.centers()
        center = self._model.center(centers)
        self._model.sample_forces(force, center)
        speed = (center - before) / self.dt
        position, velocity = self._state()
        low, high = self.healthy_z_range
        healthy = (position[:, 2] > low) & (position[:, 2] < high)
        survive = 5 * healthy.to(speed.dtype)
        forward = 1.25 * speed[:, 0]
        control = -0.1 * actions.square().sum(dim=-1)
        contact = self._model.contact_penalty()
        info = {
            **self._state_info(position, velocity),
            "x_velocity": speed[:, 0],
            "y_velocity": speed[:, 1],
            "reward_survive": survive,
            "reward_forward": forward,
            "reward_ctrl": control,
            "reward_contact": contact,
        }
        truncated = self._scene.sim.steps >= self.max_episode_steps
        return GenesisStepResult(
            self._model.observation(position, velocity, centers - center[:, None, :]),
            survive + forward + control + contact,
            ~healthy,
            truncated,
            info,
        )

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
