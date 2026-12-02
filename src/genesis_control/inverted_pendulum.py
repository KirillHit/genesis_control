"""Batched Genesis port of Gymnasium MuJoCo's InvertedPendulum-v5."""

import math
from importlib.resources import as_file, files

import genesis as gs
import torch


class InvertedPendulum:
    """Run a batch of pendulums on the device selected by the caller's `gs.init()`.

    Actions have shape (num_envs, 1) and range [-3, 3]. Observations have
    shape (num_envs, 4) and contain slider position, hinge angle, slider
    velocity, and hinge velocity. Floating-point outputs use Genesis precision.

    Reset before stepping. After a step, explicitly reset any finished
    environments before stepping again. The step returns their final observations.
    Pass `show_viewer=True` to watch the simulation in a Genesis window.
    `env_spacing` sets the visual separation along X and Y in meters.
    """

    action_dim = 1
    observation_dim = 4
    action_low = -3.0
    action_high = 3.0
    dt = 0.04

    def __init__(
        self,
        num_envs: int = 1,
        *,
        reset_noise_scale: float = 0.01,
        max_episode_steps: int = 1000,
        show_viewer: bool = False,
        env_spacing: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if not math.isfinite(reset_noise_scale) or reset_noise_scale < 0:
            raise ValueError("reset_noise_scale must be finite and nonnegative")

        self.num_envs = num_envs
        self.reset_noise_scale = reset_noise_scale
        self.max_episode_steps = max_episode_steps
        self._show_viewer = show_viewer
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                enable_collision=False,
                enable_mujoco_compatibility=True,
                integrator=gs.integrator.implicitfast,
            ),
            show_viewer=show_viewer,
        )
        asset = files("genesis_control").joinpath("assets", "inverted_pendulum.xml")
        with as_file(asset) as path:
            self._pendulum = self._scene.add_entity(
                gs.morphs.MJCF(file=str(path), default_armature=None)
            )
            self._scene.build(n_envs=num_envs, env_spacing=env_spacing)

        slider = self._pendulum.get_joint("slider")
        hinge = self._pendulum.get_joint("hinge")
        self._slider_dofs = slider.dofs_idx_local
        self._position_indices = slider.qs_idx_local + hinge.qs_idx_local
        self._velocity_indices = slider.dofs_idx_local + hinge.dofs_idx_local
        self.device = self._scene.sim.steps.device
        self._dtype = gs.tc_float
        self._generator = torch.Generator(device=self.device)
        self._generator.seed()

    def _observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        position = self._pendulum.get_qpos(self._position_indices, envs_idx=env_ids)
        velocity = self._pendulum.get_dofs_velocity(self._velocity_indices, envs_idx=env_ids)
        return torch.cat((position, velocity), dim=-1)

    def reset(
        self, env_ids: torch.Tensor | None = None, *, seed: int | None = None
    ) -> torch.Tensor:
        """Reset the given batch indices and return observations in that order.

        Pass a one-dimensional tensor of unique batch indices in [0, num_envs),
        or omit it to reset the entire batch. A seed restarts the task's reset RNG.
        """
        if env_ids is not None:
            if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("env_ids must be a one-dimensional integer tensor")
            env_ids = env_ids.to(device=self.device, dtype=gs.tc_int)

        if seed is not None:
            self._generator.manual_seed(seed)
        count = self.num_envs if env_ids is None else env_ids.numel()
        if count == 0:
            return torch.empty((0, self.observation_dim), dtype=self._dtype, device=self.device)

        self._scene.reset(envs_idx=env_ids)
        noise = torch.rand(
            (count, self.observation_dim),
            dtype=self._dtype,
            device=self.device,
            generator=self._generator,
        )
        noise = (2 * noise - 1) * self.reset_noise_scale
        self._pendulum.set_qpos(noise[:, :2].contiguous(), self._position_indices, envs_idx=env_ids)
        self._pendulum.set_dofs_velocity(
            noise[:, 2:].contiguous(), self._velocity_indices, envs_idx=env_ids
        )
        return self._observe(env_ids)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Advance the batch and return observation, reward, terminated, truncated, info."""
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"actions must have shape ({self.num_envs}, {self.action_dim})")
        if actions.device != self.device or not actions.is_floating_point():
            raise ValueError("actions must be floating-point tensors on the simulation device")

        # The MJCF's slide motor has gear 100. Genesis force control accepts newtons.
        command = actions.detach().to(dtype=self._dtype).clamp(self.action_low, self.action_high)
        force = command * 100.0
        self._pendulum.control_dofs_force(force, self._slider_dofs)
        self._scene.step(update_visualizer=self._show_viewer)

        observation = self._observe()
        terminated = ~torch.isfinite(observation).all(dim=1) | (observation[:, 1].abs() > 0.2)
        reward = (~terminated).to(observation.dtype)
        truncated = self._scene.sim.steps >= self.max_episode_steps
        return observation, reward, terminated, truncated, {"reward_survive": reward}

    def close(self) -> None:
        """Release this scene while leaving the caller's Genesis runtime active."""
        self._scene.destroy()
