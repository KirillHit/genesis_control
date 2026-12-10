"""Build and reset the rigid scenes used by the MuJoCo benchmarks."""

from importlib.resources import as_file, files

import genesis as gs
import numpy as np
import torch
from genesis.engine.entities import RigidEntity

from genesis_control.genesis_env import GenesisVecEnv


def build_scene(  # noqa: PLR0913
    env: GenesisVecEnv,
    asset_name: str,
    env_spacing: tuple[float, float],
    *,
    dt: float,
    floor_z: float | None = None,
    floor_tile_size: float | None = None,
    substeps: int = 1,
    collision: bool = True,
    enable_neutral_collision: bool = False,
    enable_mujoco_compatibility: bool = True,
    integrator: gs.integrator = gs.integrator.implicitfast,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> tuple[gs.Scene, RigidEntity]:
    """Build a batch from one bundled MJCF model."""
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=substeps, gravity=gravity),
        rigid_options=gs.options.RigidOptions(
            enable_collision=collision,
            enable_neutral_collision=enable_neutral_collision,
            enable_mujoco_compatibility=enable_mujoco_compatibility,
            integrator=integrator,
        ),
        show_viewer=env.render_mode == "human",
    )
    asset = files("genesis_control.basic").joinpath("assets", asset_name)
    with as_file(asset) as path:
        entity = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=None))
        if floor_z is not None:
            _add_visual_floor(scene, z=floor_z, tile_size=floor_tile_size)
        scene.build(n_envs=env.num_envs, env_spacing=env_spacing)
    return scene, entity


def _add_visual_floor(
    scene: gs.Scene,
    *,
    z: float,
    tile_size: float | None,
) -> None:
    texture = None
    if tile_size is not None:
        rows = np.arange(64) // 32
        checker = ((rows[:, None] != rows) * 204).astype(np.uint8)
        texture = gs.textures.ImageTexture(image_array=np.repeat(checker[..., None], 3, axis=2))
    # The MJCF geom provides contacts. The native plane is drawn once for the batch.
    scene.add_entity(
        gs.morphs.Plane(
            pos=(0.0, 0.0, z),
            tile_size=(tile_size or 1.0,) * 2,
            collision=False,
        ),
        surface=gs.surfaces.Default(
            color=(0.5, 0.5, 0.5, 1.0) if texture is None else None, diffuse_texture=texture
        ),
    )


def reset_rigid_state(
    scene: gs.Scene,
    entity: RigidEntity,
    position: torch.Tensor,
    velocity: torch.Tensor,
    selection: torch.Tensor | None,
) -> None:
    """Write initial state and clear step counters for a mask or integer indices."""
    # set_qpos also resets the solver's warm start for the selected environments.
    entity.set_qpos(position, envs_idx=selection)
    entity.set_dofs_velocity(velocity, envs_idx=selection)
    if selection is None:
        scene.sim.steps.zero_()
    elif selection.dtype == torch.bool:
        scene.sim.steps.masked_fill_(selection, 0)
    else:
        scene.sim.steps.index_fill_(0, selection.long(), 0)
    if scene.viewer is not None:
        scene.visualizer.update()
