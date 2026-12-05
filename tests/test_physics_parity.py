"""Compare the one-step joint response to a small action with MuJoCo."""

from contextlib import closing

import genesis as gs
import gymnasium as gym
import mujoco
import numpy as np
import pytest
import torch

from genesis_control import make
from genesis_control.basic.helpers.scene import reset_rigid_state
from genesis_control.factory import ENVIRONMENTS

# Smoke-test budget for the velocity response, relative to its magnitude in MuJoCo.
MAX_RELATIVE_ERROR = 0.10
MIN_RESPONSE = 1e-6


@pytest.mark.usefixtures("_genesis_cpu")
@pytest.mark.parametrize("env_id", tuple(ENVIRONMENTS))
def test_joint_velocity_response(env_id: str) -> None:
    """Compare passive and actuated steps from the same nominal pose."""
    with closing(gym.make(env_id)) as reference, closing(make(env_id, num_envs=2)) as env:
        sim = reference.unwrapped
        assert env.dt == pytest.approx(sim.dt)
        entity = env._entity  # noqa: SLF001
        position = entity.get_qpos()[0].numpy().astype(np.float64)
        velocity = np.zeros(sim.model.nv)
        actions = np.stack(
            (np.zeros_like(reference.action_space.high), 0.05 * reference.action_space.high)
        )

        reference_velocities = []
        for action in actions:
            mujoco.mj_resetData(sim.model, sim.data)
            sim.set_state(position, velocity)
            sim.do_simulation(action, sim.frame_skip)
            reference_velocities.append(sim.data.qvel.copy())

        env.reset(seed=0)
        reset_rigid_state(
            env._scene,  # noqa: SLF001
            entity,
            torch.tensor(np.stack((position, position)), dtype=gs.tc_float),
            torch.zeros((2, sim.model.nv), dtype=gs.tc_float),
            None,
        )
        env.step(torch.as_tensor(actions, dtype=gs.tc_float))
        passive, actuated = entity.get_dofs_velocity().numpy()

        # Compare the actuated joints in their native units, excluding free-base motion.
        assert np.all(sim.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        joint_ids = sim.model.actuator_trnid[:, 0]
        dofs = sim.model.jnt_dofadr[joint_ids]
        expected = (reference_velocities[1] - reference_velocities[0])[dofs]
        actual = (actuated - passive)[dofs]
        scale = np.linalg.norm(expected)
        assert scale > MIN_RESPONSE, f"{env_id}: reference action barely affects joint velocities"
        error = np.linalg.norm(actual - expected) / scale
        assert error <= MAX_RELATIVE_ERROR, (
            f"{env_id}: velocity response differs by {error:.1%} (limit {MAX_RELATIVE_ERROR:.0%})"
        )
