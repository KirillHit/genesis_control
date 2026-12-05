"""Model and observation code shared by the two Humanoid tasks."""

from math import radians

import genesis as gs
import torch
from genesis.constants import link_ref_frame
from genesis.engine.entities import RigidEntity
from genesis.utils.geom import quat_to_R, transform_quat_by_quat

from genesis_control.basic.helpers.contacts import contact_body_rows, sample_contact_wrenches
from genesis_control.genesis_env import GenesisTensorSpec

_MOTORS = (
    ("abdomen_y", 100.0),
    ("abdomen_z", 100.0),
    ("abdomen_x", 100.0),
    ("right_hip_x", 100.0),
    ("right_hip_z", 100.0),
    ("right_hip_y", 300.0),
    ("right_knee", 200.0),
    ("left_hip_x", 100.0),
    ("left_hip_z", 100.0),
    ("left_hip_y", 300.0),
    ("left_knee", 200.0),
    ("right_shoulder1", 25.0),
    ("right_shoulder2", 25.0),
    ("right_elbow", 25.0),
    ("left_shoulder1", 25.0),
    ("left_shoulder2", 25.0),
    ("left_elbow", 25.0),
)

_TENDON_JOINTS = (("left_hip_y", "left_knee"), ("right_hip_y", "right_knee"))


class HumanoidModel:
    """Map actuators and assemble body-space observations for one Humanoid batch."""

    def __init__(self, scene: gs.Scene, entity: RigidEntity) -> None:
        """Bind the shared model layout to the imported task asset."""
        self._entity = entity
        self._solver = scene.sim.rigid_solver
        device = scene.sim.steps.device
        links = entity.links[1:]
        self._body_indices = [link.idx for link in links]
        self._body_rows = contact_body_rows(self._body_indices, device)
        self._body_masses = entity.get_links_mass()[1:]
        self._total_mass = self._body_masses.sum()
        self._body_inertias = entity.get_links_inertia()[1:].diagonal(dim1=-2, dim2=-1).contiguous()
        self._inertial_quats = self._body_masses.new_tensor(
            [link.desc.inertial_quat.tolist() for link in links]
        )
        self._identity = torch.eye(3, dtype=gs.tc_float, device=device)
        self._contact_wrench = self._body_masses.new_zeros(
            (scene.n_envs, len(self._body_indices), 6)
        )
        self._actuator_force = self._body_masses.new_zeros((scene.n_envs, entity.n_dofs - 6))
        self._motor_dofs = [entity.get_joint(name).dofs_idx_local[0] for name, _ in _MOTORS]
        self._motor_gear = self._body_masses.new_tensor([gear for _, gear in _MOTORS])
        self._actuator_order = [idx - 6 for idx in self._motor_dofs]
        self.action_spec = GenesisTensorSpec((len(_MOTORS),), gs.tc_float, -0.4, 0.4)
        hips = [entity.get_joint(hip) for hip, _ in _TENDON_JOINTS]
        knees = [entity.get_joint(knee) for _, knee in _TENDON_JOINTS]
        self._hip_qpos = [joint.qs_idx_local[0] for joint in hips]
        self._knee_qpos = [joint.qs_idx_local[0] for joint in knees]
        self._hip_dofs = [joint.dofs_idx_local[0] for joint in hips]
        self._knee_dofs = [joint.dofs_idx_local[0] for joint in knees]

    def initialize_pose(self) -> torch.Tensor:
        """Set both knees within their limits and return the reset pose."""
        position = self._entity.get_qpos()
        position[:, self._knee_qpos] = radians(-5.0)
        self._entity.set_qpos(position)
        return position[0].clone()

    def control(self, actions: torch.Tensor) -> torch.Tensor:
        """Limit the command and apply actuator forces in MJCF motor order."""
        force = actions.clamp(self.action_spec.low, self.action_spec.high) * self._motor_gear
        self._entity.control_dofs_force(force, self._motor_dofs)
        return force

    def sample_forces(self, actuator_force: torch.Tensor, center: torch.Tensor) -> None:
        """Save the forces from the completed step for observations and rewards."""
        self._actuator_force[:, self._actuator_order] = actuator_force
        sample_contact_wrenches(self._entity, self._body_rows, center, self._contact_wrench)

    def reset_forces(self, env_ids: torch.Tensor | None) -> None:
        """Clear cached forces on the reset rows."""
        if env_ids is None:
            self._contact_wrench.zero_()
            self._actuator_force.zero_()
        else:
            self._contact_wrench[env_ids] = 0
            self._actuator_force[env_ids] = 0

    def contact_penalty(self) -> torch.Tensor:
        """Calculate the capped impact penalty used by both tasks."""
        return -(5e-7 * self._contact_wrench.square().sum(dim=(1, 2))).clamp(max=10)

    def tendon_info(
        self, position: torch.Tensor, velocity: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Read the fixed left and right hip-knee tendon coordinates."""
        return {
            "tendon_length": position[:, self._knee_qpos] - position[:, self._hip_qpos],
            "tendon_velocity": velocity[:, self._knee_dofs] - velocity[:, self._hip_dofs],
        }

    def centers(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read the centers of mass of the selected bodies."""
        return self._solver.get_links_pos(self._body_indices, env_ids, ref=link_ref_frame.link_COM)

    def center(self, centers: torch.Tensor) -> torch.Tensor:
        """Calculate the robot center of mass."""
        return (centers * self._body_masses[:, None]).sum(dim=1) / self._total_mass

    def _orientations(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read the orientations of the inertial frames."""
        quaternion = self._solver.get_links_quat(self._body_indices, env_ids)
        return quat_to_R(transform_quat_by_quat(self._inertial_quats[None], quaternion))

    def _spatial_inertia(self, offset: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        mass = self._body_masses[None, :, None]
        inertia = (frame * self._body_inertias[None, :, None, :]) @ frame.transpose(-1, -2)
        shift = offset.square().sum(dim=-1)[..., None, None] * self._identity
        shift = shift - offset[..., :, None] * offset[..., None, :]
        matrix = inertia + mass[..., None] * shift
        terms = matrix[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        return torch.cat((terms, mass * offset, mass.expand_as(offset)[..., :1]), dim=-1)

    def _spatial_velocity(self, offset: torch.Tensor, env_ids: torch.Tensor | None) -> torch.Tensor:
        angular = self._solver.get_links_ang(self._body_indices, env_ids)
        linear = self._solver.get_links_vel(
            self._body_indices, env_ids, ref=link_ref_frame.link_COM
        )
        return torch.cat((angular, linear - torch.cross(angular, offset, dim=-1)), dim=-1)

    def observation(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        offset: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble the Gymnasium observation from joint and body-space quantities."""
        inertia = self._spatial_inertia(offset, self._orientations(env_ids))
        spatial_velocity = self._spatial_velocity(offset, env_ids)
        actuator = self._actuator_force if env_ids is None else self._actuator_force[env_ids]
        contact = self._contact_wrench if env_ids is None else self._contact_wrench[env_ids]
        return torch.cat(
            (
                position[:, 2:],
                velocity,
                inertia.flatten(1),
                spatial_velocity.flatten(1),
                actuator,
                contact.flatten(1),
            ),
            dim=-1,
        )
