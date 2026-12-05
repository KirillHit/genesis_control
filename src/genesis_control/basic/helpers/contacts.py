"""Assemble per-body contact wrenches for the MuJoCo benchmarks."""

import torch
from genesis.engine.entities import RigidEntity


def contact_body_rows(link_indices: list[int], device: torch.device) -> torch.Tensor:
    """Map global link indices to observation rows, with -1 for excluded links."""
    rows = torch.full((max(link_indices) + 1,), -1, dtype=torch.long, device=device)
    rows[link_indices] = torch.arange(len(link_indices), device=device)
    return rows


def sample_contact_wrenches(
    entity: RigidEntity, body_rows: torch.Tensor, center: torch.Tensor, out: torch.Tensor
) -> None:
    """Fill rows with moment about the shared center followed by contact force."""
    contacts = entity.get_contacts(is_padded=True)
    out.zero_()
    if contacts is None or contacts["force_a"] is None:
        return

    valid_contacts = contacts["valid_mask"]
    arms = contacts["position"] - center[:, None, :]
    for side in ("a", "b"):
        # Both sides of a real contact belong to the same MJCF entity.
        links = torch.where(valid_contacts, contacts[f"link_{side}"], 0)
        indices = body_rows[links.long()]
        valid = valid_contacts & (indices >= 0)
        force = contacts[f"force_{side}"]
        wrench = torch.cat((torch.cross(arms, force, dim=-1), force), dim=-1)
        wrench = torch.where(valid[..., None], wrench, 0)
        out.scatter_add_(1, indices.clamp_min(0)[..., None].expand_as(wrench), wrench)
