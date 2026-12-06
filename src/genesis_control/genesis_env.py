"""Base Torch interface for vectorized Genesis environments."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True, slots=True)
class GenesisTensorSpec:
    """Shape, dtype, and optional bounds for one environment."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    low: float | torch.Tensor | None = None
    high: float | torch.Tensor | None = None


class GenesisStepResult(NamedTuple):
    """Torch outputs of one step across the batch."""

    observation: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict[str, torch.Tensor]


class GenesisVecEnv(ABC):
    """A Torch environment whose tensors have a leading batch dimension."""

    num_envs: int
    device: torch.device
    render_mode: str | None
    observation_spec: GenesisTensorSpec
    action_spec: GenesisTensorSpec

    @abstractmethod
    def observe(self) -> torch.Tensor:
        """Read current observations for the full batch."""

    @abstractmethod
    def reset(self, mask: torch.Tensor | None = None, *, seed: int | None = None) -> None:
        """Reset the full batch or the rows marked by a boolean mask."""

    @abstractmethod
    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the batch by one step, leaving finished environments for explicit reset."""

    @abstractmethod
    def close(self) -> None:
        """Release resources owned by the environment."""
