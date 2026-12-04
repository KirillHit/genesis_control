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


class GenesisResetResult(NamedTuple):
    """Initial observations and batched info follow the order of the reset indices."""

    observation: torch.Tensor
    info: dict[str, torch.Tensor]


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
    def observe(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Read current observations for the full batch or the selected environments."""

    @abstractmethod
    def reset(
        self, env_ids: torch.Tensor | None = None, *, seed: int | None = None
    ) -> GenesisResetResult:
        """Reset the full batch or the environments selected by `env_ids`.

        Pass unique indices in `[0, num_envs)` in a one-dimensional integer
        tensor, ordered as they should appear in the result.
        """

    @abstractmethod
    def step(self, actions: torch.Tensor) -> GenesisStepResult:
        """Advance the batch by one step, leaving finished environments for explicit reset."""

    @abstractmethod
    def close(self) -> None:
        """Release resources owned by the environment."""
