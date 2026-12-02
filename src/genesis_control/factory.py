"""Create built-in environments by ID."""

from .basic import InvertedPendulum
from .genesis_env import GenesisVecEnv

_ENVIRONMENTS: dict[str, type[GenesisVecEnv]] = {"InvertedPendulum-v5": InvertedPendulum}


def make(env_id: str, **kwargs: object) -> GenesisVecEnv:
    """Create a built-in environment by ID."""
    try:
        env_class = _ENVIRONMENTS[env_id]
    except KeyError:
        available = ", ".join(_ENVIRONMENTS)
        raise ValueError(f"Unknown environment {env_id!r}. Available: {available}") from None
    return env_class(**kwargs)
