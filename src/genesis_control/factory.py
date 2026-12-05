"""Create built-in environments by ID."""

from genesis_control import basic
from genesis_control.genesis_env import GenesisVecEnv

ENVIRONMENTS: dict[str, type[GenesisVecEnv]] = {
    "Ant-v5": basic.Ant,
    "HalfCheetah-v5": basic.HalfCheetah,
    "Hopper-v5": basic.Hopper,
    "Humanoid-v5": basic.Humanoid,
    "HumanoidStandup-v5": basic.HumanoidStandup,
    "InvertedDoublePendulum-v5": basic.InvertedDoublePendulum,
    "InvertedPendulum-v5": basic.InvertedPendulum,
    "Pusher-v5": basic.Pusher,
    "Reacher-v5": basic.Reacher,
    "Swimmer-v5": basic.Swimmer,
    "Walker2d-v5": basic.Walker2d,
}


def make(env_id: str, **kwargs: object) -> GenesisVecEnv:
    """Create a built-in environment by ID."""
    try:
        env_class = ENVIRONMENTS[env_id]
    except KeyError:
        available = ", ".join(ENVIRONMENTS)
        raise ValueError(f"Unknown environment {env_id!r}. Available: {available}") from None
    return env_class(**kwargs)
