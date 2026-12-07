# genesis_control
GPU-accelerated reinforcement learning environments for control and robotics, featuring classic benchmarks and custom tasks built on Genesis World

## Quick start

### Native Torch API (recommended)

Install with `pip install genesis-control`. The native API keeps batched observations and actions as Torch tensors on the simulation device.

```python
import genesis as gs
import torch

from genesis_control import make

gs.init(backend=gs.gpu)
env = make("InvertedPendulum-v5", num_envs=8)
env.reset()
obs = env.observe()
actions = torch.zeros(
    (env.num_envs, *env.action_spec.shape),
    dtype=env.action_spec.dtype,
    device=env.device,
)
obs, rewards, terminated, truncated, info = env.step(actions)
env.close()
```

### Gymnasium API

Install the extra with `pip install "genesis-control[gymnasium]"` to use Genesis environments with Gymnasium-compatible libraries.

```python
import gymnasium as gym

env = gym.make_vec("genesis_control.gymnasium:Genesis/InvertedPendulum-v5", num_envs=8)
obs, info = env.reset()
obs, rewards, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

For a single environment, pass the same ID to `gym.make()`.

## Simulation device and performance

Optionally, choose `gs.gpu` or `gs.cpu` before creating an environment. Performance mode can speed up long runs that reuse the same model and number of environments.

```python
import genesis as gs

gs.init(backend=gs.gpu, performance_mode=True, use_deterministic_algorithms=True)
```

In performance mode, GPU buffers persist after `env.close()`. Call `gs.destroy()`
when done with all scenes, then `gs.init()` before the next independent run.
