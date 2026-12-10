![Ten Genesis Control environments in motion](https://raw.githubusercontent.com/KirillHit/genesis_control/assets/videos/overview.gif)

# Genesis Control
GPU-accelerated reinforcement learning environments for control and robotics, featuring classic benchmarks and custom tasks built on Genesis World

## Quick start

### Native Torch API (recommended)

Install with `pip install genesis-control`. The native API keeps batched observations and actions as Torch tensors on the simulation device.

```python
import torch

from genesis_control import make

env = make("InvertedPendulum-v5", num_envs=8, render_mode="human")
spec = env.action_spec
actions = torch.empty((env.num_envs, *spec.shape), dtype=spec.dtype, device=env.device)
while True:
    actions.uniform_(spec.low, spec.high)
    obs, rewards, terminated, truncated, info = env.step(actions)
    # There is no autoreset. Pass the mask directly to avoid a CPU check.
    env.reset(terminated | truncated)
    # Read observations after the reset.
    obs = env.observe()
```

### Gymnasium API

Install the extra with `pip install "genesis-control[gymnasium]"` to use Genesis environments with Gymnasium-compatible libraries.

```python
import gymnasium as gym

env = gym.make_vec("genesis_control.gymnasium:Genesis/InvertedPendulum-v5", num_envs=8)
# Use env like any other Gymnasium vector environment.
```

For a single environment, pass the same ID to `gym.make()`.

### Simulation device and performance

Optionally, choose `gs.gpu` or `gs.cpu` before creating an environment. Performance mode can speed up long runs that reuse the same model and number of environments.

```python
import genesis as gs

gs.init(backend=gs.gpu, performance_mode=True, use_deterministic_algorithms=True)
```

In performance mode, GPU buffers persist after `env.close()`. Call `gs.destroy()`
when done with all scenes, then `gs.init()` before the next independent run.
