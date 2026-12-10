![Ten Genesis Control environments in motion](https://raw.githubusercontent.com/KirillHit/genesis_control/assets/videos/overview.gif)

# Genesis Control

[![PyPI version](https://img.shields.io/pypi/v/genesis-control)](https://pypi.org/project/genesis-control/)
[![Tests](https://github.com/KirillHit/genesis_control/actions/workflows/test.yml/badge.svg?branch=main&event=push)](https://github.com/KirillHit/genesis_control/actions/workflows/test.yml?query=branch%3Amain+event%3Apush)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/genesis-control/#metadata)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](https://github.com/KirillHit/genesis_control/blob/main/LICENSE)

GPU-accelerated environments for reinforcement learning research in control and robotics, built on [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world). The suite includes standard MuJoCo control benchmarks ported from [Gymnasium](https://gymnasium.farama.org/environments/mujoco/). Run many environments in parallel on a GPU to collect more experience in less time and iterate faster on experiments.

## Performance

The [throughput benchmark](benchmarks/throughput.py) measures environment transitions per second. The chart compares Genesis (blue) and Isaac Lab with Newton (green) on GPU against synchronous MuJoCo on CPU. Each line shows the median throughput ratio across Ant, Humanoid, and InvertedPendulum at matched batch sizes.

```mermaid
---
config:
  xyChart:
    height: 400
  themeVariables:
    xyChart:
      plotColorPalette: "#2563eb, #16a34a"
---
xychart-beta
    title "Rollout throughput relative to MuJoCo"
    x-axis "Parallel environments" [1, 16, 32, 64, 128, 256, 512, 1024, 2024, 4096]
    y-axis "Median throughput relative to MuJoCo (x)" 0 --> 120
    line [0.07, 0.91, 1.79, 3.51, 6.84, 13.41, 25.37, 43.86, 62.72, 109.24]
    line [0.08, 0.90, 1.56, 2.80, 5.07, 9.02, 16.29, 27.30, 39.70, 57.72]
```

At 4,096 environments, median throughput was **109×** MuJoCo for Genesis and **58×** for Isaac Lab. Genesis led on Humanoid and InvertedPendulum, while Isaac Lab led on Ant. Across all 11 tasks, MuJoCo led with one environment and Genesis led at every measured batch size from 128 onward. See the [full results](benchmarks/results/throughput.md) for per-task throughput and GPU memory usage.

## Training with RSL-RL

Coming soon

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

## Available environments

Use the IDs below with `genesis_control.make()`. For Gymnasium, replace the ID in the Quick start example after `genesis_control.gymnasium:Genesis/`.

### Ported Gymnasium MuJoCo environments

See the [Gymnasium MuJoCo documentation](https://gymnasium.farama.org/environments/mujoco/) for the original environments.

| Environment ID | Task |
| --- | --- |
| `Ant-v5` | Move a quadruped forward |
| `HalfCheetah-v5` | Run forward with a planar cheetah |
| `Hopper-v5` | Hop forward on one leg |
| `Humanoid-v5` | Walk forward while staying upright |
| `HumanoidStandup-v5` | Raise a humanoid from the ground |
| `InvertedDoublePendulum-v5` | Balance a double pendulum upright on a cart |
| `InvertedPendulum-v5` | Balance a pole upright on a cart |
| `Pusher-v5` | Push an object to a target with a robot arm |
| `Reacher-v5` | Move a robot arm's tip to a target |
| `Swimmer-v5` | Propel a three-link swimmer forward |
| `Walker2d-v5` | Walk forward with a planar biped |

## Acknowledgments

[Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world) · [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
