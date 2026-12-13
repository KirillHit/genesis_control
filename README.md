![Ten Genesis Control environments in motion](https://raw.githubusercontent.com/KirillHit/genesis_control/assets/videos/overview.gif)

# Genesis Control

[![PyPI version](https://img.shields.io/pypi/v/genesis-control)](https://pypi.org/project/genesis-control/)
[![Tests](https://github.com/KirillHit/genesis_control/actions/workflows/test.yml/badge.svg?branch=main&event=push)](https://github.com/KirillHit/genesis_control/actions/workflows/test.yml?query=branch%3Amain+event%3Apush)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/genesis-control/#metadata)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](https://github.com/KirillHit/genesis_control/blob/main/LICENSE)

GPU-accelerated environments for reinforcement learning research in control and robotics, built on [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world). The suite includes standard MuJoCo control benchmarks ported from [Gymnasium](https://gymnasium.farama.org/environments/mujoco/). Run many environments in parallel on a GPU to collect more experience in less time and iterate faster on experiments.

<details>
<summary><strong>Performance</strong></summary>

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

</details>

<details>
<summary><strong>Training with RSL-RL</strong></summary>

The [RSL-RL training benchmark](benchmarks/train_rsl.py) trains PPO and SAC on
all 11 Gymnasium MuJoCo tasks ported to Genesis Control. The PPO curves below show mean episode reward across five seeds
at matched numbers of `env.step` calls.

> **Note:** Trained policies are specific to their simulator and should be
> retrained when switching between MuJoCo and Genesis. Differences in physics
> affect episode rewards, so reward comparisons are meaningful within each simulator.

<table width="100%">
<tr>
<td colspan="2">

**Blue**&nbsp;·&nbsp;MuJoCo&nbsp;×&nbsp;32&nbsp;&nbsp;&nbsp;**Orange**&nbsp;·&nbsp;Genesis&nbsp;×&nbsp;32&nbsp;&nbsp;&nbsp;**Green**&nbsp;·&nbsp;Genesis&nbsp;×&nbsp;1,024

</td>
</tr>
<tr>
<td width="50%">

```mermaid
---
config: {"xyChart": {"width": 500, "height": 300, "xAxis": {"labelFontSize": 9}}, "themeVariables": {"xyChart": {"plotColorPalette": "#1d70b8, #d97706, #16835d"}}}
---
xychart-beta
    title "Ant-v5"
    x-axis "env.step calls (thousands)" [0.032, 15, 30, 45.1, 60.1, 75.1, 90.1, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300]
    y-axis "Mean episode reward"
    line [949.45, -5.73, -0.64, 3.90, 8.81, 14.13, 17.42, 42.37, 145.13, 187.04, 339.98, 481.12, 665.90, 727.37, 981.99, 1322.06, 1477.30, 1284.57, 1348.54, 1587.83, 1643.30]
    line [830.77, -8.58, -4.74, -3.39, -0.96, 1.16, 1.94, 6.60, 6.79, 11.13, 0.11, 24.08, 105.16, 114.55, 253.88, 233.78, 351.71, 526.50, 659.78, 833.17, 989.10]
    line [924.35, 2295.20, 3715.89, 4236.00, 4275.37, 4302.62, 4392.23, 4063.95, 4040.36, 3818.55, 3761.56, 3486.65, 3553.57, 3563.49, 3444.10, 3222.14, 3374.83, 3121.86, 3331.25, 3436.10, 3473.65]
```

</td>
<td width="50%">

```mermaid
---
config: {"xyChart": {"width": 500, "height": 300, "xAxis": {"labelFontSize": 9}}, "themeVariables": {"xyChart": {"plotColorPalette": "#1d70b8, #d97706, #16835d"}}}
---
xychart-beta
    title "Humanoid-v5"
    x-axis "env.step calls (thousands)" [0.032, 5.06, 10.1, 15.1, 20.1, 25.2, 30.2, 35.2, 40.2, 45.2, 50.3, 55.3, 60.3, 65.3, 70.4, 75.4, 80.4, 85.4, 90.5, 95.5, 100]
    y-axis "Mean episode reward"
    line [132.40, 389.32, 459.31, 527.64, 649.37, 855.69, 971.56, 1284.12, 1694.01, 2707.26, 2624.59, 3120.64, 3563.12, 4256.72, 4056.64, 4409.99, 4766.09, 4307.83, 4127.47, 4067.75, 4322.14]
    line [156.46, 390.39, 508.64, 527.46, 541.65, 617.40, 616.62, 818.33, 830.57, 960.31, 971.74, 1025.41, 1402.09, 1477.05, 1587.36, 1994.80, 2166.51, 2450.46, 2953.32, 2839.58, 2959.34]
    line [170.49, 1084.51, 6043.80, 7743.55, 8921.72, 9458.59, 9426.86, 10035.41, 9890.27, 10181.88, 10407.19, 10636.69, 10760.56, 10562.24, 10860.06, 10593.66, 11134.87, 11129.91, 11370.87, 11262.55, 11084.31]
```

</td>
</tr>
<tr>
<td width="50%">

```mermaid
---
config: {"xyChart": {"width": 500, "height": 300, "xAxis": {"labelFontSize": 9}}, "themeVariables": {"xyChart": {"plotColorPalette": "#1d70b8, #d97706, #16835d"}}}
---
xychart-beta
    title "HalfCheetah-v5"
    x-axis "env.step calls (thousands)" [0.032, 7.55, 15.1, 22.6, 30.1, 37.6, 45.2, 52.7, 60.2, 67.7, 75.2, 82.8, 90.3, 97.8, 105, 113, 120, 128, 135, 143, 150]
    y-axis "Mean episode reward"
    line [-2.15, 839.66, 1399.39, 1938.22, 2550.42, 2460.11, 2481.42, 2732.47, 2477.05, 2533.29, 2814.46, 2783.01, 2801.94, 2841.63, 3067.21, 2858.33, 2846.64, 2946.06, 2869.89, 2983.30, 2937.70]
    line [-2.20, 789.50, 1329.22, 1675.47, 1884.05, 2131.20, 2071.24, 2241.20, 2037.49, 2162.29, 2114.75, 2355.17, 2424.61, 2439.97, 2304.19, 2342.54, 2484.16, 2750.67, 2750.45, 2740.94, 2770.03]
    line [-1.67, 3120.74, 5309.91, 6188.93, 6893.01, 6641.18, 7512.30, 7797.63, 8108.31, 8426.19, 8334.54, 8694.42, 8983.40, 9094.78, 9151.16, 9222.61, 9359.34, 9526.54, 9411.51, 9449.38, 9579.24]
```

</td>
<td width="50%">

```mermaid
---
config: {"xyChart": {"width": 500, "height": 300, "xAxis": {"labelFontSize": 9}}, "themeVariables": {"xyChart": {"plotColorPalette": "#1d70b8, #d97706, #16835d"}}}
---
xychart-beta
    title "Hopper-v5"
    x-axis "env.step calls (thousands)" [0.032, 7.55, 15.1, 22.6, 30.1, 37.6, 45.2, 52.7, 60.2, 67.7, 75.2, 82.8, 90.3, 97.8, 105, 113, 120, 128, 135, 143, 150]
    y-axis "Mean episode reward"
    line [29.42, 754.13, 1004.53, 1994.43, 2674.24, 2450.58, 2871.44, 2743.18, 2428.37, 2912.18, 2294.66, 2106.06, 1975.00, 2273.36, 2708.64, 2694.07, 2941.87, 2575.37, 2229.77, 2548.10, 2325.52]
    line [28.00, 837.04, 1018.83, 1393.10, 2485.92, 1972.10, 1993.37, 1984.27, 2564.01, 2379.98, 1959.60, 2661.10, 2249.95, 2462.63, 2215.09, 2405.17, 2767.62, 2139.47, 2447.82, 2569.13, 2100.25]
    line [50.92, 2521.13, 1821.08, 1955.57, 1929.80, 1924.79, 1826.18, 1749.67, 1731.23, 1737.96, 1639.27, 1660.78, 1607.19, 1673.37, 1636.16, 1647.63, 1696.31, 1681.45, 1608.62, 1620.66, 1580.66]
```

</td>
</tr>
</table>

- **All 11 Genesis tasks learned with PPO or SAC.** MuJoCo provides a reference for the reward scale on each task. Policies are evaluated in the simulator where they trained.
- **Larger Genesis batches helped PPO on 8 of 11 tasks.** At the same vector-step budget, peak mean reward rose from 989 to 4,392 on Ant and from 2,959 to 11,371 on Humanoid. On Hopper, the larger batch reached a lower peak mean reward.
- **The larger batch collects 32× more transitions per call.** The curves show reward as a function of simulator calls. The throughput benchmark above reports transitions per second.

[Full RSL-RL benchmark results](benchmarks/results/train_rsl.md)

</details>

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
