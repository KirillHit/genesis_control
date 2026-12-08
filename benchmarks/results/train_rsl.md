# RSL-RL training benchmark

This benchmark compares PPO and SAC training on Genesis and MuJoCo using
RSL-RL. Both simulators take the same number of training steps per
environment.
Each policy is evaluated on its training simulator with fixed evaluation
seeds.

MuJoCo provides a reference for the scale of rewards on each task.
Reward scores are interpreted within each simulator. Each policy is evaluated
only in the simulator where it was trained, and transfer between simulators
is outside the scope of this benchmark. Comparing Genesis with 32 and 1,024
parallel environments shows how batch size affects learning curves and final
reward at the same number of vector steps.

Final reward averages the total reward over 32 complete episodes
for the final checkpoint. The tables report the mean and standard deviation
across training seeds.
Training seeds per configuration: 1.

The measurements were taken on a system with the following hardware.

- CPU: AMD Ryzen 7 H 255 w/ Radeon 780M Graphics
- RAM: 29.6 GiB

Run the benchmark with the [training script](../train_rsl.py).

## InvertedPendulum-v5

| Algorithm | Simulator | Parallel envs | Transitions | Final reward |
| --- | --- | ---: | ---: | ---: |
| PPO | MuJoCo | 32 | 10,240 | 293.09 ± 0.00 |
| PPO | Genesis | 32 | 10,240 | 164.94 ± 0.00 |
| PPO | Genesis | 1,024 | 327,680 | 65.09 ± 0.00 |
| SAC | MuJoCo | 32 | 10,240 | 99.16 ± 0.00 |
| SAC | Genesis | 32 | 10,240 | 38.38 ± 0.00 |
| SAC | Genesis | 1,024 | 327,680 | 101.56 ± 0.00 |

<details>
<summary>Learning curves</summary>

<table><tr><td>

**Lines:** blue = MuJoCo x 32, orange = Genesis x 32, green = Genesis x 1,024.

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#1d70b8, #d97706, #16835d"
---
xychart-beta
    title "PPO"
    x-axis "Vector env steps" [32, 64, 96, 128, 160, 192, 224, 256, 288, 320]
    y-axis "Mean episode reward"
    line [18.88, 31.38, 37.38, 69.72, 79.62, 106.88, 288.94, 258.72, 265.66, 293.09]
    line [23.44, 48.41, 71.00, 83.72, 116.22, 127.97, 1000.00, 612.84, 1000.00, 164.94]
    line [37.38, 44.19, 72.28, 88.56, 89.94, 93.53, 78.59, 62.38, 67.38, 65.09]
```

</td><td>

**Lines:** blue = MuJoCo x 32, orange = Genesis x 32, green = Genesis x 1,024.

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#1d70b8, #d97706, #16835d"
---
xychart-beta
    title "SAC"
    x-axis "Vector env steps" [32, 64, 96, 128, 160, 192, 224, 256, 288, 320]
    y-axis "Mean episode reward"
    line [7.53, 7.53, 3.00, 2.00, 3.00, 12.59, 12.44, 27.88, 21.81, 99.16]
    line [7.75, 7.75, 3.03, 2.00, 2.97, 15.88, 16.06, 19.28, 28.19, 38.38]
    line [7.53, 7.50, 7.66, 2.00, 3.00, 22.69, 28.56, 52.03, 36.22, 101.56]
```

</td></tr></table>

</details>
