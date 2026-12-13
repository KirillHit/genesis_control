# Benchmarks

This directory contains benchmarks for Genesis Control environments.

## Environment throughput

Measures environment transitions per second at
batch sizes of 1, 32, 128, 256, 512, 1024, 2024, and 4096. It compares Genesis
on GPU with MuJoCo on CPU across all registered environments and Isaac Lab
(Newton) on GPU for Ant, Humanoid, and Cartpole. In Isaac Lab, Newton runs with the MuJoCo Warp solver. Isaac Lab uses the matching
Genesis physics timestep, substep count, and episode time limit. GPU runs report the highest
sampled VRAM usage across the whole device, including other processes.

```bash
uv run --no-dev --group isaac -m benchmarks.throughput
```

The report is written to `results/throughput.md`.

## RSL-RL training

Compares RSL-RL PPO and SAC across all 11 environments. The default grid runs
five seeds per configuration, with 32 parallel environments in MuJoCo and
32 or 1,024 in Genesis.

```bash
uv run --no-dev --group train -m benchmarks.train_rsl
uv run --no-dev --group train -m benchmarks.train_rsl --env Ant-v5 --algo ppo
```

The benchmark reports the best checkpoint rewards and learning curves in [train_rsl.md](results/train_rsl.md). Run artifacts are saved under `results/train_rsl/`.
