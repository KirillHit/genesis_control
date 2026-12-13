"""Measure batched rollout throughput across simulators."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import platform
from contextlib import closing, suppress
from inspect import signature
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from typing import TYPE_CHECKING

import genesis as gs
import gymnasium as gym
import numpy as np
import torch

from genesis_control import make
from genesis_control.factory import ENVIRONMENTS

if TYPE_CHECKING:
    from genesis_control import GenesisVecEnv

ISAAC_TASKS = {
    "Ant-v5": ("locomotion.ant", "Isaac-Ant-Direct"),
    "Humanoid-v5": ("locomotion.humanoid", "Isaac-Humanoid-Direct"),
    "InvertedPendulum-v5": ("cartpole", "Isaac-Cartpole"),
}
BACKENDS = ("genesis", "mujoco", "isaac")
SEED = 42
MIB = 1024**2
GIB = 1024 * MIB
REPORT_PATH = Path(__file__).with_name("results") / "throughput.md"


def used_vram(device: torch.device) -> int:
    """Return device-wide used VRAM, including simulator allocations."""
    free, total = torch.cuda.mem_get_info(device)
    return total - free


def measure(  # noqa: C901
    env: GenesisVecEnv | gym.Env | gym.vector.VectorEnv, size: int, config: argparse.Namespace
) -> tuple[list[float], list[int]]:
    """Measure environment transitions per second and sample GPU memory usage."""
    backend, steps, warmup, repeats = (config.backend, config.steps, config.warmup, config.repeats)
    if backend == "genesis":
        shape = (size, *env.action_spec.shape)
        device = torch.device(env.device)
    elif backend == "isaac":
        base = env.unwrapped
        device = torch.device(base.device)
        shape = (size, *base.single_action_space.shape)
    else:
        device = torch.device("cpu")
        shape = env.action_space.shape

    rng = np.random.default_rng(SEED)
    actions = rng.uniform(-0.05, 0.05, (max(steps, warmup), *shape)).astype(np.float32)
    if backend != "mujoco":
        actions = torch.as_tensor(actions, device=device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def rollout(count: int) -> None:
        for action in actions[:count]:
            result = env.step(action)
            if backend == "genesis":
                env.reset(result.terminated | result.truncated)

    env.reset(seed=SEED)
    rollout(warmup)
    sync()
    vram_samples = [used_vram(device)] if device.type == "cuda" else []
    samples = []
    for _ in range(repeats):
        env.reset(seed=SEED)
        sync()
        start = perf_counter()
        rollout(steps)
        sync()
        samples.append(steps * size / (perf_counter() - start))
        if device.type == "cuda":
            vram_samples.append(used_vram(device))

    return samples, vram_samples


def make_env(
    backend: str, env_id: str, size: int
) -> tuple[GenesisVecEnv | gym.Env | gym.vector.VectorEnv, str]:
    """Construct the native vector environment and return its task ID."""
    if backend == "genesis":
        return make(env_id, num_envs=size), env_id

    if backend == "mujoco":
        env = gym.vector.SyncVectorEnv(
            [lambda: gym.make(env_id)] * size, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
        return env, env_id

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: PLC0415

    module, task = ISAAC_TASKS[env_id]
    importlib.import_module(f"isaaclab_tasks.core.{module}")
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=size)
    genesis_env = ENVIRONMENTS[env_id]
    max_episode_steps = signature(genesis_env).parameters["max_episode_steps"].default
    cfg.sim.dt = genesis_env.dt / genesis_env.substeps
    cfg.decimation = genesis_env.substeps
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = max_episode_steps * genesis_env.dt
    cfg.seed = SEED
    return gym.make(task, cfg=cfg), task


def positive_int(value: str) -> int:
    """Parse a positive CLI integer."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def measure_case(
    args: argparse.Namespace, env_id: str, size: int
) -> tuple[str, list[float], list[int]]:
    """Measure one batch with a fresh Genesis runtime when applicable."""
    is_genesis = args.backend == "genesis"
    if is_genesis:
        gs.init(
            backend=gs.gpu if args.device == "gpu" else gs.cpu,
            logging_level="warning",
            performance_mode=True,
            use_deterministic_algorithms=True,
        )
    try:
        env, task = make_env(args.backend, env_id, size)
        with closing(env):
            samples, vram_samples = measure(env, size, args)
        return task, samples, vram_samples
    finally:
        if is_genesis:
            # Closing the scene leaves Quadrants allocations in the runtime.
            gs.destroy()


def run_backend(
    args: argparse.Namespace,
    env_ids: list[str],
    selected: list[str],
    cells: dict[tuple[str, str, int], tuple[str, str]],
) -> None:
    """Measure one backend and save each completed result."""
    for env_id in selected:
        for size in args.sizes:
            task, samples, vram_samples = measure_case(args, env_id, size)
            speed = f"{mean(samples):,.1f}"
            if len(samples) > 1:
                speed += f" ± {stdev(samples):,.1f}"
            vram = f"{max(vram_samples) / MIB:,.0f}" if vram_samples else ""
            cells[env_id, args.backend, size] = speed, vram
            write_report(args, env_ids, cells)
            print(f"{task} x {size}: {speed} transitions/s", flush=True)  # noqa: T201


def hardware_info() -> list[str]:
    """Describe the hardware visible to this process."""
    cpu = platform.processor() or platform.machine()
    with suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                cpu = value.strip()
                break
    hardware = [f"- CPU: {cpu}"] if cpu else []
    with suppress(OSError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram = int(line.split()[1]) * 1024
                hardware.append(f"- RAM: {ram / GIB:.1f} GiB")
                break
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        hardware.append(f"- GPU: {gpu.name} ({gpu.total_memory / GIB:.1f} GiB VRAM)")
    return hardware


def write_report(
    args: argparse.Namespace,
    env_ids: list[str],
    cells: dict[tuple[str, str, int], tuple[str, str]],
) -> None:
    """Write speed and memory tables grouped by environment."""
    labels = {
        "genesis": ("Genesis", args.device.upper()),
        "mujoco": ("MuJoCo", "CPU"),
        "isaac": ("Isaac Lab", "GPU"),
    }
    sizes = list(dict.fromkeys(args.sizes))
    lines = [
        "# Environment throughput",
        "",
        "This benchmark compares how simulation speed and GPU memory usage scale with",
        "the number of environments run in parallel. For each task, it measures environment",
        "transitions per second for Genesis, MuJoCo, and Isaac Lab where available, and records",
        "the highest sampled video memory usage for GPU runs, including other processes.",
        "",
        "Genesis throughput is measured with `performance_mode=True` and",
        "`use_deterministic_algorithms=True`.",
        "",
        "In Isaac Lab, Newton runs with the MuJoCo Warp solver. The physics timestep, number of",
        "substeps per action, and episode time limit match Genesis.",
        "",
        "The measurements were taken on a system with the following hardware.",
        "",
        *hardware_info(),
        "",
        "Run the benchmark with the [throughput script](../throughput.py).",
    ]
    if args.revision != "unknown":
        lines.extend(["", f"Revision: `{args.revision}`."])
    for env_id in env_ids:
        if not any((env_id, backend, sizes[0]) in cells for backend in BACKENDS):
            continue
        lines.extend(["", f"## {env_id}"])
        for column, title in enumerate(
            ("Environment transitions per second", "GPU memory used (MiB)")
        ):
            table_rows = []
            for backend in BACKENDS:
                values = [cells.get((env_id, backend, size), ("", ""))[column] for size in sizes]
                if any(values):
                    simulator, device = labels[backend]
                    label = f"{simulator} ({device})" if column == 0 else simulator
                    table_rows.append("| " + " | ".join([label, *values]) + " |")
            if table_rows:
                header = "| Simulator | " + " | ".join(map(str, sizes)) + " |"
                separator = "| --- |" + " ---: |" * len(sizes)
                lines.extend(["", f"### {title}", "", header, separator, *table_rows])
    REPORT_PATH.write_text("\n".join([*lines, ""]), encoding="utf-8")


def main() -> None:
    """Run the selected benchmark matrix and generate its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, help="Run only this backend")
    parser.add_argument("--envs", nargs="+")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_int,
        default=(1, 16, 32, 64, 128, 256, 512, 1024, 2024, 4096),
    )
    parser.add_argument("--steps", type=positive_int, default=128)
    parser.add_argument("--warmup", type=positive_int, default=32)
    parser.add_argument("--repeats", type=positive_int, default=7)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu", help="Genesis only")
    parser.add_argument("--revision", default="unknown", help="Git revision of the benchmark")
    args = parser.parse_args()

    env_ids = args.envs or list(ENVIRONMENTS)
    for env_id in env_ids:
        if env_id not in ENVIRONMENTS:
            parser.error(f"unknown environment: {env_id}")

    backends = (args.backend,) if args.backend else BACKENDS
    isaac_envs = [env_id for env_id in env_ids if env_id in ISAAC_TASKS]
    if args.backend == "isaac" and not isaac_envs:
        parser.error("none of the selected environments has an Isaac Lab mapping")
    if "isaac" in backends and isaac_envs and importlib.util.find_spec("isaaclab") is None:
        parser.error("Isaac Lab is required. Run with uv run --no-dev --group isaac.")
    needs_cuda = ("isaac" in backends and isaac_envs) or (
        "genesis" in backends and args.device == "gpu"
    )
    if needs_cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable for the selected backends")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cells = {}
    for backend in backends:
        selected = isaac_envs if backend == "isaac" else env_ids
        if not selected:
            continue
        args.backend = backend
        run_backend(args, env_ids, selected, cells)


if __name__ == "__main__":
    main()
