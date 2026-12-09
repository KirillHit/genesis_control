"""Train RSL-RL PPO and SAC on the Genesis and MuJoCo vector environments."""

# ruff: noqa: ANN001, ANN201, ANN204, D101, D102, D103, D107

import argparse
import random
from contextlib import closing
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from statistics import mean, pstdev
from typing import NamedTuple

import genesis as gs
import gymnasium as gym
import numpy as np
import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OffPolicyRunner, OnPolicyRunner
from tensordict import TensorDict

from benchmarks.throughput import hardware_info
from genesis_control.factory import ENVIRONMENTS

DEFAULT_NUM_ENVS = {"mujoco": (32,), "genesis": (32, 1024)}
ROLLOUT_STEPS = 32
DEFAULT_TRAIN_STEPS = {
    "Ant-v5": 300_000,
    "HalfCheetah-v5": 150_000,
    "Hopper-v5": 150_000,
    "Humanoid-v5": 100_000,
    "HumanoidStandup-v5": 150_000,
    "InvertedDoublePendulum-v5": 10_000,
    "InvertedPendulum-v5": 5_000,
    "Pusher-v5": 100_000,
    "Reacher-v5": 100_000,
    "Swimmer-v5": 200_000,
    "Walker2d-v5": 300_000,
}
REPORT_PATH = Path(__file__).with_name("results") / "train_rsl.md"
EVAL_SEED = 10_000
PPO_MINIBATCHES = 4
SAC_RETURN_STEPS = 3
CURVE_COLOR_NAMES = ("blue", "orange", "green")
RUNNERS = {"ppo": OnPolicyRunner, "sac": OffPolicyRunner}


class Run(NamedTuple):
    env_id: str
    algorithm: str
    backend: str
    num_envs: int
    seed: int


def observations(obs):
    return TensorDict({"policy": torch.as_tensor(obs, dtype=torch.float32)}, (len(obs),))


class RslEnv(VecEnv):
    """Translate Gymnasium SameStep batches to the RSL-RL VecEnv contract."""

    device = torch.device("cpu")

    def __init__(self, env, seed, max_episode_length):
        self.env = env
        self.cfg = {}
        self.num_envs = env.num_envs
        self.num_actions = env.single_action_space.shape[0]
        self.max_episode_length = max_episode_length
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.obs = observations(env.reset(seed=seed)[0])
        self.low = torch.as_tensor(env.single_action_space.low)
        self.high = torch.as_tensor(env.single_action_space.high)

    def get_observations(self):
        return self.obs

    def step(self, actions):
        obs, rewards, terminated, truncated, info = self.env.step(
            actions.clamp(self.low, self.high).numpy()
        )
        self.obs = observations(obs)
        final_obs = self.obs
        if "final_obs" in info:
            mask = info["_final_obs"]
            final_obs = self.obs.clone()
            final_obs["policy"][mask] = torch.from_numpy(np.stack(info["final_obs"][mask])).float()
        dones = torch.from_numpy(terminated | truncated)
        self.episode_length_buf.add_(1).masked_fill_(dones, 0)
        extras = {"time_outs": torch.from_numpy(truncated & ~terminated), "final_obs": final_obs}
        return self.obs, torch.as_tensor(rewards, dtype=torch.float32), dones, extras


def make_batch(run):
    mode = gym.vector.AutoresetMode.SAME_STEP
    if run.backend == "genesis":
        env_id = f"genesis_control.gymnasium:Genesis/{run.env_id}"
        return gym.make_vec(env_id, num_envs=run.num_envs, autoreset_mode=mode)
    return gym.make_vec(
        run.env_id,
        num_envs=run.num_envs,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": mode},
    )


def rollout_steps(run):
    return 256 if run.env_id == "Swimmer-v5" else ROLLOUT_STEPS


def runner_config(run, actions, iterations):
    sac = run.algorithm == "sac"
    rollout = rollout_steps(run)
    algorithm = {"class_name": run.algorithm.upper(), "num_mini_batches": PPO_MINIBATCHES}
    distribution = {"class_name": "GaussianDistribution", "init_std": 1.0}
    if sac:
        steps = iterations * rollout
        warmup = min(128, steps // 4) * run.num_envs
        algorithm = {
            "class_name": "SAC",
            "num_return_steps": SAC_RETURN_STEPS,
            "num_warmup_transitions": warmup,
            "replay_buffer_capacity": max(
                run.num_envs * SAC_RETURN_STEPS, warmup, min(250_000, steps * run.num_envs)
            ),
        }
        distribution = {
            "class_name": "SquashedGaussianDistribution",
            "action_range": [actions.low.tolist(), actions.high.tolist()],
        }
    elif run.env_id == "Swimmer-v5" and run.algorithm == "ppo":
        algorithm.update(
            gamma=0.9999,
            schedule="fixed",
            lam=0.98,
            clip_param=0.3,
            use_clipped_value_loss=False,
        )
    return {
        "num_steps_per_env": rollout,
        "save_interval": (iterations + 19) // 20,
        "logger": "tensorboard",
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": algorithm,
        "actor": {
            "class_name": "MLPModel",
            "obs_normalization": True,
            "distribution_cfg": distribution,
        },
        "critic": {"class_name": "QMLPModel" if sac else "MLPModel", "obs_normalization": True},
    }


@torch.inference_mode()
def evaluate(policy, env, limit):
    obs, _ = env.reset(seed=EVAL_SEED)
    returns = np.zeros(env.num_envs)
    active = np.ones(env.num_envs, dtype=bool)
    low, high = env.single_action_space.low, env.single_action_space.high
    for _ in range(limit):
        actions = policy(observations(obs)).numpy().clip(low, high)
        obs, rewards, terminated, truncated, _ = env.step(actions)
        returns += np.where(active, rewards, 0)
        active &= ~(terminated | truncated)
        if not active.any():
            return returns.mean()
    raise RuntimeError("Evaluation exceeded the episode limit")


def train(run, args, directory):
    steps = args.train_steps or DEFAULT_TRAIN_STEPS[run.env_id]
    rollout = rollout_steps(run)
    iterations = (steps + rollout - 1) // rollout
    limit = gym.spec(run.env_id).max_episode_steps
    random.seed(run.seed)
    np.random.seed(run.seed)  # noqa: NPY002
    directory.mkdir(parents=True)
    with closing(make_batch(run)) as env:
        adapter = RslEnv(env, run.seed, limit)
        torch.manual_seed(run.seed)
        config = runner_config(run, env.single_action_space, iterations)
        runner = RUNNERS[run.algorithm](adapter, config, log_dir=str(directory), device=args.device)
        runner.learn(iterations)

    scores = {}
    with closing(make_batch(run._replace(num_envs=args.eval_envs))) as env:
        for checkpoint in directory.glob("model_*.pt"):
            iteration = int(checkpoint.stem.removeprefix("model_")) + 1
            runner.load(str(checkpoint), load_cfg={"actor": True}, map_location="cpu")
            policy = runner.get_inference_policy(device="cpu")
            scores[iteration * rollout] = evaluate(policy, env, limit)
    return dict(sorted(scores.items()))


def charts(series):
    panels = []
    for algorithm, batches in series.items():
        steps = list(next(iter(batches.values())))
        if len(steps) <= 1:
            continue
        legend, lines = [], []
        for (backend, size), scores in batches.items():
            color = CURVE_COLOR_NAMES[len(legend)]
            legend.append(f"{color} = {backend} x {size:,}")
            values = ", ".join(f"{mean(scores[step]):.2f}" for step in steps)
            lines.append(f"    line [{values}]")
        legend_text = ", ".join(legend)
        lines_text = "\n".join(lines)
        panels.append(f"""
**Lines:** {legend_text}.

```mermaid
---
config: {{"themeVariables": {{"xyChart": {{"plotColorPalette": "#1d70b8, #d97706, #16835d"}}}}}}
---
xychart-beta
    title "{algorithm}"
    x-axis "Vector env steps" {steps}
    y-axis "Mean episode reward"
{lines_text}
```
""")
    if not panels:
        return ""
    if len(panels) > 1:
        panels = ["<table><tr><td>\n", panels[0], "</td><td>\n", panels[1], "</td></tr></table>"]
    return "\n".join(["<details>", "<summary>Learning curves</summary>", *panels, "</details>"])


def write_report(results, args, hardware):
    text = f"""# RSL-RL training benchmark

Each algorithm uses the same vector-step budget per task on both simulators.
MuJoCo provides a reference for the reward scale. Policies are evaluated in their training
simulator. The two Genesis batch sizes show how parallelism affects learning and reward.

Each checkpoint is evaluated on {args.eval_envs} complete episodes with fixed evaluation seeds.
Best reward shows the highest mean across {len(args.seeds)} training seeds and the standard
deviation at that checkpoint. Transitions count the full training run.

The measurements were taken on a system with the following hardware.

{hardware}

Run the benchmark with the [training script](../train_rsl.py).
"""
    for env_id, batches in results.items():
        text += f"""
## {env_id}

| Algorithm | Simulator | Parallel envs | Transitions | Best reward |
| --- | --- | ---: | ---: | ---: |
"""
        series = {}
        for (algorithm, backend, size), scores in batches.items():
            last_step = max(scores)
            best_step = max(scores, key=lambda step: mean(scores[step]))
            best = scores[best_step]
            label = "Genesis" if backend == "genesis" else "MuJoCo"
            text += (
                f"| {algorithm.upper()} | {label} | {size:,} | {last_step * size:,} | "
                f"{mean(best):.2f} ± {pstdev(best):.2f} |\n"
            )
            series.setdefault(algorithm.upper(), {})[label, size] = scores
        text += "\n" + charts(series) + "\n"
    REPORT_PATH.write_text(text.rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", nargs="+", choices=ENVIRONMENTS, default=list(ENVIRONMENTS))
    parser.add_argument("--algo", nargs="+", choices=RUNNERS, default=list(RUNNERS))
    parser.add_argument(
        "--backend", nargs="+", choices=DEFAULT_NUM_ENVS, default=list(DEFAULT_NUM_ENVS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--num-envs", type=int, help="Override the batch size for both simulators")
    parser.add_argument("--eval-envs", type=int, default=32, help="Episodes per checkpoint")
    parser.add_argument("--train-steps", type=int, help="Override the vector steps per task")
    parser.add_argument("--genesis-device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Directory for run artifacts")
    args = parser.parse_args()
    counts = (args.num_envs, args.eval_envs, args.train_steps)
    if any(count is not None and count < 1 for count in counts):
        parser.error("environment counts and training steps must be positive")
    args.seeds = list(dict.fromkeys(args.seeds))
    directory = args.output or REPORT_PATH.with_suffix("") / datetime.now(UTC).isoformat()
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    batches = [
        (backend, size)
        for backend in args.backend
        for size in ((args.num_envs,) if args.num_envs else DEFAULT_NUM_ENVS[backend])
    ]
    if "genesis" in args.backend:
        gs.init(backend=gs.cpu if args.genesis_device == "cpu" else gs.gpu, logging_level="warning")
    results = {}
    hardware = "\n".join(hardware_info())
    for env_id, algorithm, (backend, size), seed in dict.fromkeys(
        product(args.env, args.algo, batches, args.seeds)
    ):
        run = Run(env_id, algorithm, backend, size, seed)
        print(*run, flush=True)  # noqa: T201
        scores = train(run, args, directory.joinpath(*map(str, run)))
        series = results.setdefault(env_id, {}).setdefault((algorithm, backend, size), {})
        for step, reward in scores.items():
            series.setdefault(step, []).append(reward)
        write_report(results, args, hardware)


if __name__ == "__main__":
    main()
