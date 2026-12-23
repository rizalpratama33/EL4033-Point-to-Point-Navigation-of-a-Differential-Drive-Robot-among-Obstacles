import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import gymnasium
import matplotlib.pyplot as plt
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from navigation.config import (MAPS_PER_TYPE, TEST_SEED, VALIDATION_SEED, RobotConfig, model_dir)
from navigation.evaluation import compare_controllers
from navigation.maps import make_maps
from navigation.metrics import count_statuses
from navigation.policy import load_policy
from navigation.simulation import rollout_ppo, simulate_apf_smc
from navigation.storage import write_table
from navigation.vector_env import VectorNavigationEnv, simulator_difference

N_ENVS = 32
HIDDEN_LAYERS = [128, 128]
INITIAL_LEARNING_RATE = 3e-4
FINAL_LEARNING_RATE_SHARE = 0.02
HYPERPARAMETERS = {
    "n_steps": 512,
    "batch_size": 1024,
    "n_epochs": 10,
    "gamma": 0.999,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
}


def learning_rate(remaining):
    return INITIAL_LEARNING_RATE * max(remaining, FINAL_LEARNING_RATE_SHARE)


class ValidationCallback(BaseCallback):
    def __init__(self, robot, out, interval, maps_per_type):
        super().__init__()
        self.robot = robot
        self.out = out
        self.interval = interval
        self.maps_per_type = maps_per_type
        self.maps = make_maps(VALIDATION_SEED, maps_per_type)
        self.rows = []
        self.best_score = None
        self.next_validation = interval
        self.started = 0.0

    def _on_training_start(self):
        self.started = time.time()

    def _on_step(self):
        if self.num_timesteps >= self.next_validation:
            self.next_validation += self.interval
            self.validate()
        return True

    def validate(self):
        n = self.maps_per_type
        status = rollout_ppo(self.model, self.maps, self.robot).status
        random, blocked = count_statuses(status[:n]), count_statuses(status[n:])
        self.rows.append([self.num_timesteps, *random, *blocked])

        collisions = random[1] + blocked[1]
        score = (random[0] + blocked[0], -collisions)
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score = score
            self.model.save(str(self.out / "best_model"))

        minutes = (time.time() - self.started) / 60
        print(f"[{self.num_timesteps:>9,} steps, {minutes:4.1f} min] "
              f"success: random {random[0]}/{n}, blocked {blocked[0]}/{n}, "
              f"collisions {collisions}{'  best' if improved else ''}", flush=True)


def save_config(args, out):
    config = {
        "timesteps": args.timesteps,
        "seed": args.seed,
        "blocked_share": args.blocked_share,
        "maps_per_type": args.maps,
        **HYPERPARAMETERS,
        "n_envs": N_ENVS,
        "learning_rate": "3e-4 linear decay to 6e-6",
        "net_arch": HIDDEN_LAYERS,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def plot_training(episodes, validation, maps_per_type, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    rewards = np.array([episode[0] for episode in episodes])
    steps = np.cumsum([episode[1] for episode in episodes])
    window = min(200, len(rewards))
    average = np.convolve(rewards, np.ones(window) / window, "valid")
    left.plot(steps, rewards, alpha=0.15, label="Episode")
    left.plot(steps[window - 1:], average, label=f"Moving average ({window} episodes)")
    left.set(xlabel="Timesteps", ylabel="Episode reward", title="Training reward")

    table = np.array(validation, dtype=float)
    share = 100 / maps_per_type
    right.plot(table[:, 0], share * table[:, 1], marker="o", label="Success, random maps")
    right.plot(table[:, 0], share * table[:, 4], marker="s", label="Success, blocked maps")
    right.plot(table[:, 0], share * (table[:, 2] + table[:, 5]) / 2, marker="^",
               label="Collision, all maps")
    right.set(xlabel="Timesteps", ylabel="Rate (%)", ylim=(-3, 103), title="Validation")

    for ax in (left, right):
        ax.grid(True, alpha=0.4)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def test_on_new_maps(model, robot, maps_per_type, path):
    maps = make_maps(TEST_SEED, maps_per_type)
    ppo = rollout_ppo(model, maps, robot)
    rows = []
    for i, layout in enumerate(maps):
        kind = "random" if i < maps_per_type else "blocked"
        apf = simulate_apf_smc(layout, robot)
        rows.append([i + 1, kind, "APF-SMC", apf.status, apf.final_error, apf.time_s])
        rows.append([i + 1, kind, "PPO", ppo.status[i], ppo.final_error[i], ppo.time_s[i]])
    write_table(path, ["map", "type", "controller", "status", "final_error_m", "time_s"], rows)

    for kind in ("random", "blocked"):
        for name in ("APF-SMC", "PPO"):
            success, collision, timeout = count_statuses(
                [row[3] for row in rows if row[1] == kind and row[2] == name])
            print(f"  {kind:8s} {name:7s}: success {success}/{maps_per_type}, "
                  f"collisions {collision}, timeouts {timeout}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and test one PPO model")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--blocked-share", type=float, default=0.5,
                        help="share of blocked maps during training")
    parser.add_argument("--maps", type=int, default=MAPS_PER_TYPE,
                        help="maps per type for validation and testing")
    parser.add_argument("--out", type=Path, help="output folder, default models/ppo_seed<seed>")
    args = parser.parse_args()
    args.out = args.out or model_dir(args.seed)
    if (args.out / "comparison_results.csv").exists():
        parser.error(f"{args.out} already has results, choose another --out")
    return args


def main():
    args = parse_args()
    out, robot = args.out, RobotConfig()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    difference = simulator_difference(robot)
    if difference > 1e-5:
        raise RuntimeError(f"The two simulators differ by {difference:.2e}")
    print(f"Simulator check passed, largest difference {difference:.1e}")
    save_config(args, out)

    env = VectorNavigationEnv(N_ENVS, robot, args.blocked_share, args.seed)
    model = PPO("MlpPolicy", env, learning_rate=learning_rate, seed=args.seed, device="cpu",
                policy_kwargs={"net_arch": {"pi": HIDDEN_LAYERS, "vf": HIDDEN_LAYERS}},
                **HYPERPARAMETERS)
    model.set_logger(configure(str(out / "log"), ["csv"]))

    interval = max(16_384, args.timesteps // 12)
    callback = ValidationCallback(robot, out, interval, args.maps)
    print(f"Training for {args.timesteps:,} steps, validating every {interval:,} steps")
    model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save(str(out / "final_model"))

    write_table(out / "episodes.csv", ["reward", "length", "success", "collision"], env.episodes)
    write_table(out / "validation.csv",
                ["timesteps", "random_success", "random_collision", "random_timeout",
                 "blocked_success", "blocked_collision", "blocked_timeout"], callback.rows)
    plot_training(env.episodes, callback.rows, args.maps, out / "training_curve.png")

    best_model = load_policy(out / "best_model")
    print("Testing on the 10 fixed layouts")
    rows = compare_controllers(best_model, robot, out)
    for name in ("APF-SMC", "PPO"):
        print(f"  {name}: success {sum(row[2] for row in rows if row[1] == name)}/10")
    print(f"Testing on {2 * args.maps} new maps")
    test_on_new_maps(best_model, robot, args.maps, out / "random_test_results.csv")
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()
