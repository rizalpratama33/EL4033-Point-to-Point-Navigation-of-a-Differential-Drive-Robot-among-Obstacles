import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from navigation.config import RESULTS_DIR, RobotConfig, model_dir
from navigation.evaluation import compare_controllers
from navigation.policy import load_policy


def main():
    parser = argparse.ArgumentParser(description="Compare APF-SMC and PPO on the fixed layouts")
    parser.add_argument("--model", type=Path, default=model_dir(1) / "best_model.zip")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "comparison")
    args = parser.parse_args()

    rows = compare_controllers(load_policy(args.model), RobotConfig(), args.out)
    for number, name, success, collision, error, seconds, length, *_ in rows:
        status = "success" if success else "collision" if collision else "timeout"
        print(f"Test {number:2d} {name:7s}: {status:9s} time {seconds:5.2f} s, "
              f"path {length:5.2f} m")
    print(f"Results saved in {args.out}")


if __name__ == "__main__":
    main()
