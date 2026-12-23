import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from navigation.config import RESULTS_DIR, RobotConfig
from navigation.evaluation import evaluate_apf_smc


def main():
    parser = argparse.ArgumentParser(description="Run APF-SMC on the 10 fixed layouts")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "apf_smc")
    args = parser.parse_args()

    rows = evaluate_apf_smc(RobotConfig(), args.out)
    for number, success, collision, error, seconds, length, *_ in rows:
        status = "success" if success else "collision" if collision else "timeout"
        print(f"Test {number:2d}: {status:9s} time {seconds:5.2f} s, path {length:5.2f} m, "
              f"final error {100 * error:6.2f} cm")
    print(f"Success {sum(row[1] for row in rows)}/{len(rows)}, "
          f"collisions {sum(row[2] for row in rows)}/{len(rows)}")
    print(f"Results saved in {args.out}")


if __name__ == "__main__":
    main()
