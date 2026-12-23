from multiprocessing import Pool

import numpy as np

from navigation.config import (MAPS_PER_TYPE, MODEL_SEEDS, NOISE_LEVELS, APFSMCConfig,
                               RobotConfig, model_dir)
from navigation.maps import is_line_blocked, make_test_maps
from navigation.storage import read_rows
from scripts.evaluate_noise import evaluate_apf_smc


def failed_maps(seed, controller):
    rows = [row for row in read_rows(model_dir(seed) / "random_test_results.csv")
            if row["controller"] == controller]
    rows.sort(key=lambda row: int(row["map"]))
    return np.array([row["status"] != "success" for row in rows])


def repulsion(distance, config):
    d = np.maximum(distance, config.min_clearance)
    force = config.k_rep * (1 / d - 1 / config.influence_range) / d**2
    return np.where(d < config.influence_range, force, 0.0)


def report_geometry(maps, apf_failed, ppo_failed):
    robot = RobotConfig()
    line_blocked = np.array([is_line_blocked(layout, robot) for layout in maps])
    is_blocked_map = np.arange(len(maps)) >= MAPS_PER_TYPE
    obstacle_count = np.array([len(layout[2]) for layout in maps])
    for name, mask in (("blocked", line_blocked), ("free", ~line_blocked)):
        print(f"Straight line {name}: {mask.sum()} maps, APF-SMC fails "
              f"{apf_failed[mask].mean():.1%}, PPO fails {ppo_failed[:, mask].mean():.1%}")
    for count in (1, 2, 3):
        mask = is_blocked_map & (obstacle_count == count)
        print(f"  Blocked maps with {count} obstacles: {mask.sum()}, APF-SMC fails "
              f"{apf_failed[mask].mean():.1%}, PPO fails {ppo_failed[:, mask].mean():.1%}")


def report_overlap(apf_failed, ppo_failed):
    print(f"PPO failures: {ppo_failed.sum()}, of which {ppo_failed[:, apf_failed].sum()} on maps "
          f"where APF-SMC also fails")
    print(f"PPO failure rate: {ppo_failed[:, apf_failed].mean():.1%} on those maps, "
          f"{ppo_failed[:, ~apf_failed].mean():.1%} on the others")
    solved = [f"{(~(apf_failed & failed)).mean():.1%}" for failed in ppo_failed]
    print(f"Maps solved by at least one controller, per seed: {', '.join(solved)}")


def report_repulsion():
    config = APFSMCConfig()
    distances = np.linspace(config.min_clearance, config.influence_range, 200001)
    for goal_distance in (2, 4, 5.1, 6):
        gap = np.abs(repulsion(distances, config) - config.k_att * goal_distance)
        print(f"Predicted stopping distance {goal_distance} m from the target: "
              f"{100 * distances[np.argmin(gap)]:.1f} cm")
    noise = np.random.default_rng(0).standard_normal(2_000_000)
    for sigma in NOISE_LEVELS[1:]:
        ratio = repulsion(0.25 + sigma * noise, config).mean() / repulsion(0.25, config)
        print(f"Mean repulsion at 25 cm with {100 * sigma:.0f} cm noise: {ratio:.2f} times")


def report_validation():
    for seed in MODEL_SEEDS:
        rows = read_rows(model_dir(seed) / "validation.csv")
        first, last = rows[0], rows[-1]
        print(f"PPO seed {seed}, blocked validation maps, first to last: "
              f"collisions {first['blocked_collision']} to {last['blocked_collision']}, "
              f"timeouts {first['blocked_timeout']} to {last['blocked_timeout']}")


def report_noise(maps):
    with Pool() as pool:
        solved = {sigma: evaluate_apf_smc(pool, maps, sigma)[0] == "success"
                  for sigma in NOISE_LEVELS}
    clean = solved[0]
    for sigma in NOISE_LEVELS[1:]:
        print(f"APF-SMC with {100 * sigma:.0f} cm noise: {(~clean & solved[sigma]).sum()} of "
              f"{(~clean).sum()} failed maps now succeed, "
              f"{(clean & ~solved[sigma]).sum()} new failures")


def main():
    maps = make_test_maps()
    apf_failed = failed_maps(MODEL_SEEDS[0], "APF-SMC")
    ppo_failed = np.array([failed_maps(seed, "PPO") for seed in MODEL_SEEDS])
    report_geometry(maps, apf_failed, ppo_failed)
    report_overlap(apf_failed, ppo_failed)
    report_repulsion()
    report_validation()
    report_noise(maps)


if __name__ == "__main__":
    main()
