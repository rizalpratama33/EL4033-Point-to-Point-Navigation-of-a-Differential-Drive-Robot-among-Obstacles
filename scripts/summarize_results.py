import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest

from navigation.apf_smc import APFSMCController
from navigation.config import MODEL_SEEDS, RESULTS_DIR, APFSMCConfig, RobotConfig, model_dir
from navigation.kinematics import integrate_pose
from navigation.maps import FIXED_LAYOUTS
from navigation.metrics import STATUSES, count_statuses, min_clearance
from navigation.policy import load_trained_policy
from navigation.sensing import sense_ranges
from navigation.simulation import simulate_apf_smc, simulate_ppo
from navigation.storage import read_rows, write_table

METRICS = [
    ("time_s", "Travel time (s)", 1),
    ("path_length_m", "Path length (m)", 1),
    ("control_effort", "Control effort", 1),
    ("final_error_m", "Final error (cm)", 100),
    ("mean_controller_ms", "Computation time per step (ms)", 1),
]


def select(rows, controller):
    return [row for row in rows if row["controller"] == controller]


def column(rows, controller, key):
    return np.array([float(row[key]) for row in select(rows, controller)])


def format_counts(statuses):
    return ", ".join(f"{name} {count}" for name, count in zip(STATUSES, count_statuses(statuses)))


def summarize_fixed_layouts():
    print("10 fixed layouts, averaged over the layouts solved by both controllers")
    runs = {seed: read_rows(model_dir(seed) / "comparison_results.csv") for seed in MODEL_SEEDS}
    solved = np.array([row["success"] == "True" for row in select(runs[1], "APF-SMC")])

    for key, label, scale in METRICS:
        apf = scale * column(runs[1], "APF-SMC", key)[solved]
        ppo = scale * np.array([column(rows, "PPO", key)[solved] for rows in runs.values()])
        seed_means = ppo.mean(1)
        change = 100 * (seed_means.mean() / apf.mean() - 1)
        lower = int((ppo.mean(0) < apf).sum())
        print(f"  {label:31s} APF-SMC {apf.mean():7.3f} ± {apf.std(ddof=1):.3f}   "
              f"PPO {seed_means.mean():7.3f} ± {seed_means.std(ddof=1):.3f}   "
              f"change {change:+6.1f}%   PPO lower on {lower}/{solved.sum()}")


def summarize_new_maps():
    print("\n400 new maps")
    for kind in ("random", "blocked", "all"):
        for seed in MODEL_SEEDS:
            rows = [row for row in read_rows(model_dir(seed) / "random_test_results.csv")
                    if kind in ("all", row["type"])]
            apf = np.array([row["status"] for row in select(rows, "APF-SMC")], dtype=object)
            ppo = np.array([row["status"] for row in select(rows, "PPO")], dtype=object)
            if seed == MODEL_SEEDS[0]:
                print(f"  {kind:8s} APF-SMC     {format_counts(apf)}")
            only_ppo = int(((ppo == "success") & (apf != "success")).sum())
            only_apf = int(((apf == "success") & (ppo != "success")).sum())
            p_value = binomtest(only_apf, only_ppo + only_apf).pvalue
            print(f"  {kind:8s} PPO seed {seed}  {format_counts(ppo)}; only PPO {only_ppo}, "
                  f"only APF-SMC {only_apf}, McNemar p = {p_value:.1e}")


def summarize_clearance(robot):
    print("\nMinimum clearance on the fixed layouts (cm)")
    models = [load_trained_policy(seed) for seed in MODEL_SEEDS]
    apf_all, ppo_all = [], []
    for number, layout in enumerate(FIXED_LAYOUTS, 1):
        obstacles = layout[2]
        apf = 100 * min_clearance(simulate_apf_smc(layout, robot).trajectory, obstacles, robot)
        ppo = [100 * min_clearance(simulate_ppo(model, layout, robot).trajectory, obstacles, robot)
               for model in models]
        apf_all.append(apf)
        ppo_all.extend(ppo)
        print(f"  Test {number:2d}: APF-SMC {apf:5.1f}   PPO "
              + "  ".join(f"{value:5.2f}" for value in ppo))
    print(f"  Smallest: APF-SMC {min(apf_all):.1f}, PPO {min(ppo_all):.3f}; PPO runs below 2 cm: "
          f"{sum(value < 2 for value in ppo_all)}/{len(ppo_all)}")


def log_forces(layout, robot, path):
    start, goal, obstacles = layout
    controller = APFSMCController(robot)
    pose = np.array(start, dtype=float)
    rows = []
    for step in range(robot.max_episode_steps):
        ranges = sense_ranges(pose, obstacles, robot)
        v, omega, info = controller.compute(pose, goal, ranges)
        attractive = controller.attractive_force(pose, goal)
        repulsive = controller.repulsive_force(pose, ranges)
        rows.append([step * robot.dt, *pose, v, omega, np.linalg.norm(attractive),
                     np.linalg.norm(repulsive), np.linalg.norm(info["resultant"]),
                     float(ranges.min())])
        pose = integrate_pose(pose, v, omega, robot.dt)
    write_table(path, ["t_s", "x_m", "y_m", "theta_rad", "v_mps", "omega_radps",
                       "f_att", "f_rep", "f_total", "min_range_m"], rows)
    return np.array(rows)


def equilibrium_distance(goal_distance, config):
    def force_balance(d):
        repulsion = config.k_rep * (1 / d - 1 / config.influence_range) / d**2
        return config.k_att * goal_distance - repulsion

    return brentq(force_balance, config.min_clearance, config.influence_range)


def summarize_local_minimum(robot):
    path = RESULTS_DIR / "test4_forces.csv"
    log = log_forces(FIXED_LAYOUTS[3], robot, path)
    late = log[log[:, 0] >= 20]
    attractive, repulsive, total = late[:, 6:9].mean(0)
    goal_distance = attractive / APFSMCConfig().k_att
    print("\nTest 4 with APF-SMC, average from 20 s to 40 s")
    print(f"  Attractive force {attractive:.3f}, repulsive force {repulsive:.3f}, "
          f"resultant {total:.3f}, speed {late[:, 4].mean():.3f} m/s")
    print(f"  Distance to target {goal_distance:.2f} m, nearest range "
          f"{100 * late[:, 9].min():.1f} to {100 * late[:, 9].max():.1f} cm")
    print(f"  Predicted stopping distance "
          f"{100 * equilibrium_distance(goal_distance, APFSMCConfig()):.1f} cm")
    print(f"  Force log saved in {path}")


def main():
    robot = RobotConfig()
    summarize_fixed_layouts()
    summarize_new_maps()
    summarize_clearance(robot)
    summarize_local_minimum(robot)


if __name__ == "__main__":
    main()
