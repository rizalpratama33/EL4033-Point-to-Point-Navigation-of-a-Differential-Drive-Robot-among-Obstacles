from multiprocessing import Pool

import numpy as np

from navigation.apf_smc import APFSMCController
from navigation.config import (MAPS_PER_TYPE, MODEL_SEEDS, RESULTS_DIR, APFSMCConfig, RobotConfig)
from navigation.kinematics import goal_errors, integrate_pose
from navigation.maps import is_line_blocked, make_test_maps
from navigation.metrics import min_clearance
from navigation.policy import load_trained_policy
from navigation.sensing import is_collision, sense_ranges
from navigation.simulation import rollout_ppo
from navigation.storage import write_table

ROBOT, CONFIG = RobotConfig(), APFSMCConfig()
FINAL_STEPS = round(10 / ROBOT.dt)
SETTLING_STEPS = round(3 / ROBOT.dt)
STUCK_DISTANCE = 0.1
CLOSE_CLEARANCE = 0.02


def analyze_apf_smc(layout):
    start, goal, obstacles = layout
    controller = APFSMCController(ROBOT)
    pose = np.array(start, dtype=float)
    path, sliding, detected = [pose[:2].copy()], [], []
    status = "timeout"
    for _ in range(ROBOT.max_episode_steps):
        ranges = sense_ranges(pose, obstacles, ROBOT)
        v, omega, info = controller.compute(pose, goal, ranges)
        sliding.append(abs(info["sliding_variable"]))
        detected.append(tuple(ranges < CONFIG.influence_range))
        pose = integrate_pose(pose, v, omega, ROBOT.dt)
        path.append(pose[:2].copy())
        if is_collision(pose, obstacles, ROBOT):
            status = "collision"
            break
        if goal_errors(pose, goal)[0] <= ROBOT.goal_tolerance:
            status = "success"
            break

    path = np.array(path)
    outside = np.array(sliding) > CONFIG.boundary_layer
    exits = [k for k in range(SETTLING_STEPS, len(outside)) if outside[k] and not outside[k - 1]]
    exits_at_change = sum(any(detected[j] != detected[j - 1] for j in range(k - 3, k + 1))
                          for k in exits)
    return {
        "status": status,
        "clearance": min_clearance(path, obstacles, ROBOT),
        "final_motion": np.ptp(path[-FINAL_STEPS:], axis=0).sum(),
        "entry_time": np.argmax(~outside) * ROBOT.dt,
        "steps_outside": outside[SETTLING_STEPS:].sum(),
        "steps_after_settling": max(0, len(outside) - SETTLING_STEPS),
        "exits": len(exits),
        "exits_at_change": exits_at_change,
    }


def report_apf_smc(results, line_blocked):
    status = np.array([result["status"] for result in results], dtype=object)
    values = {key: np.array([result[key] for result in results], dtype=float)
              for key in results[0] if key != "status"}
    success, timeout = status == "success", status == "timeout"
    outside_share = (values["steps_outside"][success].sum()
                     / values["steps_after_settling"][success].sum())
    print(f"APF-SMC: success {success.sum()}, timeout {timeout.sum()}, "
          f"collision {(status == 'collision').sum()}, "
          f"smallest clearance {100 * values['clearance'].min():.1f} cm")
    print(f"  Timeouts that moved less than 0.1 m in the last 10 s: "
          f"{(values['final_motion'][timeout] < STUCK_DISTANCE).sum()} of {timeout.sum()}")
    print(f"  Timeouts with a blocked straight line: {(timeout & line_blocked).sum()}")
    print(f"  Latest first entry into the boundary layer: {values['entry_time'].max():.2f} s")
    print(f"  Successful runs outside the layer after 3 s: {outside_share:.1%} of the time")
    print(f"  Exits when a ray gains or loses an obstacle: "
          f"{values['exits_at_change'][success].sum():.0f} of {values['exits'][success].sum():.0f}")
    return status, values["clearance"]


def format_percentiles(clearance):
    return " / ".join(f"{100 * value:.1f}" for value in np.percentile(clearance, [5, 50, 95]))


def report_ppo(seed, result, apf_status, apf_clearance, is_blocked_map):
    timeout = result.status == "timeout"
    motion = np.ptp(result.positions[-FINAL_STEPS:], axis=0).sum(1)
    solved = is_blocked_map & (apf_status == "success") & (result.status == "success")
    apf, ppo = apf_clearance[solved], result.clearance[solved]
    print(f"PPO seed {seed}: timeouts {timeout.sum()}, "
          f"stuck {(motion[timeout] < STUCK_DISTANCE).sum()}")
    print(f"  Blocked maps solved by both: {solved.sum()}; closer than 2 cm: "
          f"APF-SMC {(apf < CLOSE_CLEARANCE).sum()}, PPO {(ppo < CLOSE_CLEARANCE).sum()} "
          f"({(ppo < CLOSE_CLEARANCE).mean():.0%})")
    print(f"  Clearance, 5th / 50th / 95th percentile (cm): "
          f"APF-SMC {format_percentiles(apf)}, PPO {format_percentiles(ppo)}")


def main():
    maps = make_test_maps()
    line_blocked = np.array([is_line_blocked(layout, ROBOT) for layout in maps])
    is_blocked_map = np.arange(len(maps)) >= MAPS_PER_TYPE
    print(f"Straight line blocked: random maps {line_blocked[~is_blocked_map].mean():.1%}, "
          f"blocked maps {line_blocked[is_blocked_map].mean():.1%}")

    with Pool() as pool:
        apf_results = pool.map(analyze_apf_smc, maps, chunksize=20)
    apf_status, apf_clearance = report_apf_smc(apf_results, line_blocked)

    header = ["map", "type", "apf_status", "apf_cm"]
    kinds = np.where(is_blocked_map, "blocked", "random")
    columns = [range(1, len(maps) + 1), kinds, apf_status, 100 * apf_clearance]
    for seed in MODEL_SEEDS:
        result = rollout_ppo(load_trained_policy(seed), maps, ROBOT)
        report_ppo(seed, result, apf_status, apf_clearance, is_blocked_map)
        header += [f"ppo{seed}_status", f"ppo{seed}_cm"]
        columns += [result.status, 100 * result.clearance]

    path = RESULTS_DIR / "clearance_new_maps.csv"
    write_table(path, header, zip(*columns))
    print(f"Results saved in {path}")


if __name__ == "__main__":
    main()
