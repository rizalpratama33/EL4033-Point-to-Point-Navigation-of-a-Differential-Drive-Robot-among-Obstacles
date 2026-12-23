from multiprocessing import Pool

import numpy as np

from navigation.config import MODEL_SEEDS, NOISE_LEVELS, RESULTS_DIR, RobotConfig
from navigation.maps import make_test_maps
from navigation.metrics import count_statuses, min_clearance
from navigation.policy import load_trained_policy
from navigation.simulation import rollout_ppo, simulate_apf_smc
from navigation.storage import write_table

ROBOT = RobotConfig()


def run_apf_smc(task):
    index, layout, sigma = task
    rng = np.random.default_rng(int(1e4 * sigma) * 1000 + index)
    result = simulate_apf_smc(layout, ROBOT, sigma=sigma, rng=rng)
    return result.status, min_clearance(result.trajectory, layout[2], ROBOT)


def evaluate_apf_smc(pool, maps, sigma):
    tasks = [(index, layout, sigma) for index, layout in enumerate(maps)]
    results = pool.map(run_apf_smc, tasks, chunksize=20)
    status, clearance = zip(*results)
    return np.array(status, dtype=object), np.array(clearance)


def evaluate_ppo(model, seed, maps, sigma):
    rng = np.random.default_rng(int(1e4 * sigma) + seed)
    result = rollout_ppo(model, maps, ROBOT, sigma, rng)
    return result.status, result.clearance


def main():
    maps = make_test_maps()
    models = {seed: load_trained_policy(seed) for seed in MODEL_SEEDS}
    rows = []

    def record(name, seed, sigma, status, clearance):
        counts = count_statuses(status)
        rows.append([name, seed, sigma, *counts, np.median(clearance[status == "success"])])
        print(f"noise {100 * sigma:3.0f} cm  {name:7s} {seed or '':1}  success {counts[0]}, "
              f"collision {counts[1]}, timeout {counts[2]}", flush=True)

    with Pool() as pool:
        for sigma in NOISE_LEVELS:
            record("APF-SMC", "", sigma, *evaluate_apf_smc(pool, maps, sigma))
            for seed, model in models.items():
                record("PPO", seed, sigma, *evaluate_ppo(model, seed, maps, sigma))

    path = RESULTS_DIR / "noise_results.csv"
    write_table(path, ["controller", "seed", "sigma_m", "success", "collision", "timeout",
                       "median_min_clearance_m"], rows)
    print(f"Results saved in {path}")


if __name__ == "__main__":
    main()
