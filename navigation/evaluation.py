import matplotlib.pyplot as plt

from .maps import FIXED_LAYOUTS
from .simulation import simulate_apf_smc, simulate_ppo
from .storage import write_table

RESULT_COLUMNS = ["success", "collision", "final_error_m", "time_s", "path_length_m",
                  "control_effort", "mean_controller_ms"]


def result_values(result):
    return [result.success, result.collision, result.final_error, result.time_s,
            result.path_length, result.control_effort, result.controller_ms]


def plot_layout(layout, results, robot, title, path):
    start, goal, obstacles = layout
    fig, ax = plt.subplots(figsize=(7, 6))
    for x, y, radius in obstacles:
        ax.add_patch(plt.Circle((x, y), radius, color="tab:red", alpha=0.35))
        ax.add_patch(plt.Circle((x, y), radius + robot.robot_radius, color="tab:red",
                                fill=False, linestyle="--"))
    for name, result in results.items():
        ax.plot(result.trajectory[:, 0], result.trajectory[:, 1], linewidth=2, label=name)
    ax.scatter(*start[:2], marker="o", s=70, color="black", label="Start", zorder=3)
    ax.scatter(*goal, marker="*", s=150, color="black", label="Goal", zorder=3)
    ax.set(xlabel="x (m)", ylabel="y (m)", title=title)
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_apf_smc(robot, out):
    rows = []
    for number, layout in enumerate(FIXED_LAYOUTS, 1):
        result = simulate_apf_smc(layout, robot)
        rows.append([number, *result_values(result)])
        plot_layout(layout, {"APF-SMC": result}, robot, f"APF-SMC, test {number}",
                    out / f"test_{number:02d}.png")
    write_table(out / "apf_smc_results.csv", ["test", *RESULT_COLUMNS], rows)
    return rows


def compare_controllers(model, robot, out):
    rows = []
    for number, layout in enumerate(FIXED_LAYOUTS, 1):
        results = {"APF-SMC": simulate_apf_smc(layout, robot),
                   "PPO": simulate_ppo(model, layout, robot)}
        rows += [[number, name, *result_values(result)] for name, result in results.items()]
        plot_layout(layout, results, robot, f"APF-SMC vs PPO, test {number}",
                    out / "comparison" / f"test_{number:02d}.png")
    write_table(out / "comparison_results.csv", ["test", "controller", *RESULT_COLUMNS], rows)
    return rows
