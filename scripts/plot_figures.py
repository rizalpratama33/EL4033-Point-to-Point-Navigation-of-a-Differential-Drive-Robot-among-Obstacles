import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from navigation.config import FIGURES_DIR, MODEL_SEEDS, RESULTS_DIR, RobotConfig, model_dir
from navigation.maps import FIXED_LAYOUTS, make_test_maps
from navigation.policy import load_trained_policy
from navigation.simulation import simulate_apf_smc, simulate_ppo
from navigation.storage import read_rows

ROBOT = RobotConfig()
COLUMN_WIDTH = 3.37
LINE_STYLES = ("-", "--", ":")
BLUE, ORANGE, TEAL = "#257de0", "#f47230", "#00a383"
GREEN, YELLOW, RED = "#008a17", "#f2a600", "#ec4647"
INK, GREY, LIGHT_GREY = "#191919", "#555555", "#c9c9c9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.titlelocation": "left",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.edgecolor": "#999999",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
})


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=400)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)


def draw_obstacles(ax, obstacles):
    for x, y, radius in obstacles:
        ax.add_patch(Circle((x, y), radius, fc=LIGHT_GREY, ec="none"))
        ax.add_patch(Circle((x, y), radius + ROBOT.robot_radius, fill=False,
                            ec="#777777", ls="--", lw=0.6))


def draw_paths(ax, layout, models):
    start, goal, obstacles = layout
    draw_obstacles(ax, obstacles)
    points = [np.array([start[:2], goal])]
    for seed, model, style in zip(MODEL_SEEDS, models, LINE_STYLES):
        result = simulate_ppo(model, layout, ROBOT)
        path = result.trajectory[:, :2]
        points.append(path)
        ax.plot(*path.T, color=ORANGE, lw=1.1, ls=style, label=f"PPO, seed {seed}")
        if result.collision:
            ax.plot(*path[-1], "X", color=RED, ms=6, mec="white", mew=0.5, zorder=6,
                    label="Collision")
    result = simulate_apf_smc(layout, ROBOT)
    path = result.trajectory[:, :2]
    points.append(path)
    ax.plot(*path.T, color=BLUE, lw=1.7, label="APF-SMC")
    if not result.success:
        ax.plot(*path[-1], "x", color=BLUE, ms=6, mew=1.8, zorder=6)
    ax.plot(*start[:2], "o", color=INK, ms=4, label="Start")
    ax.plot(*goal, "*", color=INK, ms=7.5, label="Target")
    ax.set_aspect("equal")
    return np.vstack(points), result


def shared_legend(fig, axes, columns):
    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), ncol=columns, loc="lower center",
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.0, handlelength=1.7)


def plot_paths(models):
    fig = plt.figure(figsize=(COLUMN_WIDTH, 3.55))
    axes = [fig.add_axes([0.125, 0.60, 0.405, 0.34]),
            fig.add_axes([0.585, 0.60, 0.405, 0.34]),
            fig.add_axes([0.125, 0.235, 0.865, 0.27])]
    for ax, letter, test, limit in zip(axes, "abc", (4, 8, 6), (3.1, 3.1, 1.3)):
        _, apf = draw_paths(ax, FIXED_LAYOUTS[test - 1], models)
        if not apf.success:
            ax.annotate("stops", apf.trajectory[-1, :2], (-3.6, -1.6),
                        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6})
        ax.set(xlim=(-4, 4), ylim=(-limit, limit))
        ax.set_title(f"({letter}) Test {test}", pad=3)
    for ax in axes[:2]:
        ax.set_xticks([-3, 0, 3])
    axes[0].set_ylabel("y (m)", labelpad=1)
    axes[1].set_yticklabels([])
    axes[2].set_xlabel("x (m)", labelpad=1)
    axes[2].set_ylabel("y (m)", labelpad=1)
    shared_legend(fig, axes[:1], 3)
    save(fig, "fig3_paths")


def reward_curves(steps, window=200):
    curves = []
    for seed in MODEL_SEEDS:
        rows = read_rows(model_dir(seed) / "episodes.csv")
        reward = np.array([float(row["reward"]) for row in rows])
        finished = np.cumsum([int(row["length"]) for row in rows])
        average = np.convolve(reward, np.ones(window) / window, "valid")
        curves.append(np.interp(steps, finished[window - 1:], average))
    return np.array(curves)


def plot_band(ax, x, values, color, **style):
    ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=0.18, lw=0)
    ax.plot(x, values.mean(0), color=color, **style)


def plot_training():
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 2.8), sharex=True,
                                      height_ratios=[1, 1.25])
    steps = np.linspace(2.9e5, 2.99e6, 300)
    plot_band(top, steps / 1e6, reward_curves(steps), ORANGE)
    top.set(ylabel="Episode reward", ylim=(0, 30),
            title="(a) Training, moving average of 200 episodes")

    runs = [read_rows(model_dir(seed) / "validation.csv") for seed in MODEL_SEEDS]
    steps = np.array([int(row["timesteps"]) for row in runs[0]]) / 1e6
    for key, color, label, marker in (("random_success", BLUE, "Random maps", "o"),
                                      ("blocked_success", TEAL, "Blocked maps", "s")):
        values = np.array([[float(row[key]) / 2 for row in rows] for rows in runs])
        plot_band(bottom, steps, values, color, marker=marker, ms=3.2, label=label)
    bottom.set(xlabel="Training steps (million)", ylabel="Success (%)", xlim=(0.1, 3.1),
               ylim=(60, 101), title="(b) Validation")
    bottom.legend(loc="lower right", ncol=2)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig4_training")


def outcome_shares(runs, kind, controller):
    selected = [[row["status"] for row in rows
                 if row["type"] == kind and row["controller"] == controller] for rows in runs]
    return [100 * np.mean([[status == name for status in run] for run in selected])
            for name in ("success", "timeout", "collision")]


def plot_outcomes():
    runs = [read_rows(model_dir(seed) / "random_test_results.csv") for seed in MODEL_SEEDS]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.0))
    ticks, labels, y = [], [], 0.0
    for kind in ("random", "blocked"):
        ax.text(0, y - 0.62, f"{kind.capitalize()} maps", fontsize=8, weight="bold", va="center")
        for controller in ("APF-SMC", "PPO"):
            shares = outcome_shares(runs, kind, controller)
            left = 0
            for share, color, text_color in zip(shares, (GREEN, YELLOW, RED),
                                                ("white", INK, INK)):
                ax.barh(y, share, left=left, color=color, height=0.66, ec="white", lw=1)
                if share > 6:
                    ax.text(left + share / 2, y, f"{share:.1f}%", ha="center", va="center",
                            color=text_color, fontsize=7.5)
                left += share
            ax.text(102, y, f"{shares[2]:.1f}%" if shares[2] else "0%", va="center", fontsize=7.5)
            ticks.append(y)
            labels.append(controller)
            y += 1
        y += 0.75
    ax.text(102, -0.62, "Collision", fontsize=7.5, va="center")
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 100), ylim=(y - 1.2, -0.95), xlabel="Share of 200 maps (%)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend([Rectangle((0, 0), 1, 1, color=color) for color in (GREEN, YELLOW, RED)],
              ["Success", "Timeout", "Collision"], ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), columnspacing=1, handlelength=1.1)
    fig.subplots_adjust(0.16, 0.2, 0.84, 0.87)
    save(fig, "fig5_outcomes")


def plot_cumulative(ax, values, **style):
    values = np.sort(values)
    share = 100 * np.arange(1, len(values) + 1) / len(values)
    ax.step(np.r_[0, values], np.r_[0, share], where="post", **style)


def plot_clearance():
    rows = [row for row in read_rows(RESULTS_DIR / "clearance_new_maps.csv")
            if row["type"] == "blocked" and row["apf_status"] == "success"]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
    ax.axvspan(0, 2, color="#e9e9e9", lw=0)
    for seed, style in zip(MODEL_SEEDS, LINE_STYLES):
        solved = [row for row in rows if row[f"ppo{seed}_status"] == "success"]
        plot_cumulative(ax, [float(row[f"ppo{seed}_cm"]) for row in solved], color=ORANGE,
                        ls=style, lw=1.3, label=f"PPO, seed {seed}")
        if seed == MODEL_SEEDS[0]:
            apf = [float(row["apf_cm"]) for row in solved]
    plot_cumulative(ax, apf, color=BLUE, lw=1.8, label="APF-SMC")
    ax.annotate("< 2 cm", (1.6, 90), (4.2, 90), va="center",
                arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6})
    ax.set(xlim=(0, 60), ylim=(0, 101), xlabel="Minimum clearance (cm)",
           ylabel="Share of maps (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig6_clearance")


def plot_forces():
    rows = [row for row in read_rows(RESULTS_DIR / "test4_forces.csv") if float(row["t_s"]) <= 15]
    seconds = [float(row["t_s"]) for row in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 2.4), sharex=True,
                                      height_ratios=[1.6, 1])
    for key, color, label in (("f_att", BLUE, "Attractive"), ("f_rep", ORANGE, "Repulsive"),
                              ("f_total", TEAL, "Resultant")):
        top.plot(seconds, [float(row[key]) for row in rows], color=color, label=label)
    top.set(ylabel="Force", ylim=(0, 8.6), yticks=[0, 2, 4, 6, 8])
    top.legend(ncol=3, loc="upper center", columnspacing=1, handlelength=1.4)
    bottom.plot(seconds, [float(row["v_mps"]) for row in rows], color=INK)
    bottom.set(xlabel="Time (s)", ylabel="v (m/s)", xlim=(0, 15), ylim=(0, 0.34),
               yticks=[0, 0.1, 0.2, 0.3])
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.5)
    save(fig, "fig7_forces")


def plot_collisions(models):
    maps = make_test_maps()
    fig = plt.figure(figsize=(COLUMN_WIDTH, 2.35))
    axes = [fig.add_axes([0.115, 0.32, 0.4, 0.58]), fig.add_axes([0.585, 0.32, 0.4, 0.58])]
    for ax, letter, number in zip(axes, "ab", (329, 222)):
        points, _ = draw_paths(ax, maps[number - 1], models)
        low, high = points.min(0), points.max(0)
        center, half = (low + high) / 2, max((high - low).max() / 2 + 0.45, 1.2)
        ax.set(xlim=(center[0] - half, center[0] + half),
               ylim=(center[1] - half, center[1] + half))
        ax.set_title(f"({letter}) Map {number}", pad=3)
        ax.set_xlabel("x (m)", labelpad=1)
        ax.xaxis.set_major_locator(plt.MultipleLocator(2))
        ax.yaxis.set_major_locator(plt.MultipleLocator(2))
    axes[0].set_ylabel("y (m)", labelpad=1)
    shared_legend(fig, axes, 4)
    save(fig, "fig8_collisions")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = [load_trained_policy(seed) for seed in MODEL_SEEDS]
    plot_paths(models)
    plot_training()
    plot_outcomes()
    plot_clearance()
    plot_forces()
    plot_collisions(models)
    print(f"Figures saved in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
