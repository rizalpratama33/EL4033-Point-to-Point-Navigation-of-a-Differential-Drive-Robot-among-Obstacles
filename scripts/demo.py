import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

if any(arg.startswith("--save") for arg in sys.argv):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon

from navigation.config import MODEL_SEEDS, RAY_ANGLES, RobotConfig
from navigation.maps import FIXED_LAYOUTS, make_test_maps
from navigation.metrics import path_clearances
from navigation.policy import load_trained_policy
from navigation.sensing import sense_ranges
from navigation.simulation import simulate_apf_smc, simulate_ppo

BLUE, ORANGE = "#1f6fd1", "#e8622a"
GREEN, AMBER, RED = "#0a7d2c", "#a86400", "#c9302c"
INK, GREY = "#1a1a1a", "#5f5f5f"
FPS = 30
HOLD_SECONDS = 3
BODY_SHAPE = ((-0.62, -0.42), (0.40, -0.42), (0.74, 0.0), (0.40, 0.42), (-0.62, 0.42))
WHEEL_SHAPE = ((-0.24, -0.13), (0.24, -0.13), (0.24, 0.13), (-0.24, 0.13))
WHEEL_CENTERS = ((-0.38, -0.62), (0.38, -0.62), (-0.38, 0.62), (0.38, 0.62))
INFO_COLUMNS = ((0.0, "Time"), (0.31, "Distance to target"), (0.66, "Closest gap so far"))
SCENES = {
    "test4": ("Test 4: three obstacles close to the straight path", 3),
    "test6": ("Test 6: three obstacles, robot starts facing backwards", 3),
    "map329": ("Map 329: one of the 400 new test maps", 2),
}


def load_layout(scene):
    if scene == "map329":
        return make_test_maps()[328]
    return FIXED_LAYOUTS[{"test4": 3, "test6": 5}[scene]]


class RobotPanel:
    def __init__(self, axes, name, color, stuck_text, result, layout, robot, limits):
        self.map_ax, self.info_ax, self.status_ax = axes
        self.color = color
        self.stuck_text = stuck_text
        self.result = result
        self.robot = robot
        self.trajectory = result.trajectory
        self.last_step = len(self.trajectory) - 1
        self.start, self.goal, self.obstacles = layout
        clearance = path_clearances(self.trajectory, self.obstacles, robot)
        self.closest_cm = 100 * np.maximum(np.minimum.accumulate(clearance), 0)
        self._draw_map(name, limits)
        self._create_robot()
        self._create_labels()

    def _draw_map(self, name, limits):
        ax = self.map_ax
        ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[])
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=24, weight="bold", color=self.color, pad=10)
        for spine in ax.spines.values():
            spine.set_color("#bbbbbb")
        for x, y, radius in self.obstacles:
            ax.add_patch(Circle((x, y), radius, fc="#c4c4c4", ec="none"))
            ax.add_patch(Circle((x, y), radius + self.robot.robot_radius, fill=False,
                                ec="#777777", ls="--", lw=1.2))
        ax.plot(*self.start[:2], "o", color=INK, ms=8)
        ax.plot(*self.goal, "*", color=INK, ms=22)

    def _create_robot(self):
        ax = self.map_ax
        self.rays = [ax.plot([], [], color=ORANGE, lw=1.2, alpha=0.55, animated=True)[0]
                     for _ in RAY_ANGLES]
        self.trail = ax.plot([], [], color=self.color, lw=3.5, solid_capstyle="round",
                             animated=True)[0]
        self.outline = ax.add_patch(Circle((0, 0), self.robot.robot_radius, fc="white", ec=INK,
                                           lw=1.5, zorder=5, animated=True))
        self.wheels = [ax.add_patch(Polygon(np.zeros((4, 2)), fc=INK, zorder=6, animated=True))
                       for _ in WHEEL_CENTERS]
        self.body = ax.add_patch(Polygon(np.zeros((5, 2)), fc=self.color, zorder=7,
                                         animated=True))
        self.crash_mark = ax.plot([], [], "X", color=RED, ms=24, mec="white", mew=2, zorder=8,
                                  animated=True)[0]

    def _create_labels(self):
        self.info = []
        for x, label in INFO_COLUMNS:
            self.info_ax.text(x, 0.98, label, fontsize=14, color=GREY, va="center")
            self.info.append(self.info_ax.text(x, 0.52, "", fontsize=21, color=INK, va="center",
                                               animated=True))
        self.status = self.status_ax.text(
            0.5, 0.5, "", fontsize=20, weight="bold", ha="center", va="center", color="white",
            animated=True, bbox={"boxstyle": "square,pad=0.45", "fc": GREY, "ec": "none"})

    def artists(self):
        return [*self.rays, self.trail, self.outline, *self.wheels, self.body, self.crash_mark,
                *self.info, self.status]

    def update(self, step):
        step = min(step, self.last_step)
        pose = self.trajectory[step]
        self._move_robot(pose)
        self._move_rays(pose)
        self.trail.set_data(*self.trajectory[:step + 1, :2].T)
        self._update_info(step, pose)
        self._update_status(step, pose)

    def _move_robot(self, pose):
        x, y, theta = pose
        cos, sin = math.cos(theta), math.sin(theta)
        rotation = np.array([[cos, sin], [-sin, cos]])
        radius = self.robot.robot_radius

        def place(points):
            return radius * np.asarray(points) @ rotation + (x, y)

        self.outline.center = (x, y)
        self.body.set_xy(place(BODY_SHAPE))
        for wheel, center in zip(self.wheels, WHEEL_CENTERS):
            wheel.set_xy(place(np.add(WHEEL_SHAPE, center)))

    def _move_rays(self, pose):
        x, y, theta = pose
        ranges = sense_ranges(pose, self.obstacles, self.robot)
        for ray, angle, distance in zip(self.rays, RAY_ANGLES, ranges):
            detected = distance < self.robot.sensor_max_range
            length = distance if detected else 0.45
            ray.set_data([x, x + length * math.cos(theta + angle)],
                         [y, y + length * math.sin(theta + angle)])
            ray.set_linestyle("-" if detected else ":")

    def _update_info(self, step, pose):
        gap = self.closest_cm[step]
        if gap == 0:
            gap_text = "0 cm"
        elif gap < 0.1:
            gap_text = "< 0.1 cm"
        else:
            gap_text = f"{gap:.1f} cm"
        distance = math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1])
        self.info[0].set_text(f"{step * self.robot.dt:.1f} s")
        self.info[1].set_text(f"{distance:.2f} m")
        self.info[2].set_text(gap_text)
        self.info[2].set_color(RED if gap < 2 else INK)

    def _is_stationary(self, step):
        window = round(2 / self.robot.dt)
        if step <= window:
            return False
        moved = self.trajectory[step, :2] - self.trajectory[step - window, :2]
        return np.hypot(*moved) < 0.02

    def _update_status(self, step, pose):
        seconds = self.last_step * self.robot.dt
        if step == self.last_step and self.result.success:
            text, color = f"Target reached in {seconds:.1f} s", GREEN
        elif step == self.last_step and self.result.collision:
            text, color = f"Collision after {seconds:.1f} s", RED
            self.crash_mark.set_data([pose[0]], [pose[1]])
        elif step == self.last_step:
            text, color = f"Failed: {seconds:.0f} s time limit", AMBER
        elif self._is_stationary(step):
            text, color = self.stuck_text, AMBER
        else:
            text, color = "Driving", GREY
        self.status.set_text(text)
        self.status.get_bbox_patch().set_facecolor(color)


def view_limits(results, obstacles, aspect):
    points = [result.trajectory[:, :2] for result in results]
    points += [np.array([[x - r, y - r], [x + r, y + r]]) for x, y, r in obstacles]
    points = np.vstack(points)
    low, high = points.min(0) - 0.4, points.max(0) + 0.4
    center, (width, height) = (low + high) / 2, high - low
    width, height = max(width, height * aspect), max(height, width / aspect)
    return ((center[0] - width / 2, center[0] + width / 2),
            (center[1] - height / 2, center[1] + height / 2))


def build_scene(scene, model, seed, robot):
    title, speed = SCENES[scene]
    layout = load_layout(scene)
    results = {"APF-SMC": simulate_apf_smc(layout, robot),
               "PPO": simulate_ppo(model, layout, robot)}
    for name, result in results.items():
        print(f"{scene}: {name} {result.status} at {result.time_s:.2f} s")

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    fig.text(0.03, 0.945, title, fontsize=27, weight="bold", color=INK, va="center")
    fig.text(0.97, 0.945, f"{speed}× real time", fontsize=18, color=GREY, va="center", ha="right")

    width, height = 0.455, 0.60
    limits = view_limits(results.values(), layout[2], (width * 16) / (height * 9))
    panels = []
    for left, name, label, color, stuck_text in (
            (0.03, "APF-SMC", "APF-SMC", BLUE, "Stuck in a local minimum"),
            (0.515, "PPO", f"PPO (seed {seed})", ORANGE, "Not moving")):
        axes = (fig.add_axes([left, 0.245, width, height]),
                fig.add_axes([left + 0.02, 0.12, width - 0.02, 0.10]),
                fig.add_axes([left, 0.03, width, 0.10]))
        axes[1].axis("off")
        axes[2].axis("off")
        panels.append(RobotPanel(axes, label, color, stuck_text, results[name], layout, robot,
                                 limits))

    steps_per_frame = speed / FPS / robot.dt
    frames = math.ceil(max(panel.last_step for panel in panels) / steps_per_frame) + 1

    def draw(frame):
        for panel in panels:
            panel.update(round(frame * steps_per_frame))
        return [artist for panel in panels for artist in panel.artists()]

    return fig, draw, frames


def save_video(path, fig, draw, frames, ffmpeg):
    canvas = fig.canvas
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    width, height = canvas.get_width_height()
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE)
    image = b""
    for frame in range(frames):
        canvas.restore_region(background)
        for artist in draw(frame):
            fig.draw_artist(artist)
        image = bytes(canvas.buffer_rgba())
        encoder.stdin.write(image)
    for _ in range(HOLD_SECONDS * FPS):
        encoder.stdin.write(image)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"Saved {path}")


def join_videos(files, path, ffmpeg):
    listing = path.with_suffix(".txt")
    listing.write_text("".join(f"file '{file.name}'\n" for file in files), encoding="utf-8")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing),
                    "-c", "copy", str(path)], check=True)
    listing.unlink()
    print(f"Saved {path}")


def play(scenes, model, seed, robot):
    for scene in scenes:
        fig, draw, frames = build_scene(scene, model, seed, robot)
        animation = FuncAnimation(fig, draw, frames=frames, interval=1000 / FPS, blit=True,
                                  repeat=False)
        plt.show()
        del animation


def export(scenes, model, seed, robot, out):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg was not found. Install it, or run the demo without --save.")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for scene in scenes:
        fig, draw, frames = build_scene(scene, model, seed, robot)
        files.append(out / f"demo_{scene}.mp4")
        save_video(files[-1], fig, draw, frames, ffmpeg)
        plt.close(fig)
    if len(files) > 1:
        join_videos(files, out / "demo_all.mp4", ffmpeg)


def main():
    parser = argparse.ArgumentParser(description="Animate APF-SMC and PPO side by side")
    parser.add_argument("--scene", choices=[*SCENES, "all"], default="all")
    parser.add_argument("--seed", type=int, choices=MODEL_SEEDS, default=1,
                        help="trained PPO model to use")
    parser.add_argument("--save", type=Path, metavar="FOLDER",
                        help="write MP4 files instead of opening a window")
    args = parser.parse_args()

    robot, model = RobotConfig(), load_trained_policy(args.seed)
    scenes = list(SCENES) if args.scene == "all" else [args.scene]
    if args.save:
        export(scenes, model, args.seed, robot, args.save)
    else:
        play(scenes, model, args.seed, robot)


if __name__ == "__main__":
    main()
