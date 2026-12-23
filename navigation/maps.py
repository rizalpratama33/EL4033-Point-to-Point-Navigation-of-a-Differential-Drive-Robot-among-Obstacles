import math

import numpy as np

from .config import MAPS_PER_TYPE, TEST_SEED
from .environment import PointGoalObstacleEnv

FIXED_LAYOUTS = [
    ((0.0, 0.0, 0.0), (4.0, 0.0),
     [(2.0, 0.45, 0.35)]),
    ((0.0, 0.0, 0.2), (4.0, 2.0),
     [(1.7, 0.5, 0.30), (2.8, 1.25, 0.32)]),
    ((-3.0, -2.0, 0.3), (3.0, 2.0),
     [(-1.0, -0.4, 0.35), (1.0, 0.8, 0.35)]),
    ((-3.0, 1.5, -0.2), (3.0, -1.5),
     [(-1.0, 0.5, 0.35), (0.8, -0.1, 0.40), (1.8, -0.7, 0.30)]),
    ((-2.5, -2.5, 1.0), (2.5, 2.5),
     [(-0.8, -0.7, 0.35), (0.8, 0.8, 0.35)]),
    ((-3.5, 0.0, math.pi), (3.5, 0.0),
     [(-1.8, 0.5, 0.30), (0.0, -0.45, 0.35), (1.8, 0.5, 0.30)]),
    ((0.0, -3.0, math.pi / 2), (0.0, 3.0),
     [(-0.45, -1.2, 0.30), (0.5, 0.8, 0.35)]),
    ((-3.0, 2.5, -0.5), (3.0, -2.5),
     [(-1.0, 1.1, 0.35), (0.0, 0.0, 0.40), (1.0, -1.1, 0.35)]),
    ((2.5, -3.0, 2.2), (-2.5, 3.0),
     [(0.8, -1.0, 0.35), (-0.7, 1.0, 0.35)]),
    ((-3.2, -1.0, 0.7), (3.2, 1.0),
     [(-1.2, -0.1, 0.35), (1.3, 0.3, 0.35)]),
]


def blocked_map(rng):
    while True:
        start, goal = rng.uniform(-4, 4, 2), rng.uniform(-4, 4, 2)
        length = np.linalg.norm(goal - start)
        if length >= 3:
            break
    along = (goal - start) / length
    across = np.array([-along[1], along[0]])

    obstacles = []
    for _ in range(rng.integers(1, 4)):
        for _ in range(50):
            center = (start + along * rng.uniform(0.8, length - 0.8)
                      + across * rng.uniform(-0.6, 0.6))
            radius = rng.uniform(0.18, 0.40)
            to_ends = min(np.linalg.norm(center - start), np.linalg.norm(center - goal))
            if to_ends < radius + 0.45:
                continue
            if any(np.hypot(center[0] - x, center[1] - y) < radius + r + 0.35
                   for x, y, r in obstacles):
                continue
            obstacles.append((float(center[0]), float(center[1]), float(radius)))
            break
    pose = np.array([start[0], start[1], rng.uniform(-np.pi, np.pi)])
    return pose, goal, obstacles


class MapSampler:
    def __init__(self, robot=None, blocked_share=0.0):
        self.env = PointGoalObstacleEnv(robot)
        self.blocked_share = blocked_share

    def __call__(self, rng):
        if rng.random() < self.blocked_share:
            return blocked_map(rng)
        self.env.reset(seed=int(rng.integers(2**31)))
        return self.env.pose, self.env.goal, self.env.obstacles


def make_maps(seed, per_type=MAPS_PER_TYPE):
    rng = np.random.default_rng(seed)
    sample_random = MapSampler()
    return ([sample_random(rng) for _ in range(per_type)]
            + [blocked_map(rng) for _ in range(per_type)])


def make_test_maps():
    return make_maps(TEST_SEED, MAPS_PER_TYPE)


def is_line_blocked(layout, robot):
    pose, goal, obstacles = layout
    start, goal = np.array(pose[:2]), np.array(goal)
    length = np.linalg.norm(goal - start)
    along = (goal - start) / length
    for x, y, radius in obstacles:
        offset = np.array([x, y]) - start
        nearest = along * np.clip(offset @ along, 0, length)
        if np.linalg.norm(offset - nearest) <= radius + robot.robot_radius:
            return True
    return False
