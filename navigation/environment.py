import math

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from .config import RAY_ANGLES, RewardConfig, RobotConfig
from .kinematics import control_effort, goal_errors, integrate_pose
from .sensing import is_collision, sense_ranges

DISTANCE_SCALE = 6.0
MAX_SCALED_DISTANCE = 1.5


def build_observation(pose, goal, ranges, robot):
    distance, _, alpha = goal_errors(pose, goal)
    return np.array([
        np.clip(distance / DISTANCE_SCALE, 0.0, MAX_SCALED_DISTANCE),
        math.sin(alpha),
        math.cos(alpha),
        *np.clip(ranges / robot.sensor_max_range, 0.0, 1.0),
    ], dtype=np.float32)


def scale_action(action, robot):
    action = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
    v = (float(action[0]) + 1.0) * 0.5 * robot.max_linear_speed
    omega = float(action[1]) * robot.max_angular_speed
    return v, omega


class PointGoalObstacleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, robot=None, coordinate_limit=4.0, n_obstacles=5):
        super().__init__()
        self.robot = robot or RobotConfig()
        self.reward = RewardConfig()
        self.coordinate_limit = coordinate_limit
        self.n_obstacles = n_obstacles
        self.pose = np.zeros(3, dtype=np.float64)
        self.goal = np.zeros(2, dtype=np.float64)
        self.obstacles = []
        self.steps = 0
        n_rays = len(RAY_ANGLES)
        self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = Box(
            low=np.array([0.0, -1.0, -1.0] + [0.0] * n_rays, dtype=np.float32),
            high=np.array([MAX_SCALED_DISTANCE, 1.0, 1.0] + [1.0] * n_rays, dtype=np.float32),
            dtype=np.float32)

    def _random_obstacles(self):
        limit = self.coordinate_limit
        obstacles = []
        for _ in range(self.n_obstacles):
            for _ in range(200):
                ox, oy = self.np_random.uniform(-limit, limit, size=2)
                radius = self.np_random.uniform(0.18, 0.38)
                if math.hypot(ox, oy) < 0.8:
                    continue
                if any(math.hypot(ox - x, oy - y) < radius + r + 0.35 for x, y, r in obstacles):
                    continue
                obstacles.append((float(ox), float(oy), float(radius)))
                break
        return obstacles

    def _random_free_point(self, away_from=None, min_distance=0.6):
        limit = self.coordinate_limit
        for _ in range(500):
            point = self.np_random.uniform(-limit, limit, size=2)
            if away_from is not None and np.linalg.norm(point - away_from) < min_distance:
                continue
            if any(np.linalg.norm(point - np.array([x, y])) < r + self.robot.robot_radius + 0.35
                   for x, y, r in self.obstacles):
                continue
            return point
        raise RuntimeError("No free point found. Use fewer obstacles or a larger map.")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "obstacles" in options:
            self.obstacles = [tuple(map(float, o)) for o in options["obstacles"]]
        else:
            self.obstacles = self._random_obstacles()

        if "pose" in options:
            self.pose = np.asarray(options["pose"], dtype=np.float64).copy()
        else:
            x, y = self._random_free_point()
            self.pose = np.array([x, y, self.np_random.uniform(-math.pi, math.pi)])

        if "goal" in options:
            self.goal = np.asarray(options["goal"], dtype=np.float64).copy()
        else:
            self.goal = np.asarray(self._random_free_point(self.pose[:2], 1.0), dtype=np.float64)

        self.steps = 0
        ranges = sense_ranges(self.pose, self.obstacles, self.robot)
        return build_observation(self.pose, self.goal, ranges, self.robot), self._info(False)

    def _info(self, success):
        return {
            "distance": goal_errors(self.pose, self.goal)[0],
            "success": bool(success),
            "collision": is_collision(self.pose, self.obstacles, self.robot),
        }

    def step(self, action):
        robot, weights = self.robot, self.reward
        v, omega = scale_action(action, robot)
        distance_before = goal_errors(self.pose, self.goal)[0]
        self.pose = integrate_pose(self.pose, v, omega, robot.dt)
        self.steps += 1

        distance_after = goal_errors(self.pose, self.goal)[0]
        ranges = sense_ranges(self.pose, self.obstacles, robot)
        success = distance_after <= robot.goal_tolerance
        info = self._info(success)

        reward = (weights.progress * (distance_before - distance_after)
                  - weights.step_penalty
                  - weights.effort * control_effort(v, omega, robot)
                  - weights.proximity * max(0.0, weights.proximity_range - float(np.min(ranges))))
        if info["collision"]:
            reward -= weights.collision
        if success:
            reward += weights.success

        terminated = bool(success or info["collision"])
        truncated = bool(self.steps >= robot.max_episode_steps and not terminated)
        observation = build_observation(self.pose, self.goal, ranges, robot)
        return observation, float(reward), terminated, truncated, info
