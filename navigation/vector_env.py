import math

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from .config import RAY_ANGLES, RewardConfig, RobotConfig
from .environment import DISTANCE_SCALE, MAX_SCALED_DISTANCE, PointGoalObstacleEnv
from .kinematics import control_effort
from .maps import MapSampler

MAX_OBSTACLES = 8
EMPTY_SLOT = (1e6, 1e6, 0.0)


class VectorNavigationEnv(VecEnv):
    def __init__(self, n, robot=None, blocked_share=0.0, seed=0):
        self.robot = robot or RobotConfig()
        self.reward = RewardConfig()
        self.sampler = MapSampler(self.robot, blocked_share)
        super().__init__(n, self.sampler.env.observation_space, self.sampler.env.action_space)
        self.poses = np.zeros((n, 3))
        self.goals = np.zeros((n, 2))
        self.obstacles = np.zeros((n, MAX_OBSTACLES, 3))
        self.steps = np.zeros(n, int)
        self.returns = np.zeros(n)
        self.actions = np.zeros((n, 2))
        self.rng = np.random.default_rng(seed)
        self.episodes = []

    def set_map(self, index, layout):
        pose, goal, obstacles = layout
        self.poses[index], self.goals[index] = pose, goal
        self.obstacles[index] = EMPTY_SLOT
        for slot, obstacle in enumerate(obstacles):
            self.obstacles[index, slot] = obstacle
        self.steps[index] = 0
        self.returns[index] = 0

    def set_maps(self, layouts):
        for index, layout in enumerate(layouts):
            self.set_map(index, layout)

    def distances(self):
        offset = self.goals - self.poses[:, :2]
        return np.hypot(offset[:, 0], offset[:, 1])

    def clearances(self):
        offset = self.obstacles[:, :, :2] - self.poses[:, None, :2]
        gaps = (np.hypot(offset[..., 0], offset[..., 1])
                - self.obstacles[..., 2] - self.robot.robot_radius)
        return gaps.min(1)

    def sense(self):
        max_range = self.robot.sensor_max_range
        angles = self.poses[:, 2:3] + RAY_ANGLES
        cos, sin = np.cos(angles)[:, :, None], np.sin(angles)[:, :, None]
        offset = self.obstacles[:, :, :2] - self.poses[:, None, :2]
        dx, dy = offset[:, None, :, 0], offset[:, None, :, 1]
        radius_sq = (self.obstacles[:, None, :, 2] + self.robot.robot_radius) ** 2
        projection = dx * cos + dy * sin
        perpendicular_sq = dx * dx + dy * dy - projection * projection
        hit = projection - np.sqrt(np.maximum(0, radius_sq - perpendicular_sq))
        missed = (projection <= 0) | (perpendicular_sq > radius_sq)
        hit = np.where(missed, max_range, np.maximum(hit, 0))
        return np.minimum(hit.min(2), max_range).astype(np.float32)

    def observe(self, ranges):
        offset = self.goals - self.poses[:, :2]
        alpha = np.arctan2(offset[:, 1], offset[:, 0]) - self.poses[:, 2]
        return np.column_stack([
            np.clip(self.distances() / DISTANCE_SCALE, 0, MAX_SCALED_DISTANCE),
            np.sin(alpha),
            np.cos(alpha),
            np.clip(ranges / self.robot.sensor_max_range, 0, 1),
        ]).astype(np.float32)

    def reset(self):
        self.set_maps(self.sampler(self.rng) for _ in range(self.num_envs))
        return self.observe(self.sense())

    def step_async(self, actions):
        self.actions = np.clip(np.asarray(actions, dtype=np.float32), -1, 1).astype(float)

    def advance(self):
        robot, weights = self.robot, self.reward
        distance_before = self.distances()
        v = (self.actions[:, 0] + 1) * 0.5 * robot.max_linear_speed
        omega = self.actions[:, 1] * robot.max_angular_speed
        theta_mid = self.poses[:, 2] + 0.5 * omega * robot.dt
        self.poses[:, 0] += v * np.cos(theta_mid) * robot.dt
        self.poses[:, 1] += v * np.sin(theta_mid) * robot.dt
        self.poses[:, 2] = ((self.poses[:, 2] + omega * robot.dt + math.pi)
                            % (2 * math.pi) - math.pi)
        self.steps += 1

        distance_after = self.distances()
        ranges = self.sense()
        offset = self.obstacles[:, :, :2] - self.poses[:, None, :2]
        contact = self.obstacles[..., 2] + robot.robot_radius
        collision = (np.hypot(offset[..., 0], offset[..., 1]) <= contact).any(1)
        success = distance_after <= robot.goal_tolerance

        proximity = np.maximum(0, weights.proximity_range - ranges.min(1))
        reward = (weights.progress * (distance_before - distance_after)
                  - weights.step_penalty
                  - weights.effort * control_effort(v, omega, robot)
                  - weights.proximity * proximity
                  - weights.collision * collision
                  + weights.success * success)
        return self.observe(ranges), reward, success, collision

    def step_wait(self):
        observation, reward, success, collision = self.advance()
        self.returns += reward
        terminated = success | collision
        truncated = (self.steps >= self.robot.max_episode_steps) & ~terminated
        done = terminated | truncated
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            episode = {"r": float(self.returns[i]), "l": int(self.steps[i]), "t": 0.0}
            self.episodes.append((episode["r"], episode["l"], bool(success[i]),
                                  bool(collision[i])))
            infos[i] = {"episode": episode,
                        "terminal_observation": observation[i].copy(),
                        "TimeLimit.truncated": bool(truncated[i])}
            self.set_map(i, self.sampler(self.rng))
        if done.any():
            observation = self.observe(self.sense())
        return observation, reward.astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def simulator_difference(robot=None, episodes=10):
    robot = robot or RobotConfig()
    rng = np.random.default_rng(0)
    largest = 0.0
    for seed in range(episodes):
        reference = PointGoalObstacleEnv(robot)
        observation, _ = reference.reset(seed=seed)
        vectorized = VectorNavigationEnv(1, robot)
        vectorized.set_map(0, (reference.pose, reference.goal, reference.obstacles))
        done = False
        while not done:
            turn = 2 * math.atan2(observation[1], observation[2]) + 0.3 * rng.normal()
            action = np.array([rng.uniform(0, 1), np.clip(turn, -1, 1)], dtype=np.float32)
            observation, reward, terminated, truncated, info = reference.step(action)
            vectorized.step_async(action[None])
            other, other_reward, success, collision = vectorized.advance()
            if success[0] != info["success"] or collision[0] != info["collision"]:
                raise RuntimeError("The two simulators end an episode differently")
            largest = max(largest, float(np.abs(other[0] - observation).max()),
                          abs(reward - other_reward[0]))
            done = terminated or truncated
    return largest
