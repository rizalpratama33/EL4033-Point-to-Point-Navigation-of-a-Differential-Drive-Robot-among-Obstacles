import time
from dataclasses import dataclass

import numpy as np

from .apf_smc import APFSMCController
from .environment import build_observation, scale_action
from .kinematics import control_effort, goal_errors, integrate_pose
from .sensing import add_range_noise, is_collision, sense_ranges
from .vector_env import VectorNavigationEnv


@dataclass
class EpisodeResult:
    status: str
    final_error: float
    time_s: float
    path_length: float
    control_effort: float
    controller_ms: float
    trajectory: np.ndarray

    @property
    def success(self):
        return self.status == "success"

    @property
    def collision(self):
        return self.status == "collision"


def _run_episode(layout, robot, command):
    start, goal, obstacles = layout
    pose = np.asarray(start, dtype=np.float64).copy()
    goal = np.asarray(goal, dtype=np.float64)
    trajectory, durations = [pose.copy()], []
    path_length = effort = 0.0
    status = "timeout"

    for _ in range(robot.max_episode_steps):
        v, omega, duration = command(pose, goal, obstacles)
        durations.append(duration)
        next_pose = integrate_pose(pose, v, omega, robot.dt)
        path_length += float(np.linalg.norm(next_pose[:2] - pose[:2]))
        effort += control_effort(v, omega, robot) * robot.dt
        pose = next_pose
        trajectory.append(pose.copy())

        if is_collision(pose, obstacles, robot):
            status = "collision"
            break
        if goal_errors(pose, goal)[0] <= robot.goal_tolerance:
            status = "success"
            break

    return EpisodeResult(
        status=status,
        final_error=goal_errors(pose, goal)[0],
        time_s=len(durations) * robot.dt,
        path_length=path_length,
        control_effort=effort,
        controller_ms=1000.0 * float(np.mean(durations)),
        trajectory=np.asarray(trajectory))


def simulate_apf_smc(layout, robot, config=None, sigma=0, rng=None):
    controller = APFSMCController(robot, config)

    def command(pose, goal, obstacles):
        ranges = add_range_noise(sense_ranges(pose, obstacles, robot), sigma, rng, robot)
        started = time.perf_counter()
        v, omega, _ = controller.compute(pose, goal, ranges)
        return v, omega, time.perf_counter() - started

    return _run_episode(layout, robot, command)


def simulate_ppo(model, layout, robot):
    def command(pose, goal, obstacles):
        ranges = sense_ranges(pose, obstacles, robot)
        observation = build_observation(pose, goal, ranges, robot)
        started = time.perf_counter()
        action, _ = model.predict(observation, deterministic=True)
        duration = time.perf_counter() - started
        v, omega = scale_action(action, robot)
        return v, omega, duration

    return _run_episode(layout, robot, command)


@dataclass
class RolloutResult:
    status: np.ndarray
    final_error: np.ndarray
    time_s: np.ndarray
    clearance: np.ndarray
    positions: np.ndarray


def rollout_ppo(model, layouts, robot, sigma=0, rng=None):
    n = len(layouts)
    env = VectorNavigationEnv(n, robot)
    env.set_maps(layouts)
    active = np.ones(n, bool)
    status = np.full(n, "timeout", dtype=object)
    final_error, time_s = np.zeros(n), np.zeros(n)
    clearance = np.full(n, np.inf)
    positions = []

    for step in range(1, robot.max_episode_steps + 1):
        ranges = add_range_noise(env.sense(), sigma, rng, robot)
        action, _ = model.predict(env.observe(ranges), deterministic=True)
        env.step_async(action)
        _, _, success, collision = env.advance()

        positions.append(env.poses[:, :2].copy())
        status[active & success] = "success"
        status[active & collision] = "collision"
        final_error[active] = env.distances()[active]
        time_s[active] = step * robot.dt
        clearance[active] = np.minimum(clearance, env.clearances())[active]
        active &= ~(success | collision)
        if not active.any():
            break

    return RolloutResult(status, final_error, time_s, clearance, np.array(positions))
