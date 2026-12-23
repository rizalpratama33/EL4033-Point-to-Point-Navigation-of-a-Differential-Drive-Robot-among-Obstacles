import math

import numpy as np


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def goal_errors(pose, goal):
    x, y, theta = map(float, pose)
    dx, dy = float(goal[0]) - x, float(goal[1]) - y
    distance = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx)
    return distance, bearing, wrap_angle(bearing - theta)


def wheel_rates(v, omega, robot):
    half_track = 0.5 * robot.effective_track_width
    left = (v - half_track * omega) / robot.wheel_radius
    right = (v + half_track * omega) / robot.wheel_radius
    return left, right


def integrate_pose(pose, v, omega, dt):
    x, y, theta = map(float, pose)
    theta_mid = theta + 0.5 * omega * dt
    return np.array([
        x + v * math.cos(theta_mid) * dt,
        y + v * math.sin(theta_mid) * dt,
        wrap_angle(theta + omega * dt),
    ], dtype=np.float64)


def control_effort(v, omega, robot):
    return (v / robot.max_linear_speed) ** 2 + (omega / robot.max_angular_speed) ** 2
