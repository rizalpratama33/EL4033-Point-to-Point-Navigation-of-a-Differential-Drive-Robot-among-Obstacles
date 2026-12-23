import math

import numpy as np

from .config import RAY_ANGLES


def ray_circle_range(origin, direction, center, radius, max_range):
    offset = center - origin
    projection = float(np.dot(offset, direction))
    perpendicular_sq = float(np.dot(offset, offset) - projection * projection)
    if projection <= 0.0 or perpendicular_sq > radius * radius:
        return max_range
    hit = projection - math.sqrt(max(0.0, radius * radius - perpendicular_sq))
    return min(max_range, max(0.0, hit))


def sense_ranges(pose, obstacles, robot):
    x, y, theta = map(float, pose)
    origin = np.array([x, y], dtype=float)
    ranges = np.full(len(RAY_ANGLES), robot.sensor_max_range, dtype=np.float32)
    for i, ray_angle in enumerate(RAY_ANGLES):
        angle = theta + float(ray_angle)
        direction = np.array([math.cos(angle), math.sin(angle)])
        for ox, oy, radius in obstacles:
            hit = ray_circle_range(origin, direction, np.array([ox, oy]),
                                   float(radius) + robot.robot_radius,
                                   robot.sensor_max_range)
            ranges[i] = min(ranges[i], hit)
    return ranges


def add_range_noise(ranges, sigma, rng, robot):
    if not sigma:
        return ranges
    return np.clip(ranges + rng.normal(0, sigma, ranges.shape), 0, robot.sensor_max_range)


def is_collision(pose, obstacles, robot):
    x, y = float(pose[0]), float(pose[1])
    return any(math.hypot(x - ox, y - oy) <= float(radius) + robot.robot_radius
               for ox, oy, radius in obstacles)
