import numpy as np

STATUSES = ("success", "collision", "timeout")


def count_statuses(statuses):
    statuses = np.asarray(statuses, dtype=object)
    return [int((statuses == name).sum()) for name in STATUSES]


def path_clearances(trajectory, obstacles, robot):
    gaps = [np.hypot(trajectory[:, 0] - x, trajectory[:, 1] - y) - radius - robot.robot_radius
            for x, y, radius in obstacles]
    return np.min(gaps, axis=0)


def min_clearance(trajectory, obstacles, robot):
    return float(path_clearances(trajectory, obstacles, robot).min())
