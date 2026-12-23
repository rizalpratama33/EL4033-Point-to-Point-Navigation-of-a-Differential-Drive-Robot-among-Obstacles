import math

import numpy as np

from .config import RAY_ANGLES, APFSMCConfig
from .kinematics import goal_errors, wrap_angle

FRONT_RAYS = (0, 1, 7)


def saturate(value):
    return max(-1.0, min(1.0, value))


class APFSMCController:
    def __init__(self, robot, config=None):
        self.robot = robot
        self.config = config or APFSMCConfig()
        self.previous_heading = None

    def reset(self):
        self.previous_heading = None

    def attractive_force(self, pose, goal):
        to_goal = np.array([float(goal[0]) - float(pose[0]), float(goal[1]) - float(pose[1])])
        if np.linalg.norm(to_goal) > 1e-9:
            return self.config.k_att * to_goal
        return np.zeros(2)

    def repulsive_force(self, pose, ranges):
        cfg = self.config
        theta = float(pose[2])
        force = np.zeros(2)
        for ray_angle, measured in zip(RAY_ANGLES, ranges):
            d = max(float(measured), cfg.min_clearance)
            if d < cfg.influence_range:
                magnitude = cfg.k_rep * (1.0 / d - 1.0 / cfg.influence_range) / (d * d)
                angle = theta + float(ray_angle)
                force += -magnitude * np.array([math.cos(angle), math.sin(angle)])
        return force

    def desired_heading(self, pose, goal, ranges):
        resultant = self.attractive_force(pose, goal) + self.repulsive_force(pose, ranges)
        if np.linalg.norm(resultant) < 1e-8:
            heading = goal_errors(pose, goal)[1]
        else:
            heading = math.atan2(float(resultant[1]), float(resultant[0]))
        return heading, resultant

    def heading_rate(self, heading):
        if self.previous_heading is None:
            rate = 0.0
        else:
            rate = wrap_angle(heading - self.previous_heading) / self.robot.dt
        self.previous_heading = heading
        limit = self.config.max_heading_rate
        return float(np.clip(rate, -limit, limit))

    def linear_speed(self, distance, heading_error, ranges):
        cfg = self.config
        front_clearance = min(float(ranges[i]) for i in FRONT_RAYS)
        v = min(self.robot.max_linear_speed, cfg.distance_gain * distance)
        v *= max(0.0, math.cos(heading_error))
        v *= float(np.clip((front_clearance - cfg.min_clearance) / cfg.slowdown_distance,
                           cfg.min_speed_factor, 1.0))
        return float(np.clip(v, 0.0, self.robot.max_linear_speed))

    def compute(self, pose, goal, ranges):
        distance = goal_errors(pose, goal)[0]
        if distance <= self.robot.goal_tolerance:
            return 0.0, 0.0, {"sliding_variable": 0.0, "resultant": np.zeros(2)}

        heading, resultant = self.desired_heading(pose, goal, ranges)
        sliding_variable = wrap_angle(heading - float(pose[2]))
        omega = (self.heading_rate(heading)
                 + self.config.switching_gain
                 * saturate(sliding_variable / self.config.boundary_layer))
        omega = float(np.clip(omega, -self.robot.max_angular_speed,
                              self.robot.max_angular_speed))
        v = self.linear_speed(distance, sliding_variable, ranges)
        return v, omega, {"sliding_variable": sliding_variable, "resultant": resultant}
