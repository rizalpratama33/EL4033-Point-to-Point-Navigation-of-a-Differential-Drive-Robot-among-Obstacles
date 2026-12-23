import math

import numpy as np
import pytest

from navigation.config import RobotConfig
from navigation.kinematics import goal_errors, integrate_pose, wheel_rates, wrap_angle


@pytest.mark.parametrize("angle, expected", [
    (0.0, 0.0), (3 * math.pi / 2, -math.pi / 2), (-3 * math.pi / 2, math.pi / 2)])
def test_wrap_angle(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


def test_goal_errors_are_relative_to_heading():
    distance, bearing, alpha = goal_errors((1.0, 1.0, math.pi / 2), (4.0, 5.0))
    assert distance == pytest.approx(5.0)
    assert bearing == pytest.approx(math.atan2(4, 3))
    assert alpha == pytest.approx(math.atan2(4, 3) - math.pi / 2)


def test_straight_motion_keeps_heading():
    pose = integrate_pose((0.0, 0.0, math.pi / 2), 0.3, 0.0, 1.0)
    np.testing.assert_allclose(pose, [0.0, 0.3, math.pi / 2], atol=1e-12)


def test_wheel_rates_reproduce_body_velocity():
    robot = RobotConfig()
    left, right = wheel_rates(0.2, 1.5, robot)
    r, b = robot.wheel_radius, robot.effective_track_width
    assert r * (left + right) / 2 == pytest.approx(0.2)
    assert r * (right - left) / b == pytest.approx(1.5)
