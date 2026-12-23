import numpy as np
import pytest

from navigation.config import RobotConfig
from navigation.sensing import add_range_noise, is_collision, sense_ranges

ROBOT = RobotConfig()


def test_front_ray_measures_free_distance():
    ranges = sense_ranges((0.0, 0.0, 0.0), [(1.0, 0.0, 0.3)], ROBOT)
    assert ranges[0] == pytest.approx(1.0 - 0.3 - ROBOT.robot_radius)
    np.testing.assert_allclose(ranges[1:], ROBOT.sensor_max_range)


def test_obstacle_behind_robot_is_seen_by_rear_ray():
    ranges = sense_ranges((0.0, 0.0, 0.0), [(-1.0, 0.0, 0.3)], ROBOT)
    assert np.argmin(ranges) == 4


def test_collision_includes_robot_radius():
    obstacle = [(1.0, 0.0, 0.3)]
    assert is_collision((0.61, 0.0, 0.0), obstacle, ROBOT)
    assert not is_collision((0.59, 0.0, 0.0), obstacle, ROBOT)


def test_noisy_ranges_stay_inside_sensor_limits():
    ranges = np.array([0.0, 1.0, ROBOT.sensor_max_range])
    noisy = add_range_noise(ranges, 0.5, np.random.default_rng(0), ROBOT)
    assert noisy.min() >= 0
    assert noisy.max() <= ROBOT.sensor_max_range
