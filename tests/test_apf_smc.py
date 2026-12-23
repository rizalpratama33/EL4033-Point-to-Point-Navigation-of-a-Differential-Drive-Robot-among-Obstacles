import math

import numpy as np
import pytest

from navigation.apf_smc import APFSMCController
from navigation.config import RESULTS_DIR, RobotConfig
from navigation.maps import FIXED_LAYOUTS
from navigation.simulation import simulate_apf_smc
from navigation.storage import read_rows

ROBOT = RobotConfig()
FREE_RANGES = np.full(8, ROBOT.sensor_max_range)


def test_drives_straight_to_goal_without_obstacles():
    v, omega, _ = APFSMCController(ROBOT).compute((0.0, 0.0, 0.0), (3.0, 0.0), FREE_RANGES)
    assert v == pytest.approx(ROBOT.max_linear_speed)
    assert omega == pytest.approx(0.0)


@pytest.mark.parametrize("heading, sign", [(-0.5, 1), (0.5, -1)])
def test_turns_toward_goal(heading, sign):
    omega = APFSMCController(ROBOT).compute((0.0, 0.0, heading), (3.0, 0.0), FREE_RANGES)[1]
    assert sign * omega > 0


def test_does_not_drive_forward_when_facing_away():
    v = APFSMCController(ROBOT).compute((0.0, 0.0, math.pi), (3.0, 0.0), FREE_RANGES)[0]
    assert v == 0.0


def test_stops_at_goal():
    v, omega, _ = APFSMCController(ROBOT).compute((0.0, 0.0, 0.0), (0.01, 0.0), FREE_RANGES)
    assert (v, omega) == (0.0, 0.0)


@pytest.mark.parametrize("number", range(1, 11))
def test_fixed_layout_matches_saved_result(number):
    saved = read_rows(RESULTS_DIR / "apf_smc" / "apf_smc_results.csv")[number - 1]
    result = simulate_apf_smc(FIXED_LAYOUTS[number - 1], ROBOT)
    assert str(result.success) == saved["success"]
    assert str(result.collision) == saved["collision"]
    assert result.time_s == pytest.approx(float(saved["time_s"]), abs=0.05)
    assert result.path_length == pytest.approx(float(saved["path_length_m"]), abs=0.01)
