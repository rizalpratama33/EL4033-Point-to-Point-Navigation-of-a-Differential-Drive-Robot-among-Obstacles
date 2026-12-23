from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RAY_ANGLES = np.deg2rad(np.arange(0, 360, 45, dtype=float))

MODEL_SEEDS = (1, 2, 3)
VALIDATION_SEED = 999
TEST_SEED = 2026
MAPS_PER_TYPE = 200
NOISE_LEVELS = (0, 0.02, 0.05, 0.10)


@dataclass
class RobotConfig:
    wheel_diameter: float = 0.060
    track_width: float = 0.135
    wheelbase: float = 0.115
    effective_track_width: float = 0.135
    robot_radius: float = 0.10
    max_linear_speed: float = 0.30
    max_angular_speed: float = 3.00
    dt: float = 0.02
    goal_tolerance: float = 0.02
    max_episode_steps: int = 2000
    sensor_max_range: float = 2.50

    @property
    def wheel_radius(self):
        return self.wheel_diameter / 2.0


@dataclass
class APFSMCConfig:
    k_att: float = 1.0
    k_rep: float = 0.030
    influence_range: float = 0.85
    min_clearance: float = 0.12
    switching_gain: float = 2.5
    boundary_layer: float = 0.18
    distance_gain: float = 0.60
    max_heading_rate: float = 2.0
    slowdown_distance: float = 0.45
    min_speed_factor: float = 0.12


@dataclass
class RewardConfig:
    progress: float = 5.0
    step_penalty: float = 0.01
    effort: float = 0.004
    proximity: float = 0.03
    proximity_range: float = 0.35
    collision: float = 20.0
    success: float = 15.0


def model_dir(seed):
    return MODELS_DIR / f"ppo_seed{seed}"
