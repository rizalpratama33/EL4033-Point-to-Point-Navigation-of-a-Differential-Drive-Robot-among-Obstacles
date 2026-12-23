import pytest

from navigation.config import MODEL_SEEDS, RobotConfig, model_dir
from navigation.maps import FIXED_LAYOUTS
from navigation.policy import load_trained_policy
from navigation.simulation import simulate_ppo
from navigation.storage import read_rows


@pytest.mark.parametrize("seed", MODEL_SEEDS)
def test_model_matches_saved_fixed_layout_results(seed):
    model = load_trained_policy(seed)
    saved = [row for row in read_rows(model_dir(seed) / "comparison_results.csv")
             if row["controller"] == "PPO"]
    for layout, row in zip(FIXED_LAYOUTS, saved):
        result = simulate_ppo(model, layout, RobotConfig())
        assert str(result.success) == row["success"]
        assert result.time_s == pytest.approx(float(row["time_s"]), abs=0.05)
