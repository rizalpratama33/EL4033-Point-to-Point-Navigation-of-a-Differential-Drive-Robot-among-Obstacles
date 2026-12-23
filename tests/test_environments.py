import numpy as np

from navigation.config import TEST_SEED, RobotConfig
from navigation.environment import PointGoalObstacleEnv
from navigation.maps import blocked_map, make_maps
from navigation.sensing import is_collision
from navigation.vector_env import VectorNavigationEnv, simulator_difference


def test_both_simulators_agree():
    assert simulator_difference(episodes=3) < 1e-5


def test_observation_and_reward_at_goal():
    env = PointGoalObstacleEnv()
    observation, _ = env.reset(seed=0, options={"pose": (0.0, 0.0, 0.0), "goal": (0.025, 0.0),
                                                "obstacles": [(3.0, 3.0, 0.3)]})
    assert observation.shape == (11,)
    _, reward, terminated, truncated, info = env.step([1.0, 0.0])
    assert info["success"] and terminated and not truncated
    assert reward > 14


def test_collision_ends_episode_with_penalty():
    env = PointGoalObstacleEnv()
    env.reset(seed=0, options={"pose": (0.0, 0.0, 0.0), "goal": (3.0, 0.0),
                               "obstacles": [(0.402, 0.0, 0.3)]})
    _, reward, terminated, _, info = env.step([1.0, 0.0])
    assert info["collision"] and terminated
    assert reward < -19


def test_maps_are_reproducible():
    first, second = make_maps(TEST_SEED, 3), make_maps(TEST_SEED, 3)
    for (pose_a, goal_a, obstacles_a), (pose_b, goal_b, obstacles_b) in zip(first, second):
        np.testing.assert_array_equal(pose_a, pose_b)
        np.testing.assert_array_equal(goal_a, goal_b)
        assert obstacles_a == obstacles_b


def test_blocked_maps_are_valid():
    rng, robot = np.random.default_rng(0), RobotConfig()
    for _ in range(50):
        pose, goal, obstacles = blocked_map(rng)
        assert np.linalg.norm(goal - pose[:2]) >= 3
        assert not is_collision(pose, obstacles, robot)
        assert not is_collision(goal, obstacles, robot)


def test_vector_env_restarts_finished_episodes():
    env = VectorNavigationEnv(2, blocked_share=0.5, seed=0)
    env.reset()
    env.steps[:] = env.robot.max_episode_steps - 1
    env.step_async(np.zeros((2, 2)))
    _, _, done, infos = env.step_wait()
    assert done.all()
    assert all("terminal_observation" in info for info in infos)
    assert (env.steps == 0).all()
