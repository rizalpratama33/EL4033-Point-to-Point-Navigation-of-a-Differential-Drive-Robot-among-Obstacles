import torch
from stable_baselines3 import PPO

from .config import model_dir


def _constant_learning_rate(_):
    return 3e-4


def _constant_clip_range(_):
    return 0.2


def load_policy(path):
    torch.set_num_threads(1)
    return PPO.load(str(path), device="cpu", custom_objects={
        "learning_rate": 3e-4,
        "lr_schedule": _constant_learning_rate,
        "clip_range": _constant_clip_range,
    })


def load_trained_policy(seed):
    return load_policy(model_dir(seed) / "best_model")
