from pathlib import Path
from typing import Any
from typing import Final

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3 import SAC
from stable_baselines3 import TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.her import HerReplayBuffer

from colorpush.constant import DEFAULT_RENDER_MODE
from colorpush.env.registration import register_colorpush_env

ALGORITHM_CLASSES: Final = {
    "ppo": PPO,
    "sac": SAC,
    "sac_her": SAC,
    "td3": TD3,
    "td3_her": TD3,
}
HER_ALGORITHMS: Final = {"sac_her", "td3_her"}


def make_env(
    env_id: str,
    seed: int | None = None,
    render_mode: str = DEFAULT_RENDER_MODE,
    **env_kwargs: Any,
) -> gym.Env:
    register_colorpush_env()
    env = gym.make(env_id, render_mode=render_mode, **env_kwargs)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def make_model(
    algorithm: str,
    env: gym.Env,
    policy: str = "MultiInputPolicy",
    seed: int | None = None,
    tensorboard_log: str | None = None,
    **model_kwargs: Any,
) -> BaseAlgorithm:
    algorithm_key = algorithm.lower()
    model_class = get_algorithm_class(algorithm_key)
    if algorithm_key in HER_ALGORITHMS:
        model_kwargs.setdefault("replay_buffer_class", HerReplayBuffer)
        model_kwargs.setdefault(
            "replay_buffer_kwargs",
            {
                "n_sampled_goal": 4,
                "goal_selection_strategy": "future",
            },
        )
    return model_class(
        policy,
        env,
        seed=seed,
        tensorboard_log=tensorboard_log,
        verbose=1,
        **model_kwargs,
    )


def load_model_for_inference(
    algorithm: str,
    model_path: Path | str,
    device: str = "cpu",
) -> BaseAlgorithm:
    algorithm_key = algorithm.lower()
    model_class = get_algorithm_class(algorithm_key)
    if algorithm_key in HER_ALGORITHMS:
        return model_class.load(
            str(model_path),
            device=device,
            custom_objects={
                "replay_buffer_class": None,
                "replay_buffer_kwargs": {},
            },
        )
    return model_class.load(str(model_path), device=device)


def get_algorithm_class(algorithm: str) -> type[BaseAlgorithm]:
    if algorithm not in ALGORITHM_CLASSES:
        supported = ", ".join(sorted(ALGORITHM_CLASSES))
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Supported algorithms: {supported}")
    return ALGORITHM_CLASSES[algorithm]
