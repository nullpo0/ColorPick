from pathlib import Path
from typing import Any

import numpy as np

from colorpush.constant import COLORPUSH_ENV_ID
from colorpush.constant import DEFAULT_ALGORITHM
from colorpush.constant import DEFAULT_BLOCK_GRIPPER
from colorpush.constant import DEFAULT_CONTROL_TYPE
from colorpush.constant import DEFAULT_LOCK_PUSH_HEIGHT
from colorpush.constant import DEFAULT_PUSH_HEIGHT
from colorpush.constant import DEFAULT_RENDER_MODE
from colorpush.constant import DEFAULT_RENDERER
from colorpush.constant import DEFAULT_REWARD_TYPE
from colorpush.training.factory import load_model_for_inference
from colorpush.training.factory import make_env


def evaluate(
    model_path: Path | str,
    env_id: str = COLORPUSH_ENV_ID,
    algorithm: str = DEFAULT_ALGORITHM,
    episodes: int = 20,
    seed: int = 0,
    reward_type: str = DEFAULT_REWARD_TYPE,
    control_type: str = DEFAULT_CONTROL_TYPE,
    render_mode: str = DEFAULT_RENDER_MODE,
    renderer: str = DEFAULT_RENDERER,
    block_gripper: bool = DEFAULT_BLOCK_GRIPPER,
    lock_push_height: bool = DEFAULT_LOCK_PUSH_HEIGHT,
    push_height: float = DEFAULT_PUSH_HEIGHT,
    device: str = "cpu",
    task_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    task_kwargs = task_kwargs or {}
    model = load_model_for_inference(algorithm=algorithm, model_path=model_path, device=device)
    env = make_env(
        env_id=env_id,
        render_mode=render_mode,
        renderer=renderer,
        reward_type=reward_type,
        control_type=control_type,
        block_gripper=block_gripper,
        lock_push_height=lock_push_height,
        push_height=push_height,
        **task_kwargs,
    )
    episode_rewards = []
    successes = []
    collisions = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = False
            truncated = False
            episode_reward = 0.0
            has_collision = False
            info = {}
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                has_collision = has_collision or bool(info.get("has_obstacle_collision", False))
            episode_rewards.append(episode_reward)
            successes.append(float(info.get("is_success", False)))
            collisions.append(float(has_collision))
    finally:
        env.close()
    return {
        "episodes": float(episodes),
        "success_rate": float(np.mean(successes)),
        "collision_rate": float(np.mean(collisions)),
        "mean_reward": float(np.mean(episode_rewards)),
    }
