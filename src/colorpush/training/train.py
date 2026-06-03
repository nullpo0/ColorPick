from pathlib import Path
from typing import Any

from stable_baselines3.common.monitor import Monitor

from colorpush.constant import COLORPUSH_ENV_ID
from colorpush.constant import DEFAULT_ALGORITHM
from colorpush.constant import DEFAULT_BLOCK_GRIPPER
from colorpush.constant import DEFAULT_CONTROL_TYPE
from colorpush.constant import DEFAULT_LOCK_PUSH_HEIGHT
from colorpush.constant import DEFAULT_POLICY
from colorpush.constant import DEFAULT_PUSH_HEIGHT
from colorpush.constant import DEFAULT_RENDER_MODE
from colorpush.constant import DEFAULT_RENDERER
from colorpush.constant import DEFAULT_REWARD_TYPE
from colorpush.training.callback import build_checkpoint_callback
from colorpush.training.factory import make_env
from colorpush.training.factory import make_model
from colorpush.util.path import MODELS_DIR
from colorpush.util.path import RUNS_DIR
from colorpush.util.path import ensure_dir


def train(
    env_id: str = COLORPUSH_ENV_ID,
    algorithm: str = DEFAULT_ALGORITHM,
    policy: str = DEFAULT_POLICY,
    total_timesteps: int = 300_000,
    seed: int = 0,
    reward_type: str = DEFAULT_REWARD_TYPE,
    control_type: str = DEFAULT_CONTROL_TYPE,
    render_mode: str = DEFAULT_RENDER_MODE,
    renderer: str = DEFAULT_RENDERER,
    block_gripper: bool = DEFAULT_BLOCK_GRIPPER,
    lock_push_height: bool = DEFAULT_LOCK_PUSH_HEIGHT,
    push_height: float = DEFAULT_PUSH_HEIGHT,
    log_dir: Path | str = RUNS_DIR,
    model_dir: Path | str = MODELS_DIR,
    checkpoint_freq: int = 0,
    task_kwargs: dict[str, Any] | None = None,
    save_name: str | None = None,
    **model_kwargs: Any,
) -> Path:
    log_path = ensure_dir(log_dir)
    model_path = ensure_dir(model_dir)
    output_name = save_name or f"{algorithm.lower()}_{env_id}"
    task_kwargs = task_kwargs or {}
    env = Monitor(
        make_env(
            env_id=env_id,
            seed=seed,
            render_mode=render_mode,
            renderer=renderer,
            reward_type=reward_type,
            control_type=control_type,
            block_gripper=block_gripper,
            lock_push_height=lock_push_height,
            push_height=push_height,
            **task_kwargs,
        )
    )
    try:
        model = make_model(
            algorithm=algorithm,
            env=env,
            policy=policy,
            seed=seed,
            tensorboard_log=str(log_path),
            **model_kwargs,
        )
        callback = None
        if checkpoint_freq > 0:
            checkpoint_path = ensure_dir(model_path / "checkpoints")
            callback = build_checkpoint_callback(
                save_path=checkpoint_path,
                save_freq=checkpoint_freq,
                name_prefix=output_name,
            )
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=output_name,
        )
        output_path = model_path / f"{output_name}.zip"
        model.save(output_path)
        return output_path
    finally:
        env.close()
