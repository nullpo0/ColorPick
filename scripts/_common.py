import argparse
from pathlib import Path
from typing import Any

from colorpush.config.loader import load_experiment_config
from colorpush.config.schema import ExperimentConfig
from colorpush.constant import COLORPUSH_ENV_ID
from colorpush.constant import CONTROL_TYPES
from colorpush.constant import DEFAULT_ALGORITHM
from colorpush.constant import DEFAULT_BLOCK_GRIPPER
from colorpush.constant import DEFAULT_CONTROL_TYPE
from colorpush.constant import DEFAULT_LOCK_PUSH_HEIGHT
from colorpush.constant import DEFAULT_PUSH_HEIGHT
from colorpush.constant import DEFAULT_RENDER_MODE
from colorpush.constant import DEFAULT_RENDERER
from colorpush.constant import DEFAULT_REWARD_TYPE
from colorpush.constant import REWARD_TYPES
from colorpush.training.factory import ALGORITHM_CLASSES
from colorpush.util.camera import CAMERA_PRESETS
from colorpush.util.camera import build_camera_kwargs


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)


def add_env_arguments(parser: argparse.ArgumentParser, include_algorithm: bool = True) -> None:
    parser.add_argument("--env-id")
    if include_algorithm:
        parser.add_argument("--algorithm", choices=sorted(ALGORITHM_CLASSES))
    parser.add_argument("--reward-type", choices=REWARD_TYPES)
    parser.add_argument("--control-type", choices=CONTROL_TYPES)


def add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--view", default="default", choices=sorted(CAMERA_PRESETS))
    parser.add_argument("--target-x", type=float)
    parser.add_argument("--target-y", type=float)
    parser.add_argument("--target-z", type=float)
    parser.add_argument("--distance", type=float)
    parser.add_argument("--yaw", type=float)
    parser.add_argument("--pitch", type=float)
    parser.add_argument("--roll", type=float)


def load_optional_config(config_path: Path | None) -> ExperimentConfig | None:
    if config_path is None:
        return None
    return load_experiment_config(config_path)


def resolve_algorithm(args: argparse.Namespace, config: ExperimentConfig | None) -> str:
    argument_value = getattr(args, "algorithm", None)
    if argument_value is not None:
        return argument_value
    if config is not None:
        return config.algorithm.name
    return DEFAULT_ALGORITHM


def resolve_env_options(
    args: argparse.Namespace,
    config: ExperimentConfig | None,
    render_mode: str | None = None,
    renderer: str | None = None,
) -> dict[str, Any]:
    config_env = config.env if config is not None else None
    return {
        "env_id": _resolve_value(args, "env_id", config_env.env_id if config_env else COLORPUSH_ENV_ID),
        "reward_type": _resolve_value(args, "reward_type", config_env.reward_type if config_env else DEFAULT_REWARD_TYPE),
        "control_type": _resolve_value(args, "control_type", config_env.control_type if config_env else DEFAULT_CONTROL_TYPE),
        "render_mode": render_mode or (config_env.render_mode if config_env else DEFAULT_RENDER_MODE),
        "renderer": renderer or (config_env.renderer if config_env else DEFAULT_RENDERER),
        "block_gripper": config_env.block_gripper if config_env else DEFAULT_BLOCK_GRIPPER,
        "lock_push_height": config_env.lock_push_height if config_env else DEFAULT_LOCK_PUSH_HEIGHT,
        "push_height": config_env.push_height if config_env else DEFAULT_PUSH_HEIGHT,
        "task_kwargs": dict(config_env.task_kwargs) if config_env else {},
    }


def resolve_camera_options(args: argparse.Namespace) -> dict[str, Any]:
    return build_camera_kwargs(
        view=args.view,
        target_x=args.target_x,
        target_y=args.target_y,
        target_z=args.target_z,
        distance=args.distance,
        yaw=args.yaw,
        pitch=args.pitch,
        roll=args.roll,
    )


def resolve_save_name(args: argparse.Namespace, config: ExperimentConfig | None) -> str | None:
    if args.save_name is not None:
        return args.save_name
    if config is not None:
        return config.name
    return None


def _resolve_value(args: argparse.Namespace, argument_name: str, default_value: Any) -> Any:
    argument_value = getattr(args, argument_name, None)
    if argument_value is not None:
        return argument_value
    return default_value
