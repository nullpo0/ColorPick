from dataclasses import dataclass
from dataclasses import field
from typing import Any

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


@dataclass(frozen=True)
class EnvConfig:
    env_id: str = COLORPUSH_ENV_ID
    reward_type: str = DEFAULT_REWARD_TYPE
    control_type: str = DEFAULT_CONTROL_TYPE
    render_mode: str = DEFAULT_RENDER_MODE
    renderer: str = DEFAULT_RENDERER
    block_gripper: bool = DEFAULT_BLOCK_GRIPPER
    lock_push_height: bool = DEFAULT_LOCK_PUSH_HEIGHT
    push_height: float = DEFAULT_PUSH_HEIGHT
    task_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AlgorithmConfig:
    name: str = DEFAULT_ALGORITHM
    policy: str = DEFAULT_POLICY
    total_timesteps: int = 300_000
    seed: int = 0
    checkpoint_freq: int = 0
    hyperparameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "colorpush"
    env: EnvConfig = field(default_factory=EnvConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    log_dir: str = "runs"
    model_dir: str = "models"
