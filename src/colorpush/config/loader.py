import json
from pathlib import Path
from typing import Any

from colorpush.config.schema import AlgorithmConfig
from colorpush.config.schema import EnvConfig
from colorpush.config.schema import ExperimentConfig


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return build_experiment_config(data)


def build_experiment_config(data: dict[str, Any]) -> ExperimentConfig:
    env_config = EnvConfig(**data.get("env", {}))
    algorithm_config = AlgorithmConfig(**data.get("algorithm", {}))
    return ExperimentConfig(
        name=data.get("name", "colorpush"),
        env=env_config,
        algorithm=algorithm_config,
        log_dir=data.get("log_dir", "runs"),
        model_dir=data.get("model_dir", "models"),
    )
