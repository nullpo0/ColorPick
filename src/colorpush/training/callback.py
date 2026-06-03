from pathlib import Path

from stable_baselines3.common.callbacks import CheckpointCallback


def build_checkpoint_callback(
    save_path: Path | str,
    save_freq: int,
    name_prefix: str,
) -> CheckpointCallback:
    return CheckpointCallback(
        save_freq=save_freq,
        save_path=str(save_path),
        name_prefix=name_prefix,
        save_replay_buffer=False,
        save_vecnormalize=True,
    )
