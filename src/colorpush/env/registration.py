from typing import Final

from gymnasium.envs.registration import register
from gymnasium.envs.registration import registry

from colorpush.constant import COLORPUSH_ENV_ID

ENV_ENTRY_POINT: Final = "colorpush.env.colorpush_env:ColorPushEnv"


def register_colorpush_env() -> None:
    if COLORPUSH_ENV_ID in registry:
        return
    register(
        id=COLORPUSH_ENV_ID,
        entry_point=ENV_ENTRY_POINT,
        max_episode_steps=100,
    )
