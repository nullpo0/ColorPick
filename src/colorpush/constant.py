from typing import Final

import numpy as np

COLORPUSH_ENV_ID: Final = "ColorPush-v0"

CONTROL_TYPES: Final = ("ee", "joints")
REWARD_TYPES: Final = ("sparse", "dense", "shaped")
DEFAULT_ALGORITHM: Final = "sac"
DEFAULT_POLICY: Final = "MultiInputPolicy"
DEFAULT_REWARD_TYPE: Final = "shaped"
DEFAULT_CONTROL_TYPE: Final = "ee"
DEFAULT_RENDER_MODE: Final = "rgb_array"
DEFAULT_RENDERER: Final = "Tiny"
DEFAULT_BLOCK_GRIPPER: Final = True
DEFAULT_LOCK_PUSH_HEIGHT: Final = True
DEFAULT_PUSH_HEIGHT: Final = 0.045

COLOR_NAMES: Final = ("red", "blue", "green")
COLOR_RGBA: Final = {
    "red": np.array([0.85, 0.10, 0.08, 1.0]),
    "blue": np.array([0.08, 0.18, 0.85, 1.0]),
    "green": np.array([0.08, 0.70, 0.18, 1.0]),
}
TARGET_RGBA: Final = {
    "red": np.array([0.85, 0.10, 0.08, 0.35]),
    "blue": np.array([0.08, 0.18, 0.85, 0.35]),
    "green": np.array([0.08, 0.70, 0.18, 0.35]),
}

OBJECT_BODY_NAME: Final = "object"
OBSTACLE_BODY_NAME: Final = "obstacle"
PANDA_BODY_NAME: Final = "panda"
PANDA_EE_LINK_INDEX: Final = 11

OBJECT_SIZE: Final = 0.04
OBJECT_START_POSITION: Final = np.array([-0.1, 0.0, OBJECT_SIZE / 2])
TARGET_ZONE_HALF_EXTENTS: Final = np.array([0.05, 0.05, 0.002])
TARGET_POSITIONS: Final = {
    "red": np.array([0.16, -0.16, OBJECT_SIZE / 2]),
    "blue": np.array([0.16, 0.0, OBJECT_SIZE / 2]),
    "green": np.array([0.16, 0.16, OBJECT_SIZE / 2]),
}
OBSTACLE_POSITION: Final = np.array([0.04, 0.0, 0.035])
OBSTACLE_HALF_EXTENTS: Final = np.array([0.02, 0.08, 0.035])
