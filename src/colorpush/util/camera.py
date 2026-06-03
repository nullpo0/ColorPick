from typing import Any
from typing import Final

import numpy as np

CAMERA_PRESETS: Final = {
    "default": {
        "render_target_position": np.array([-0.08, 0.0, 0.0]),
        "render_distance": 1.35,
        "render_yaw": 45,
        "render_pitch": -35,
        "render_roll": 0,
    },
    "topdown": {
        "render_target_position": np.array([-0.06, 0.0, 0.0]),
        "render_distance": 0.95,
        "render_yaw": 90,
        "render_pitch": -89,
        "render_roll": 0,
    },
    "front": {
        "render_target_position": np.array([-0.06, 0.0, 0.0]),
        "render_distance": 1.05,
        "render_yaw": 0,
        "render_pitch": -45,
        "render_roll": 0,
    },
    "side": {
        "render_target_position": np.array([-0.06, 0.0, 0.0]),
        "render_distance": 1.05,
        "render_yaw": 90,
        "render_pitch": -45,
        "render_roll": 0,
    },
}


def build_camera_kwargs(
    view: str = "default",
    target_x: float | None = None,
    target_y: float | None = None,
    target_z: float | None = None,
    distance: float | None = None,
    yaw: float | None = None,
    pitch: float | None = None,
    roll: float | None = None,
) -> dict[str, Any]:
    camera_kwargs = CAMERA_PRESETS[view].copy()
    target_position = camera_kwargs["render_target_position"].copy()
    if target_x is not None:
        target_position[0] = target_x
    if target_y is not None:
        target_position[1] = target_y
    if target_z is not None:
        target_position[2] = target_z
    camera_kwargs["render_target_position"] = target_position
    if distance is not None:
        camera_kwargs["render_distance"] = distance
    if yaw is not None:
        camera_kwargs["render_yaw"] = yaw
    if pitch is not None:
        camera_kwargs["render_pitch"] = pitch
    if roll is not None:
        camera_kwargs["render_roll"] = roll
    return camera_kwargs
