from typing import Any

import numpy as np
from panda_gym.envs.core import RobotTaskEnv
from panda_gym.envs.robots.panda import Panda
from panda_gym.pybullet import PyBullet

from colorpush.constant import DEFAULT_BLOCK_GRIPPER
from colorpush.constant import DEFAULT_CONTROL_TYPE
from colorpush.constant import DEFAULT_LOCK_PUSH_HEIGHT
from colorpush.constant import DEFAULT_PUSH_HEIGHT
from colorpush.constant import DEFAULT_RENDER_MODE
from colorpush.constant import DEFAULT_RENDERER
from colorpush.constant import DEFAULT_REWARD_TYPE
from colorpush.task.colorpush_task import ColorPushTask


class ColorPushEnv(RobotTaskEnv):
    def __init__(
        self,
        render_mode: str = DEFAULT_RENDER_MODE,
        reward_type: str = DEFAULT_REWARD_TYPE,
        control_type: str = DEFAULT_CONTROL_TYPE,
        renderer: str = DEFAULT_RENDERER,
        render_width: int = 720,
        render_height: int = 480,
        render_target_position: np.ndarray | None = None,
        render_distance: float = 1.35,
        render_yaw: float = 45,
        render_pitch: float = -35,
        render_roll: float = 0,
        block_gripper: bool = DEFAULT_BLOCK_GRIPPER,
        lock_push_height: bool = DEFAULT_LOCK_PUSH_HEIGHT,
        push_height: float = DEFAULT_PUSH_HEIGHT,
        **task_kwargs: Any,
    ) -> None:
        self.lock_push_height = lock_push_height
        self.push_height = push_height
        sim = PyBullet(render_mode=render_mode, renderer=renderer)
        robot = Panda(
            sim,
            block_gripper=block_gripper,
            base_position=np.array([-0.6, 0.0, 0.0]),
            control_type=control_type,
        )
        task = ColorPushTask(sim=sim, reward_type=reward_type, push_height=push_height, **task_kwargs)
        camera_target = (
            render_target_position if render_target_position is not None else np.array([-0.08, 0.0, 0.0])
        )
        super().__init__(
            robot,
            task,
            render_width=render_width,
            render_height=render_height,
            render_target_position=camera_target,
            render_distance=render_distance,
            render_yaw=render_yaw,
            render_pitch=render_pitch,
            render_roll=render_roll,
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        observation, info = super().reset(seed=seed, options=options)
        info.update(self.task.get_metrics())
        return observation, info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = self._apply_push_height_control(action)
        observation, reward, terminated, truncated, info = super().step(action)
        metrics = self.task.get_metrics()
        info.update(metrics)
        info["lock_push_height"] = self.lock_push_height
        info["push_height"] = self.push_height
        if metrics["has_obstacle_collision"]:
            reward -= self.task.obstacle_penalty
        return observation, reward, terminated, truncated, info

    def _apply_push_height_control(self, action: np.ndarray) -> np.ndarray:
        if not self.lock_push_height or self.robot.control_type != "ee":
            return action
        controlled_action = np.array(action, dtype=np.float32).copy()
        current_z = self.robot.get_ee_position()[2]
        controlled_action[2] = np.clip((self.push_height - current_z) / 0.05, -1.0, 1.0)
        return controlled_action
