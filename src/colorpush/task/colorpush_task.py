from typing import Any

import numpy as np
from panda_gym.envs.core import Task
from panda_gym.pybullet import PyBullet
from panda_gym.utils import distance

from colorpush.constant import COLOR_NAMES
from colorpush.constant import COLOR_RGBA
from colorpush.constant import DEFAULT_PUSH_HEIGHT
from colorpush.constant import DEFAULT_REWARD_TYPE
from colorpush.constant import OBJECT_BODY_NAME
from colorpush.constant import OBJECT_SIZE
from colorpush.constant import OBJECT_START_POSITION
from colorpush.constant import OBSTACLE_BODY_NAME
from colorpush.constant import OBSTACLE_HALF_EXTENTS
from colorpush.constant import OBSTACLE_POSITION
from colorpush.constant import PANDA_BODY_NAME
from colorpush.constant import PANDA_EE_LINK_INDEX
from colorpush.constant import TARGET_POSITIONS
from colorpush.constant import TARGET_RGBA
from colorpush.constant import TARGET_ZONE_HALF_EXTENTS


class ColorPushTask(Task):
    def __init__(
        self,
        sim: PyBullet,
        reward_type: str = DEFAULT_REWARD_TYPE,
        object_xy_range: float = 0.08,
        target_xy_threshold: float = 0.055,
        obstacle_penalty: float = 0.2,
        object_start_position: list[float] | None = None,
        target_positions: dict[str, list[float]] | None = None,
        target_half_extents: list[float] | None = None,
        use_obstacle: bool = True,
        obstacle_position: list[float] | None = None,
        obstacle_half_extents: list[float] | None = None,
        object_goal_weight: float = 1.0,
        ee_object_weight: float = 0.5,
        push_height: float = DEFAULT_PUSH_HEIGHT,
        success_bonus: float = 2.0,
    ) -> None:
        super().__init__(sim)
        self.reward_type = reward_type
        self.object_size = OBJECT_SIZE
        self.color_names = COLOR_NAMES
        self.current_color = self.color_names[0]
        self.object_start_position = self._as_array(object_start_position, OBJECT_START_POSITION)
        self.object_range_low = np.array([-object_xy_range / 2, -object_xy_range / 2, 0.0])
        self.object_range_high = np.array([object_xy_range / 2, object_xy_range / 2, 0.0])
        self.target_xy_threshold = target_xy_threshold
        self.obstacle_penalty = obstacle_penalty
        self.target_positions = self._build_target_positions(target_positions)
        self.target_half_extents = self._as_array(target_half_extents, TARGET_ZONE_HALF_EXTENTS)
        self.use_obstacle = use_obstacle
        self.obstacle_position = self._as_array(obstacle_position, OBSTACLE_POSITION)
        self.obstacle_half_extents = self._as_array(obstacle_half_extents, OBSTACLE_HALF_EXTENTS)
        self.object_goal_weight = object_goal_weight
        self.ee_object_weight = ee_object_weight
        self.push_height = push_height
        self.success_bonus = success_bonus
        with self.sim.no_rendering():
            self._create_scene()

    def _create_scene(self) -> None:
        self.sim.create_plane(z_offset=-0.4)
        self.sim.create_table(length=1.1, width=0.7, height=0.4, x_offset=-0.3)
        self.sim.create_box(
            body_name=OBJECT_BODY_NAME,
            half_extents=np.ones(3) * self.object_size / 2,
            mass=1.0,
            position=self.object_start_position,
            rgba_color=COLOR_RGBA[self.current_color],
            lateral_friction=1.0,
            spinning_friction=0.001,
        )
        for color_name in self.color_names:
            self.sim.create_box(
                body_name=f"target_{color_name}",
                half_extents=self.target_half_extents,
                mass=0.0,
                ghost=True,
                position=self._target_visual_position(color_name),
                rgba_color=TARGET_RGBA[color_name],
            )
        if self.use_obstacle:
            self.sim.create_box(
                body_name=OBSTACLE_BODY_NAME,
                half_extents=self.obstacle_half_extents,
                mass=0.0,
                ghost=False,
                position=self.obstacle_position,
                rgba_color=np.array([0.12, 0.12, 0.12, 1.0]),
                lateral_friction=1.0,
            )

    def reset(self) -> None:
        self.current_color = self._sample_color()
        object_position = self._sample_object_position()
        self.goal = self.target_positions[self.current_color].copy()
        self.sim.set_base_pose(OBJECT_BODY_NAME, object_position, np.array([0.0, 0.0, 0.0, 1.0]))
        self._set_body_color(OBJECT_BODY_NAME, COLOR_RGBA[self.current_color])

    def get_obs(self) -> np.ndarray:
        object_position = self.sim.get_base_position(OBJECT_BODY_NAME)
        object_rotation = self.sim.get_base_rotation(OBJECT_BODY_NAME)
        object_velocity = self.sim.get_base_velocity(OBJECT_BODY_NAME)
        object_angular_velocity = self.sim.get_base_angular_velocity(OBJECT_BODY_NAME)
        observation = np.concatenate(
            [
                object_position,
                object_rotation,
                object_velocity,
                object_angular_velocity,
                self._current_color_one_hot(),
                self._obstacle_observation(),
            ]
        )
        return observation

    def get_achieved_goal(self) -> np.ndarray:
        return self.sim.get_base_position(OBJECT_BODY_NAME)

    def is_success(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        xy_distance = distance(achieved_goal[..., :2], desired_goal[..., :2])
        return np.array(xy_distance < self.target_xy_threshold, dtype=bool)

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        xy_distance = distance(achieved_goal[..., :2], desired_goal[..., :2])
        if self.reward_type == "sparse":
            return -np.array(xy_distance > self.target_xy_threshold, dtype=np.float32)
        if self.reward_type == "dense":
            return -xy_distance.astype(np.float32)
        if self.reward_type == "shaped":
            return self._compute_shaped_reward(achieved_goal, desired_goal, xy_distance)
        raise ValueError(f"Unsupported reward_type: {self.reward_type}")

    def has_obstacle_collision(self) -> bool:
        if not self.use_obstacle:
            return False
        obstacle_id = self.sim._bodies_idx[OBSTACLE_BODY_NAME]
        for body_name in (PANDA_BODY_NAME, OBJECT_BODY_NAME):
            body_id = self.sim._bodies_idx[body_name]
            if self.sim.physics_client.getContactPoints(bodyA=obstacle_id, bodyB=body_id):
                return True
        return False

    def get_metrics(self) -> dict[str, Any]:
        achieved_goal = self.get_achieved_goal()
        desired_goal = self.get_goal()
        return {
            "current_color": self.current_color,
            "object_to_target_xy_distance": float(distance(achieved_goal[:2], desired_goal[:2])),
            "use_obstacle": self.use_obstacle,
            "has_obstacle_collision": self.has_obstacle_collision(),
        }

    def _compute_shaped_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        xy_distance: np.ndarray,
    ) -> np.ndarray:
        reward = -(self.object_goal_weight * xy_distance)
        if achieved_goal.ndim == 1:
            ee_position = self.sim.get_link_position(PANDA_BODY_NAME, PANDA_EE_LINK_INDEX)
            push_contact_position = achieved_goal.copy()
            push_contact_position[2] = self.push_height
            ee_object_distance = distance(ee_position, push_contact_position)
            reward -= self.ee_object_weight * ee_object_distance
        success = np.array(self.is_success(achieved_goal, desired_goal), dtype=np.float32)
        reward += self.success_bonus * success
        return np.array(reward, dtype=np.float32)

    def _sample_color(self) -> str:
        color_index = int(self.np_random.integers(len(self.color_names)))
        return self.color_names[color_index]

    def _sample_object_position(self) -> np.ndarray:
        object_position = self.object_start_position.copy()
        object_position += self.np_random.uniform(self.object_range_low, self.object_range_high)
        return object_position

    def _current_color_one_hot(self) -> np.ndarray:
        color_obs = np.zeros(len(self.color_names), dtype=np.float32)
        color_obs[self.color_names.index(self.current_color)] = 1.0
        return color_obs

    def _obstacle_observation(self) -> np.ndarray:
        if not self.use_obstacle:
            return np.zeros(6, dtype=np.float32)
        return np.concatenate([self.obstacle_position, self.obstacle_half_extents])

    def _target_visual_position(self, color_name: str) -> np.ndarray:
        position = self.target_positions[color_name].copy()
        position[2] = 0.002
        return position

    def _set_body_color(self, body_name: str, rgba_color: np.ndarray) -> None:
        body_id = self.sim._bodies_idx[body_name]
        self.sim.physics_client.changeVisualShape(body_id, -1, rgbaColor=rgba_color)

    def _build_target_positions(
        self,
        target_positions: dict[str, list[float]] | None,
    ) -> dict[str, np.ndarray]:
        if target_positions is None:
            return {color_name: position.copy() for color_name, position in TARGET_POSITIONS.items()}
        return {
            color_name: np.array(target_positions[color_name], dtype=np.float32)
            for color_name in self.color_names
        }

    def _as_array(self, value: list[float] | None, default: np.ndarray) -> np.ndarray:
        if value is None:
            return default.copy()
        return np.array(value, dtype=np.float32)
