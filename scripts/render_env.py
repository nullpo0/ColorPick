import argparse
import time

from colorpush.training.factory import make_env

from _common import add_camera_arguments
from _common import add_config_argument
from _common import add_env_arguments
from _common import load_optional_config
from _common import resolve_camera_options
from _common import resolve_env_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render ColorPush with random actions.")
    add_config_argument(parser)
    add_env_arguments(parser, include_algorithm=False)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sleep", type=float, default=0.03)
    parser.add_argument("--seed", type=int)
    add_camera_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_config(args.config)
    env_options = resolve_env_options(args, config, render_mode="human", renderer="OpenGL")
    camera_kwargs = resolve_camera_options(args)
    env = make_env(
        env_id=env_options["env_id"],
        render_mode=env_options["render_mode"],
        renderer=env_options["renderer"],
        reward_type=env_options["reward_type"],
        control_type=env_options["control_type"],
        block_gripper=env_options["block_gripper"],
        lock_push_height=env_options["lock_push_height"],
        push_height=env_options["push_height"],
        **camera_kwargs,
        **env_options["task_kwargs"],
    )
    try:
        observation, info = env.reset(seed=args.seed)
        print(info, flush=True)
        for _ in range(args.steps):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            env.render()
            time.sleep(args.sleep)
            if terminated or truncated:
                observation, info = env.reset()
                print(info, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
