import argparse
import time
from pathlib import Path

from colorpush.training.factory import load_model_for_inference
from colorpush.training.factory import make_env

from _common import add_camera_arguments
from _common import add_config_argument
from _common import add_env_arguments
from _common import load_optional_config
from _common import resolve_algorithm
from _common import resolve_camera_options
from _common import resolve_env_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a trained ColorPush policy in the GUI.")
    parser.add_argument("model_path", type=Path)
    add_config_argument(parser)
    add_env_arguments(parser)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.08)
    parser.add_argument("--reset-wait", type=float, default=0.5)
    parser.add_argument("--success-wait", type=float, default=1.0)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    add_camera_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_config(args.config)
    env_options = resolve_env_options(args, config, render_mode="human", renderer="OpenGL")
    algorithm = resolve_algorithm(args, config)
    print(f"Loading model: {args.model_path}", flush=True)
    model = load_model_for_inference(algorithm=algorithm, model_path=args.model_path, device=args.device)
    print(f"Loaded model on {args.device}", flush=True)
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
        for episode in range(args.episodes):
            seed = None if args.seed is None else args.seed + episode
            observation, info = env.reset(seed=seed)
            env.render()
            time.sleep(args.reset_wait)
            episode_reward = 0.0
            for step in range(env.spec.max_episode_steps or 100):
                action, _ = model.predict(observation, deterministic=not args.stochastic)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)
                env.render()
                if args.print_every > 0 and step % args.print_every == 0:
                    print(
                        {
                            "episode": episode + 1,
                            "step": step + 1,
                            "reward": float(reward),
                            "is_success": bool(info.get("is_success", False)),
                            "current_color": info.get("current_color"),
                            "distance": info.get("object_to_target_xy_distance"),
                            "has_obstacle_collision": bool(info.get("has_obstacle_collision", False)),
                        },
                        flush=True,
                    )
                time.sleep(args.sleep)
                if terminated or truncated:
                    break
            print(
                {
                    "episode": episode + 1,
                    "steps": step + 1,
                    "reward": episode_reward,
                    "is_success": bool(info.get("is_success", False)),
                },
                flush=True,
            )
            if bool(info.get("is_success", False)):
                env.render()
                time.sleep(args.success_wait)
    finally:
        env.close()


if __name__ == "__main__":
    main()
